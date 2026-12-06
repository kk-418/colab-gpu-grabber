"""SQLite persistence and aggregation queries for Colab GPU load samples."""

import contextlib
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from colab_grabber.constants import (
    DEFAULT_METRICS_DB_RELPATH,
    DEFAULT_METRICS_LIMIT,
    ENV_COLAB_GRAB_DB_PATH,
)
from colab_grabber.enums import MonitorSampleStatusEnum


@dataclass(frozen=True)
class GpuLoadSample:
    """Single GPU load sample row persisted in SQLite."""

    recorded_at: str
    recorded_at_ts: int
    session_name: str
    endpoint: str = ""
    hardware: str = ""
    gpu_index: int = 0
    gpu_name: str = ""
    utilization_gpu_pct: float | None = None
    utilization_memory_pct: float | None = None
    memory_used_mib: float | None = None
    memory_total_mib: float | None = None
    memory_used_pct: float | None = None
    temperature_c: float | None = None
    power_draw_w: float | None = None
    power_limit_w: float | None = None
    transport: str = ""
    status: str = MonitorSampleStatusEnum.OK.value
    error_message: str = ""
    id: int | None = None


@dataclass(frozen=True)
class GpuMetricsSummary:
    """Aggregated GPU load metrics across a queried time window."""

    total_samples: int
    ok_samples: int
    error_samples: int
    first_recorded_at: str | None
    last_recorded_at: str | None
    avg_gpu_util_pct: float | None
    max_gpu_util_pct: float | None
    min_gpu_util_pct: float | None
    avg_mem_util_pct: float | None
    avg_memory_used_mib: float | None
    max_memory_used_mib: float | None
    max_memory_total_mib: float | None
    avg_temperature_c: float | None
    max_temperature_c: float | None
    avg_power_draw_w: float | None
    max_power_draw_w: float | None


def resolve_metrics_db_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from explicit argument, env var, or default."""
    if explicit_path is not None:
        raw = str(explicit_path).strip()
        if raw:
            if raw == ":memory:":
                return Path(raw)
            return Path(raw).expanduser()

    env_path = os.environ.get(ENV_COLAB_GRAB_DB_PATH, "").strip()
    if env_path:
        if env_path == ":memory:":
            return Path(env_path)
        return Path(env_path).expanduser()

    return Path.home() / DEFAULT_METRICS_DB_RELPATH


def _to_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        return int(value)
    return default


def _to_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return _to_int(value)


def _to_optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(value)
    return None


def _to_str(value: object, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _to_optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _row_to_sample(row: tuple[object, ...]) -> GpuLoadSample:
    return GpuLoadSample(
        id=_to_optional_int(row[0]),
        recorded_at=_to_str(row[1]),
        recorded_at_ts=_to_int(row[2]),
        session_name=_to_str(row[3]),
        endpoint=_to_str(row[4]),
        hardware=_to_str(row[5]),
        gpu_index=_to_int(row[6]),
        gpu_name=_to_str(row[7]),
        utilization_gpu_pct=_to_optional_float(row[8]),
        utilization_memory_pct=_to_optional_float(row[9]),
        memory_used_mib=_to_optional_float(row[10]),
        memory_total_mib=_to_optional_float(row[11]),
        memory_used_pct=_to_optional_float(row[12]),
        temperature_c=_to_optional_float(row[13]),
        power_draw_w=_to_optional_float(row[14]),
        power_limit_w=_to_optional_float(row[15]),
        transport=_to_str(row[16]),
        status=_to_str(row[17]),
        error_message=_to_str(row[18]),
    )


def _build_where_clause(
    *,
    session_name: str | None = None,
    since_ts: int | None = None,
    include_errors: bool = True,
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if session_name is not None and session_name.strip():
        clauses.append("session_name = ?")
        params.append(session_name.strip())
    if since_ts is not None:
        clauses.append("recorded_at_ts >= ?")
        params.append(since_ts)
    if not include_errors:
        clauses.append("status = ?")
        params.append(MonitorSampleStatusEnum.OK.value)
    if not clauses:
        return "", params
    return "WHERE " + " AND ".join(clauses), params


class GpuMetricsStore:
    """SQLite storage backend for GPU load samples."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @property
    def db_path(self) -> Path:
        """Return the SQLite database path."""
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    def init_schema(self) -> None:
        """Create the `gpu_load_samples` table and indexes if missing."""
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS gpu_load_samples (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        recorded_at TEXT NOT NULL,
                        recorded_at_ts INTEGER NOT NULL,
                        session_name TEXT NOT NULL,
                        endpoint TEXT NOT NULL DEFAULT '',
                        hardware TEXT NOT NULL DEFAULT '',
                        gpu_index INTEGER NOT NULL DEFAULT 0,
                        gpu_name TEXT NOT NULL DEFAULT '',
                        utilization_gpu_pct REAL,
                        utilization_memory_pct REAL,
                        memory_used_mib REAL,
                        memory_total_mib REAL,
                        memory_used_pct REAL,
                        temperature_c REAL,
                        power_draw_w REAL,
                        power_limit_w REAL,
                        transport TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL,
                        error_message TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_gpu_load_samples_ts
                    ON gpu_load_samples (recorded_at_ts DESC)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_gpu_load_samples_session_ts
                    ON gpu_load_samples (session_name, recorded_at_ts DESC)
                    """
                )

    def record_samples(self, samples: Sequence[GpuLoadSample]) -> int:
        """Insert a batch of GPU load samples inside a single transaction."""
        if not samples:
            return 0

        rows = [
            (
                sample.recorded_at,
                sample.recorded_at_ts,
                sample.session_name,
                sample.endpoint,
                sample.hardware,
                sample.gpu_index,
                sample.gpu_name,
                sample.utilization_gpu_pct,
                sample.utilization_memory_pct,
                sample.memory_used_mib,
                sample.memory_total_mib,
                sample.memory_used_pct,
                sample.temperature_c,
                sample.power_draw_w,
                sample.power_limit_w,
                sample.transport,
                sample.status,
                sample.error_message,
            )
            for sample in samples
        ]
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.executemany(
                    """
                    INSERT INTO gpu_load_samples (
                        recorded_at,
                        recorded_at_ts,
                        session_name,
                        endpoint,
                        hardware,
                        gpu_index,
                        gpu_name,
                        utilization_gpu_pct,
                        utilization_memory_pct,
                        memory_used_mib,
                        memory_total_mib,
                        memory_used_pct,
                        temperature_c,
                        power_draw_w,
                        power_limit_w,
                        transport,
                        status,
                        error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

    def list_samples(
        self,
        *,
        session_name: str | None = None,
        since_ts: int | None = None,
        limit: int = DEFAULT_METRICS_LIMIT,
        include_errors: bool = True,
    ) -> list[GpuLoadSample]:
        """Query persisted samples ordered newest-first."""
        if limit <= 0:
            raise ValueError("limit must be > 0.")

        where_sql, params = _build_where_clause(
            session_name=session_name,
            since_ts=since_ts,
            include_errors=include_errors,
        )
        sql = (
            "SELECT id, recorded_at, recorded_at_ts, session_name, endpoint, "
            "hardware, gpu_index, gpu_name, utilization_gpu_pct, "
            "utilization_memory_pct, memory_used_mib, memory_total_mib, "
            "memory_used_pct, temperature_c, power_draw_w, power_limit_w, "
            "transport, status, error_message "
            f"FROM gpu_load_samples {where_sql} "
            "ORDER BY recorded_at_ts DESC, id DESC LIMIT ?"
        )
        query_params = [*params, limit]
        with contextlib.closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(sql, query_params)
                raw_rows = cast(list[tuple[object, ...]], cursor.fetchall())
        return [_row_to_sample(row) for row in raw_rows]

    def summarize(
        self,
        *,
        session_name: str | None = None,
        since_ts: int | None = None,
    ) -> GpuMetricsSummary:
        """Compute aggregate GPU load statistics for the specified filter."""
        ok_status = MonitorSampleStatusEnum.OK.value
        where_sql, where_params = _build_where_clause(
            session_name=session_name,
            since_ts=since_ts,
            include_errors=True,
        )
        sql = (
            "SELECT "
            "COUNT(*), "
            "COALESCE(SUM(CASE WHEN status = ? THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(CASE WHEN status != ? THEN 1 ELSE 0 END), 0), "
            "MIN(recorded_at), "
            "MAX(recorded_at), "
            "AVG(CASE WHEN status = ? THEN utilization_gpu_pct END), "
            "MAX(CASE WHEN status = ? THEN utilization_gpu_pct END), "
            "MIN(CASE WHEN status = ? THEN utilization_gpu_pct END), "
            "AVG(CASE WHEN status = ? THEN utilization_memory_pct END), "
            "AVG(CASE WHEN status = ? THEN memory_used_mib END), "
            "MAX(CASE WHEN status = ? THEN memory_used_mib END), "
            "MAX(CASE WHEN status = ? THEN memory_total_mib END), "
            "AVG(CASE WHEN status = ? THEN temperature_c END), "
            "MAX(CASE WHEN status = ? THEN temperature_c END), "
            "AVG(CASE WHEN status = ? THEN power_draw_w END), "
            "MAX(CASE WHEN status = ? THEN power_draw_w END) "
            f"FROM gpu_load_samples {where_sql}"
        )
        params: list[object] = [ok_status] * 13 + where_params
        with contextlib.closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(sql, params)
                row = cast(tuple[object, ...] | None, cursor.fetchone())

        if row is None:
            return GpuMetricsSummary(
                total_samples=0,
                ok_samples=0,
                error_samples=0,
                first_recorded_at=None,
                last_recorded_at=None,
                avg_gpu_util_pct=None,
                max_gpu_util_pct=None,
                min_gpu_util_pct=None,
                avg_mem_util_pct=None,
                avg_memory_used_mib=None,
                max_memory_used_mib=None,
                max_memory_total_mib=None,
                avg_temperature_c=None,
                max_temperature_c=None,
                avg_power_draw_w=None,
                max_power_draw_w=None,
            )

        return GpuMetricsSummary(
            total_samples=_to_int(row[0]),
            ok_samples=_to_int(row[1]),
            error_samples=_to_int(row[2]),
            first_recorded_at=_to_optional_str(row[3]),
            last_recorded_at=_to_optional_str(row[4]),
            avg_gpu_util_pct=_to_optional_float(row[5]),
            max_gpu_util_pct=_to_optional_float(row[6]),
            min_gpu_util_pct=_to_optional_float(row[7]),
            avg_mem_util_pct=_to_optional_float(row[8]),
            avg_memory_used_mib=_to_optional_float(row[9]),
            max_memory_used_mib=_to_optional_float(row[10]),
            max_memory_total_mib=_to_optional_float(row[11]),
            avg_temperature_c=_to_optional_float(row[12]),
            max_temperature_c=_to_optional_float(row[13]),
            avg_power_draw_w=_to_optional_float(row[14]),
            max_power_draw_w=_to_optional_float(row[15]),
        )

    def prune_older_than(self, cutoff_ts: int) -> int:
        """Delete samples older than `cutoff_ts` (epoch seconds)."""
        with contextlib.closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM gpu_load_samples WHERE recorded_at_ts < ?",
                    (cutoff_ts,),
                )
                return cursor.rowcount

    def list_sessions(self) -> list[str]:
        """Return distinct recorded session names sorted ascending."""
        with contextlib.closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    "SELECT DISTINCT session_name FROM gpu_load_samples "
                    "ORDER BY session_name ASC"
                )
                rows = cast(list[tuple[object, ...]], cursor.fetchall())
        return [_to_str(row[0]) for row in rows if _to_str(row[0]).strip()]

    def latest_sample_ts(self, session_name: str) -> int | None:
        """Return the latest recorded epoch timestamp for `session_name`."""
        with contextlib.closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    "SELECT MAX(recorded_at_ts) FROM gpu_load_samples "
                    "WHERE session_name = ?",
                    (session_name.strip(),),
                )
                row = cast(tuple[object, ...] | None, cursor.fetchone())
        if row is None:
            return None
        return _to_optional_int(row[0])

    def latest_ok_sample(
        self,
        *,
        session_name: str | None = None,
        since_ts: int | None = None,
    ) -> GpuLoadSample | None:
        """Return the newest OK sample matching the optional filter."""
        rows = self.list_samples(
            session_name=session_name,
            since_ts=since_ts,
            limit=1,
            include_errors=False,
        )
        return rows[0] if rows else None
