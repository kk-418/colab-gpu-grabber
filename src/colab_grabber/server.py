"""Local HTTP API server and static frontend host for GPU load telemetry."""

import json
import mimetypes
import signal
import threading
import time
import urllib.parse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import FrameType
from typing import Protocol, cast

from rich.console import Console

from colab_grabber import __version__
from colab_grabber.config import MonitorConfig
from colab_grabber.constants import (
    AUTO_SESSION_KEYWORD,
    DEFAULT_DEDUPE_RATIO,
    DEFAULT_LIVE_STATUS_CACHE_SECONDS,
    DEFAULT_METRICS_API_LIMIT,
    DEFAULT_METRICS_HOURS,
    DEFAULT_MONITOR_API_HOST,
    DEFAULT_MONITOR_API_PORT,
    DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    DEFAULT_MONITOR_WEB_PORT,
    MAX_METRICS_API_LIMIT,
)
from colab_grabber.metrics_store import (
    GpuMetricsStore,
    GpuMetricsSummary,
    resolve_metrics_db_path,
)
from colab_grabber.monitor import (
    BackgroundGpuMonitor,
    GpuMonitor,
    MonitorRunnerProtocol,
)
from colab_grabber.runner import UsageInfo

_MAX_REQUEST_BODY_BYTES = 1024 * 1024


class LiveStatusRunnerProtocol(MonitorRunnerProtocol, Protocol):
    """Runner interface required by the monitor HTTP server."""

    def get_usage(self) -> UsageInfo:
        """Fetch current Colab compute unit balance and burn rate."""
        ...


@dataclass(frozen=True)
class MonitorServerConfig:
    """Configuration for the local GPU telemetry HTTP server."""

    host: str = DEFAULT_MONITOR_API_HOST
    port: int = DEFAULT_MONITOR_API_PORT
    db_path: Path | None = None
    collect: bool = True
    monitor_config: MonitorConfig | None = None
    live_cache_seconds: float = DEFAULT_LIVE_STATUS_CACHE_SECONDS
    static_dir: Path | None = None

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("host cannot be empty.")
        if not (1 <= self.port <= 65535):
            raise ValueError("port must be between 1 and 65535.")
        if self.live_cache_seconds < 0:
            raise ValueError("live_cache_seconds must be >= 0.")


def _empty_summary() -> GpuMetricsSummary:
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


def _utc_iso_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class MonitorApiService:
    """Thread-safe service backing `/api/v1/*` GPU monitoring endpoints."""

    def __init__(
        self,
        runner: LiveStatusRunnerProtocol,
        config: MonitorServerConfig,
        *,
        console: Console | None = None,
    ) -> None:
        self._runner = runner
        self._config = config
        self._console = console or Console()
        self._db_path = resolve_metrics_db_path(config.db_path)
        self._sample_lock = threading.Lock()
        self._live_lock = threading.Lock()
        self._live_cache: tuple[float, dict[str, object]] | None = None

    @property
    def db_path(self) -> Path:
        """Return resolved SQLite database path."""
        return self._db_path

    def health_payload(self) -> dict[str, object]:
        """Return server health and collector metadata."""
        mon_cfg = self._config.monitor_config
        return {
            "ok": True,
            "version": __version__,
            "db_path": str(self._db_path),
            "db_exists": self._db_path.exists(),
            "collector_enabled": self._config.collect,
            "interval_seconds": mon_cfg.interval_seconds if mon_cfg else None,
            "server_time": _utc_iso_now(),
        }

    def metrics_payload(
        self,
        *,
        session: str | None = None,
        hours: float = DEFAULT_METRICS_HOURS,
        limit: int = DEFAULT_METRICS_API_LIMIT,
        include_errors: bool = True,
    ) -> dict[str, object]:
        """Query aggregated metrics and recent samples without creating empty DBs."""
        if limit <= 0:
            raise ValueError("limit must be > 0.")

        effective_limit = min(limit, MAX_METRICS_API_LIMIT)
        clean_session = session.strip() if session and session.strip() else None
        if not self._db_path.exists():
            return {
                "db_path": str(self._db_path),
                "db_exists": False,
                "sessions": [],
                "summary": asdict(_empty_summary()),
                "latest": None,
                "samples": [],
            }

        since_ts = int(time.time() - hours * 3600.0) if hours > 0 else None
        store = GpuMetricsStore(self._db_path)
        summary = store.summarize(session_name=clean_session, since_ts=since_ts)
        latest = store.latest_ok_sample(session_name=clean_session, since_ts=since_ts)
        samples = store.list_samples(
            session_name=clean_session,
            since_ts=since_ts,
            limit=effective_limit,
            include_errors=include_errors,
        )
        sessions = store.list_sessions()
        return {
            "db_path": str(self._db_path),
            "db_exists": True,
            "sessions": sessions,
            "summary": asdict(summary),
            "latest": asdict(latest) if latest is not None else None,
            "samples": [asdict(sample) for sample in samples],
        }

    def live_payload(self, *, force_refresh: bool = False) -> dict[str, object]:
        """Return cached or freshly fetched Colab balance and active sessions."""
        with self._live_lock:
            if not force_refresh and self._live_cache is not None:
                cached_at, cached_payload = self._live_cache
                if (time.monotonic() - cached_at) < self._config.live_cache_seconds:
                    return {**cached_payload, "cached": True}

            fetched_at = _utc_iso_now()
            try:
                usage = self._runner.get_usage()
                sessions = self._runner.list_sessions()
            except (RuntimeError, ValueError, OSError) as exc:
                return {
                    "ok": False,
                    "cached": False,
                    "fetched_at": fetched_at,
                    "error": str(exc),
                    "usage": None,
                    "sessions": [],
                }

            payload: dict[str, object] = {
                "ok": True,
                "cached": False,
                "fetched_at": fetched_at,
                "error": None,
                "usage": asdict(usage),
                "sessions": [asdict(sess) for sess in sessions],
            }
            self._live_cache = (time.monotonic(), payload)
            return payload

    def trigger_sample(
        self,
        *,
        session: str | None = None,
        all_sessions: bool | None = None,
    ) -> dict[str, object]:
        """Run an immediate probe bypassing cross-process deduplication."""
        base_cfg = self._config.monitor_config or MonitorConfig(
            session_name=AUTO_SESSION_KEYWORD,
            db_path=self._db_path,
        )
        target_session = (
            session.strip() or AUTO_SESSION_KEYWORD
            if session is not None
            else base_cfg.session_name
        )
        target_all = all_sessions if all_sessions is not None else base_cfg.all_sessions
        sample_cfg = replace(
            base_cfg,
            session_name=target_session,
            all_sessions=target_all,
            db_path=self._db_path,
            dedupe_window_seconds=0.0,
        )

        with self._sample_lock:
            store = GpuMetricsStore(self._db_path)
            monitor = GpuMonitor(
                self._runner,
                store,
                console=self._console,
                quiet=True,
            )
            tick = monitor.collect_once(sample_cfg)

        return {
            "ok": tick.ok_count > 0,
            "recorded_at": tick.recorded_at,
            "recorded_at_ts": tick.recorded_at_ts,
            "target_sessions": tick.target_sessions,
            "written_rows": tick.written_rows,
            "ok_count": tick.ok_count,
            "error_count": tick.error_count,
            "samples": [asdict(sample) for sample in tick.samples],
        }


class _MonitorHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _parse_bool_query(raw: str | None, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    token = raw.strip().lower()
    if token in {"1", "true", "yes", "on"}:
        return True
    if token in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean parameter: {raw!r}")


def _parse_float_query(raw: str | None, *, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid {name} value: {raw!r}") from exc


def _parse_int_query(raw: str | None, *, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid {name} value: {raw!r}") from exc


def create_monitor_http_server(
    service: MonitorApiService,
    host: str,
    port: int,
    *,
    static_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` for GPU monitor API & UI."""
    resolved_static: Path | None = None
    if static_dir is not None:
        candidate_dir = static_dir.resolve()
        if (candidate_dir / "index.html").is_file():
            resolved_static = candidate_dir

    class MonitorRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _write_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self._write_cors_headers()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, raw_path: str) -> None:
            if resolved_static is None:
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "colab-monitor-api",
                        "endpoints": [
                            "/api/v1/health",
                            "/api/v1/metrics",
                            "/api/v1/live",
                            "/api/v1/sample",
                        ],
                        "web_dev_url": f"http://127.0.0.1:{DEFAULT_MONITOR_WEB_PORT}",
                    },
                )
                return

            rel_path = urllib.parse.unquote(raw_path).lstrip("/")
            if not rel_path:
                rel_path = "index.html"

            target = (resolved_static / rel_path).resolve()
            if not target.is_relative_to(resolved_static):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": "Forbidden path"},
                )
                return

            if target.is_file():
                mime, _ = mimetypes.guess_type(str(target))
                content_type = mime or "application/octet-stream"
                if content_type.startswith("text/") or content_type in {
                    "application/javascript",
                    "application/json",
                }:
                    content_type = f"{content_type}; charset=utf-8"
                self._send_bytes(HTTPStatus.OK, target.read_bytes(), content_type)
                return

            if "." not in Path(rel_path).name:
                index_file = resolved_static / "index.html"
                self._send_bytes(
                    HTTPStatus.OK,
                    index_file.read_bytes(),
                    "text/html; charset=utf-8",
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._write_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path == "/api/v1/health":
                self._send_json(HTTPStatus.OK, service.health_payload())
                return

            if path == "/api/v1/metrics":
                try:
                    session_arg = query.get("session", [None])[0]
                    hours_arg = _parse_float_query(
                        query.get("hours", [None])[0],
                        default=DEFAULT_METRICS_HOURS,
                        name="hours",
                    )
                    limit_arg = _parse_int_query(
                        query.get("limit", [None])[0],
                        default=DEFAULT_METRICS_API_LIMIT,
                        name="limit",
                    )
                    include_errors_arg = _parse_bool_query(
                        query.get("include_errors", [None])[0],
                        default=True,
                    )
                    payload = service.metrics_payload(
                        session=session_arg,
                        hours=hours_arg,
                        limit=limit_arg,
                        include_errors=include_errors_arg,
                    )
                except ValueError as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": str(exc)},
                    )
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/v1/live":
                try:
                    refresh_arg = _parse_bool_query(
                        query.get("refresh", [None])[0],
                        default=False,
                    )
                except ValueError as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": str(exc)},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    service.live_payload(force_refresh=refresh_arg),
                )
                return

            if path.startswith("/api/"):
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"}
                )
                return

            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/api/v1/sample":
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"}
                )
                return

            content_len_raw = self.headers.get("Content-Length", "0")
            try:
                content_len = int(content_len_raw)
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Invalid Content-Length header"},
                )
                return

            if content_len < 0 or content_len > _MAX_REQUEST_BODY_BYTES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Request body size out of range"},
                )
                return

            session_arg: str | None = None
            all_sessions_arg: bool | None = None
            if content_len > 0:
                raw_bytes = self.rfile.read(content_len)
                try:
                    parsed_body = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "Request body must be valid JSON"},
                    )
                    return
                if not isinstance(parsed_body, dict):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "JSON body must be an object"},
                    )
                    return
                body_dict = cast(dict[str, object], parsed_body)
                raw_session = body_dict.get("session")
                if raw_session is not None:
                    if not isinstance(raw_session, str):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "`session` must be a string"},
                        )
                        return
                    session_arg = raw_session
                raw_all = body_dict.get("all_sessions")
                if raw_all is not None:
                    if not isinstance(raw_all, bool):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "`all_sessions` must be a boolean"},
                        )
                        return
                    all_sessions_arg = raw_all

            result = service.trigger_sample(
                session=session_arg,
                all_sessions=all_sessions_arg,
            )
            self._send_json(HTTPStatus.OK, result)

    return _MonitorHTTPServer((host, port), MonitorRequestHandler)


def run_monitor_server(
    runner: LiveStatusRunnerProtocol,
    config: MonitorServerConfig,
    *,
    console: Console | None = None,
) -> int:
    """Start the HTTP API server and optional background GPU collector."""
    out = console or Console()
    service = MonitorApiService(runner, config, console=out)
    server = create_monitor_http_server(
        service,
        config.host,
        config.port,
        static_dir=config.static_dir,
    )

    collector_ctx: BackgroundGpuMonitor | nullcontext[None]
    if config.collect:
        mon_cfg = config.monitor_config or MonitorConfig(
            session_name=AUTO_SESSION_KEYWORD,
            db_path=service.db_path,
            dedupe_window_seconds=round(60.0 * DEFAULT_DEDUPE_RATIO, 2),
        )
        store = GpuMetricsStore(service.db_path)
        collector_ctx = BackgroundGpuMonitor(
            runner,
            store,
            mon_cfg,
            console=out,
            log_prefix="[serve] ",
            stop_timeout=1.5,
        )
    else:
        collector_ctx = nullcontext(None)

    prev_sigterm: object = None
    is_main_thread = threading.current_thread() is threading.main_thread()

    def _on_sigterm(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        threading.Thread(
            target=server.shutdown,
            name="colab-serve-shutdown",
            daemon=True,
        ).start()

    if is_main_thread:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)

    interval_str = (
        f"{config.monitor_config.interval_seconds:.0f}s"
        if config.monitor_config is not None
        else "60s"
    )
    collect_desc = (
        f"每 {interval_str} 后台采集" if config.collect else "仅查询（不采集）"
    )
    out.print(
        f"[bold cyan]colab-monitor-api 已启动[/bold cyan] | "
        f"监听: [green]http://{config.host}:{server.server_port}[/green] | "
        f"模式: {collect_desc} | 数据库: {service.db_path}"
    )

    try:
        with collector_ctx:
            server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        out.print("\n[yellow]正在停止 colab-monitor-api...[/yellow]")
    finally:
        server.server_close()
        if is_main_thread and (callable(prev_sigterm) or isinstance(prev_sigterm, int)):
            signal.signal(signal.SIGTERM, prev_sigterm)

    return 0


def build_server_monitor_config(
    *,
    session_name: str = AUTO_SESSION_KEYWORD,
    all_sessions: bool = False,
    interval_seconds: float = 60.0,
    probe_timeout_seconds: float = DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    db_path: Path | None = None,
    retention_days: int | None = None,
) -> MonitorConfig:
    """Build a `MonitorConfig` with cross-process deduplication enabled."""
    return MonitorConfig(
        session_name=session_name,
        all_sessions=all_sessions,
        interval_seconds=interval_seconds,
        probe_timeout_seconds=probe_timeout_seconds,
        db_path=db_path,
        retention_days=retention_days,
        dedupe_window_seconds=round(interval_seconds * DEFAULT_DEDUPE_RATIO, 2),
    )
