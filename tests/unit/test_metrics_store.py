"""Unit tests for SQLite GPU metrics storage and query aggregation."""

import sqlite3
from pathlib import Path

import pytest

from colab_grabber.constants import (
    DEFAULT_METRICS_DB_RELPATH,
    ENV_COLAB_GRAB_DB_PATH,
)
from colab_grabber.enums import MonitorSampleStatusEnum, ProbeTransportEnum
from colab_grabber.metrics_store import (
    GpuLoadSample,
    GpuMetricsStore,
    resolve_metrics_db_path,
)


def test_resolve_metrics_db_path_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_db = tmp_path / "env.db"
    explicit_db = tmp_path / "explicit.db"

    monkeypatch.delenv(ENV_COLAB_GRAB_DB_PATH, raising=False)
    assert resolve_metrics_db_path() == Path.home() / DEFAULT_METRICS_DB_RELPATH

    monkeypatch.setenv(ENV_COLAB_GRAB_DB_PATH, str(env_db))
    assert resolve_metrics_db_path() == env_db
    assert resolve_metrics_db_path(explicit_db) == explicit_db


def test_metrics_store_initializes_schema_and_wal_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "gpu_metrics.db"
    store = GpuMetricsStore(db_path)

    assert db_path.is_file()
    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert mode is not None
    assert str(mode[0]).lower() == "wal"
    assert "gpu_load_samples" in tables
    assert store.record_samples([]) == 0


def test_metrics_store_record_list_and_filter(tmp_path: Path) -> None:
    store = GpuMetricsStore(tmp_path / "metrics.db")
    samples = [
        GpuLoadSample(
            recorded_at="2026-12-06T10:00:00Z",
            recorded_at_ts=1000,
            session_name="qwen4-a100",
            endpoint="ep1",
            hardware="A100",
            gpu_index=0,
            gpu_name="NVIDIA A100-SXM4-80GB",
            utilization_gpu_pct=40.0,
            utilization_memory_pct=25.0,
            memory_used_mib=40960.0,
            memory_total_mib=81920.0,
            memory_used_pct=50.0,
            temperature_c=52.0,
            power_draw_w=180.0,
            power_limit_w=400.0,
            transport=ProbeTransportEnum.SSH.value,
            status=MonitorSampleStatusEnum.OK.value,
        ),
        GpuLoadSample(
            recorded_at="2026-12-06T10:01:00Z",
            recorded_at_ts=1060,
            session_name="qwen4-a100",
            endpoint="ep1",
            hardware="A100",
            gpu_index=0,
            gpu_name="NVIDIA A100-SXM4-80GB",
            utilization_gpu_pct=80.0,
            utilization_memory_pct=55.0,
            memory_used_mib=61440.0,
            memory_total_mib=81920.0,
            memory_used_pct=75.0,
            temperature_c=64.0,
            power_draw_w=260.0,
            power_limit_w=400.0,
            transport=ProbeTransportEnum.EXEC.value,
            status=MonitorSampleStatusEnum.OK.value,
        ),
        GpuLoadSample(
            recorded_at="2026-12-06T10:02:00Z",
            recorded_at_ts=1120,
            session_name="other-g4",
            endpoint="ep2",
            hardware="G4",
            gpu_index=0,
            gpu_name="G4",
            transport=ProbeTransportEnum.EXEC.value,
            status=MonitorSampleStatusEnum.ERROR.value,
            error_message="kernel busy",
        ),
    ]

    inserted = store.record_samples(samples)
    assert inserted == 3

    all_rows = store.list_samples(limit=10)
    assert [row.recorded_at_ts for row in all_rows] == [1120, 1060, 1000]

    a100_rows = store.list_samples(session_name="qwen4-a100", since_ts=1050, limit=1)
    assert len(a100_rows) == 1
    assert a100_rows[0].recorded_at_ts == 1060
    assert a100_rows[0].transport == ProbeTransportEnum.EXEC.value

    only_ok = store.list_samples(include_errors=False)
    assert len(only_ok) == 2
    assert all(row.status == MonitorSampleStatusEnum.OK.value for row in only_ok)

    with pytest.raises(ValueError, match="limit"):
        store.list_samples(limit=0)


def test_metrics_store_summarize_and_prune(tmp_path: Path) -> None:
    store = GpuMetricsStore(tmp_path / "summary.db")
    empty_summary = store.summarize()
    assert empty_summary.total_samples == 0
    assert empty_summary.ok_samples == 0
    assert empty_summary.avg_gpu_util_pct is None

    store.record_samples(
        [
            GpuLoadSample(
                recorded_at="2026-12-06T10:00:00Z",
                recorded_at_ts=1000,
                session_name="s1",
                utilization_gpu_pct=30.0,
                utilization_memory_pct=20.0,
                memory_used_mib=10240.0,
                memory_total_mib=81920.0,
                temperature_c=50.0,
                power_draw_w=150.0,
                status=MonitorSampleStatusEnum.OK.value,
            ),
            GpuLoadSample(
                recorded_at="2026-12-06T10:01:00Z",
                recorded_at_ts=1060,
                session_name="s1",
                utilization_gpu_pct=90.0,
                utilization_memory_pct=60.0,
                memory_used_mib=30720.0,
                memory_total_mib=81920.0,
                temperature_c=70.0,
                power_draw_w=250.0,
                status=MonitorSampleStatusEnum.OK.value,
            ),
            GpuLoadSample(
                recorded_at="2026-12-06T10:02:00Z",
                recorded_at_ts=1120,
                session_name="s1",
                utilization_gpu_pct=None,
                status=MonitorSampleStatusEnum.ERROR.value,
                error_message="ssh timeout",
            ),
        ]
    )

    summary = store.summarize(session_name="s1")
    assert summary.total_samples == 3
    assert summary.ok_samples == 2
    assert summary.error_samples == 1
    assert summary.first_recorded_at == "2026-12-06T10:00:00Z"
    assert summary.last_recorded_at == "2026-12-06T10:02:00Z"
    assert summary.avg_gpu_util_pct == pytest.approx(60.0)
    assert summary.max_gpu_util_pct == pytest.approx(90.0)
    assert summary.min_gpu_util_pct == pytest.approx(30.0)
    assert summary.avg_mem_util_pct == pytest.approx(40.0)
    assert summary.avg_memory_used_mib == pytest.approx(20480.0)
    assert summary.max_memory_used_mib == pytest.approx(30720.0)
    assert summary.max_memory_total_mib == pytest.approx(81920.0)
    assert summary.avg_temperature_c == pytest.approx(60.0)
    assert summary.max_temperature_c == pytest.approx(70.0)
    assert summary.avg_power_draw_w == pytest.approx(200.0)
    assert summary.max_power_draw_w == pytest.approx(250.0)

    deleted = store.prune_older_than(1060)
    assert deleted == 1
    remaining = store.list_samples(limit=10)
    assert [row.recorded_at_ts for row in remaining] == [1120, 1060]


def test_metrics_store_sessions_and_latest_queries(tmp_path: Path) -> None:
    store = GpuMetricsStore(tmp_path / "latest.db")
    assert store.list_sessions() == []
    assert store.latest_sample_ts("s1") is None
    assert store.latest_ok_sample() is None

    store.record_samples(
        [
            GpuLoadSample(
                recorded_at="2026-12-06T10:00:00Z",
                recorded_at_ts=2000,
                session_name="beta",
                utilization_gpu_pct=42.0,
                status=MonitorSampleStatusEnum.OK.value,
            ),
            GpuLoadSample(
                recorded_at="2026-12-06T10:01:00Z",
                recorded_at_ts=2060,
                session_name="alpha",
                utilization_gpu_pct=77.0,
                status=MonitorSampleStatusEnum.OK.value,
            ),
            GpuLoadSample(
                recorded_at="2026-12-06T10:02:00Z",
                recorded_at_ts=2120,
                session_name="alpha",
                status=MonitorSampleStatusEnum.ERROR.value,
                error_message="probe failed",
            ),
        ]
    )

    assert store.list_sessions() == ["alpha", "beta"]
    assert store.latest_sample_ts("alpha") == 2120
    assert store.latest_sample_ts("beta") == 2000
    assert store.latest_sample_ts("missing") is None

    latest_ok = store.latest_ok_sample(session_name="alpha")
    assert latest_ok is not None
    assert latest_ok.recorded_at_ts == 2060
    assert latest_ok.utilization_gpu_pct == pytest.approx(77.0)
