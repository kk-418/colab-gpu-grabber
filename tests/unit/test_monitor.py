"""Unit tests for GPU load probing, monitor loop, and CLI commands."""

import json
import subprocess
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from colab_grabber.cli import app
from colab_grabber.config import MonitorConfig
from colab_grabber.constants import DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS
from colab_grabber.enums import MonitorSampleStatusEnum, ProbeTransportEnum
from colab_grabber.metrics_store import GpuLoadSample, GpuMetricsStore
from colab_grabber.monitor import BackgroundGpuMonitor, GpuMonitor
from colab_grabber.runner import (
    ColabCliRunner,
    CommandResult,
    GpuMetricSnapshot,
    GpuMetricsQueryResult,
    SessionInfo,
    parse_gpu_metrics_output,
)


def _silent_console() -> Console:
    return Console(quiet=True)


class _FakeMonitorRunner:
    def __init__(
        self,
        *,
        sessions: list[SessionInfo] | None = None,
        results: list[GpuMetricsQueryResult] | None = None,
        list_error: RuntimeError | None = None,
    ) -> None:
        self.sessions = list(sessions or [])
        self.results = list(results or [])
        self.list_error = list_error
        self.query_calls: list[tuple[str, bool, float]] = []

    def list_sessions(self) -> list[SessionInfo]:
        if self.list_error is not None:
            raise self.list_error
        return list(self.sessions)

    def query_gpu_metrics(
        self,
        session_name: str,
        *,
        prefer_exec: bool = False,
        timeout: float = DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    ) -> GpuMetricsQueryResult:
        self.query_calls.append((session_name, prefer_exec, timeout))
        if self.results:
            return self.results.pop(0)
        return GpuMetricsQueryResult(
            ok=True,
            gpus=(
                GpuMetricSnapshot(
                    gpu_index=0,
                    gpu_name="NVIDIA A100-SXM4-80GB",
                    utilization_gpu_pct=45.0,
                    utilization_memory_pct=30.0,
                    memory_used_mib=40960.0,
                    memory_total_mib=81920.0,
                    temperature_c=55.0,
                    power_draw_w=200.0,
                    power_limit_w=400.0,
                ),
            ),
            transport=ProbeTransportEnum.EXEC
            if prefer_exec
            else ProbeTransportEnum.SSH,
        )


def test_parse_gpu_metrics_output_handles_multi_gpu_na_and_noise() -> None:
    raw = (
        "Warning: Permanently added 'colab-runtime' to the list of known hosts.\n"
        "[colab] connected\n"
        "0, NVIDIA A100-SXM4-80GB, 72, 48, 65536, 81920, 62, 245.5, 400.0\n"
        "1, Tesla T4, 15, [N/A], 2048, 15360, 49, [Not Supported], N/A\n"
        "bad, line, without, enough, columns\n"
        "0, Bad Float GPU, abc, 10, 100, 1000, 50, 100, 200\n"
    )
    parsed = parse_gpu_metrics_output(raw)
    assert len(parsed) == 2

    first, second = parsed
    assert first.gpu_index == 0
    assert first.gpu_name == "NVIDIA A100-SXM4-80GB"
    assert first.utilization_gpu_pct == pytest.approx(72.0)
    assert first.memory_used_pct == pytest.approx(80.0)
    assert first.power_draw_w == pytest.approx(245.5)

    assert second.gpu_index == 1
    assert second.gpu_name == "Tesla T4"
    assert second.utilization_memory_pct is None
    assert second.power_draw_w is None
    assert second.power_limit_w is None
    assert second.memory_used_pct == pytest.approx(13.33)


def test_runner_query_gpu_metrics_never_uses_force_and_falls_back_to_exec(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "colab"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    runner = ColabCliRunner(colab_binary=str(fake_bin))

    recorded_calls: list[list[str]] = []

    def fake_run(
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        timeout: float | None = None,
        stdin_text: str | None = None,
    ) -> CommandResult:
        del extra_env, timeout, stdin_text
        recorded_calls.append(args)
        if args[0] == "ssh":
            return CommandResult(
                returncode=255,
                stdout="",
                stderr=(
                    "[colab] Already-active SSH session (HTTP 429): "
                    "retry with `--force`."
                ),
            )
        return CommandResult(
            returncode=0,
            stdout="0, NVIDIA H100 80GB HBM3, 55, 40, 40960, 81920, 58, 310.0, 700.0\n",
            stderr="",
        )

    with (
        patch(
            "colab_grabber.runner.ensure_colab_ssh_key",
            return_value=tmp_path / "id_ed25519.pub",
        ),
        patch.object(runner, "_run", side_effect=fake_run),
    ):
        res = runner.query_gpu_metrics("qwen4-h100", timeout=20.0)

    assert res.ok is True
    assert res.transport == ProbeTransportEnum.EXEC
    assert res.ssh_conflict is True
    assert len(res.gpus) == 1
    assert res.gpus[0].gpu_name == "NVIDIA H100 80GB HBM3"
    assert len(recorded_calls) == 2
    assert recorded_calls[0][:3] == ["ssh", "-s", "qwen4-h100"]
    assert all("--force" not in arg for arg in recorded_calls[0])
    assert recorded_calls[1][:3] == ["exec", "-s", "qwen4-h100"]

    recorded_calls.clear()
    with patch.object(runner, "_run", side_effect=fake_run):
        direct_exec = runner.query_gpu_metrics(
            "qwen4-h100", prefer_exec=True, timeout=15.0
        )

    assert direct_exec.ok is True
    assert direct_exec.transport == ProbeTransportEnum.EXEC
    assert direct_exec.ssh_conflict is False
    assert len(recorded_calls) == 1
    assert recorded_calls[0][:3] == ["exec", "-s", "qwen4-h100"]


def test_runner_query_gpu_metrics_handles_timeout(tmp_path: Path) -> None:
    fake_bin = tmp_path / "colab"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    runner = ColabCliRunner(colab_binary=str(fake_bin))

    with (
        patch(
            "colab_grabber.runner.ensure_colab_ssh_key",
            return_value=tmp_path / "id_ed25519.pub",
        ),
        patch.object(
            runner,
            "_run",
            side_effect=subprocess.TimeoutExpired(cmd="colab", timeout=10.0),
        ),
    ):
        res = runner.query_gpu_metrics("qwen4", timeout=10.0)

    assert res.ok is False
    assert res.transport == ProbeTransportEnum.SSH
    assert res.error is not None
    assert "timed out" in res.error


def test_monitor_config_validation() -> None:
    with pytest.raises(ValueError, match="interval_seconds"):
        MonitorConfig(interval_seconds=2.0)
    with pytest.raises(ValueError, match="session_name"):
        MonitorConfig(session_name="   ", all_sessions=False)
    assert MonitorConfig(session_name="", all_sessions=True).all_sessions is True
    with pytest.raises(ValueError, match="retention_days"):
        MonitorConfig(retention_days=0)
    with pytest.raises(ValueError, match="max_samples"):
        MonitorConfig(max_samples=0)
    with pytest.raises(ValueError, match="probe_timeout_seconds"):
        MonitorConfig(probe_timeout_seconds=0)
    with pytest.raises(ValueError, match="initial_delay_seconds"):
        MonitorConfig(initial_delay_seconds=-1.0)
    with pytest.raises(ValueError, match="dedupe_window_seconds"):
        MonitorConfig(dedupe_window_seconds=-0.5)


def test_gpu_monitor_skips_when_within_dedupe_window(tmp_path: Path) -> None:
    store = GpuMetricsStore(tmp_path / "dedupe.db")
    sess = SessionInfo(
        name="qwen4-a100-hm",
        endpoint="ep-1",
        hardware="A100",
        shape="High-RAM",
        variant="GPU",
    )
    runner = _FakeMonitorRunner(sessions=[sess])
    t0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
    store.record_samples(
        [
            GpuLoadSample(
                recorded_at="2026-12-06T11:59:30Z",
                recorded_at_ts=int((t0 - timedelta(seconds=30)).timestamp()),
                session_name="qwen4-a100-hm",
                utilization_gpu_pct=20.0,
                status=MonitorSampleStatusEnum.OK.value,
            )
        ]
    )

    monitor = GpuMonitor(
        runner,
        store,
        console=_silent_console(),
        now_fn=lambda: t0,
        quiet=True,
    )
    skipped_tick = monitor.collect_once(
        MonitorConfig(session_name="auto", dedupe_window_seconds=48.0)
    )
    assert skipped_tick.target_sessions == 1
    assert skipped_tick.written_rows == 0
    assert runner.query_calls == []

    forced_tick = monitor.collect_once(
        MonitorConfig(session_name="auto", dedupe_window_seconds=0.0)
    )
    assert forced_tick.written_rows == 1
    assert len(runner.query_calls) == 1


def test_gpu_monitor_collect_once_remembers_exec_fallback_and_records_errors(
    tmp_path: Path,
) -> None:
    store = GpuMetricsStore(tmp_path / "monitor.db")
    sess = SessionInfo(
        name="qwen4-a100-hm",
        endpoint="ep-1",
        hardware="A100",
        shape="High-RAM",
        variant="GPU",
    )
    runner = _FakeMonitorRunner(
        sessions=[sess],
        results=[
            GpuMetricsQueryResult(
                ok=True,
                gpus=(
                    GpuMetricSnapshot(
                        gpu_index=0,
                        gpu_name="NVIDIA A100-SXM4-80GB",
                        utilization_gpu_pct=65.0,
                        utilization_memory_pct=42.0,
                        memory_used_mib=50000.0,
                        memory_total_mib=81920.0,
                        temperature_c=61.0,
                        power_draw_w=230.0,
                        power_limit_w=400.0,
                    ),
                ),
                transport=ProbeTransportEnum.EXEC,
                ssh_conflict=True,
            ),
            GpuMetricsQueryResult(
                ok=False,
                gpus=(),
                transport=ProbeTransportEnum.EXEC,
                error="kernel timeout",
            ),
        ],
    )
    base_time = datetime(2026, 12, 6, 10, 0, 0, tzinfo=UTC)
    times = [base_time, base_time + timedelta(minutes=1)]
    monitor = GpuMonitor(
        runner,
        store,
        console=_silent_console(),
        now_fn=lambda: times.pop(0),
        quiet=True,
    )
    cfg = MonitorConfig(session_name="auto", interval_seconds=60.0)

    first_tick = monitor.collect_once(cfg)
    second_tick = monitor.collect_once(cfg)

    assert first_tick.ok_count == 1
    assert first_tick.error_count == 0
    assert second_tick.ok_count == 0
    assert second_tick.error_count == 1
    assert runner.query_calls[0][1] is False
    assert runner.query_calls[1][1] is True

    rows = store.list_samples(limit=10)
    assert len(rows) == 2
    assert rows[0].status == MonitorSampleStatusEnum.ERROR.value
    assert rows[0].error_message == "kernel timeout"
    assert rows[1].status == MonitorSampleStatusEnum.OK.value
    assert rows[1].transport == ProbeTransportEnum.EXEC.value


def test_gpu_monitor_skips_when_no_sessions_and_filters_cpu_on_all_sessions(
    tmp_path: Path,
) -> None:
    store = GpuMetricsStore(tmp_path / "all.db")
    runner = _FakeMonitorRunner(sessions=[])
    monitor = GpuMonitor(runner, store, console=_silent_console(), quiet=True)

    empty_tick = monitor.collect_once(MonitorConfig(session_name="auto"))
    assert empty_tick.target_sessions == 0
    assert empty_tick.written_rows == 0
    assert store.list_samples(limit=10) == []

    runner.sessions = [
        SessionInfo(
            name="cpu-box",
            endpoint="ep-cpu",
            hardware="CPU",
            shape="Standard",
            variant="DEFAULT",
        ),
        SessionInfo(
            name="gpu-box",
            endpoint="ep-gpu",
            hardware="G4",
            shape="Standard",
            variant="GPU",
        ),
    ]
    all_tick = monitor.collect_once(MonitorConfig(all_sessions=True))
    assert all_tick.target_sessions == 1
    assert all_tick.ok_count == 1
    assert [call[0] for call in runner.query_calls] == ["gpu-box"]


def test_gpu_monitor_run_compensates_drift_and_prunes_retention(
    tmp_path: Path,
) -> None:
    store = GpuMetricsStore(tmp_path / "loop.db")
    sess = SessionInfo(
        name="qwen4",
        endpoint="ep-1",
        hardware="G4",
        shape="Standard",
        variant="GPU",
    )
    runner = _FakeMonitorRunner(sessions=[sess])

    class _FakeEvent(threading.Event):
        def __init__(self) -> None:
            super().__init__()
            self.wait_calls: list[float] = []

        def wait(self, timeout: float | None = None) -> bool:
            if timeout is not None:
                self.wait_calls.append(timeout)
            return self.is_set()

    fake_event = _FakeEvent()
    mono_values = iter([100.0, 104.0, 104.0, 160.0, 162.0])
    now_time = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
    store.record_samples(
        [
            monitor_old := GpuMonitor(
                runner, store, console=_silent_console(), quiet=True
            )
            .collect_once(MonitorConfig(session_name="qwen4"))
            .samples[0]
        ]
    )
    assert monitor_old.recorded_at_ts > 0
    store.prune_older_than(10**12)
    # Insert one expired sample (epoch 100) before running retention_days=1.
    store.record_samples(
        [
            GpuLoadSample(
                recorded_at="2020-01-01T00:00:00Z",
                recorded_at_ts=100,
                session_name="qwen4",
                utilization_gpu_pct=10.0,
                status=MonitorSampleStatusEnum.OK.value,
            )
        ]
    )

    runner.query_calls.clear()
    loop_monitor = GpuMonitor(
        runner,
        store,
        console=_silent_console(),
        stop_event=fake_event,
        now_fn=lambda: now_time,
        monotonic_fn=lambda: next(mono_values),
        quiet=True,
    )
    written = loop_monitor.run(
        MonitorConfig(
            session_name="qwen4",
            interval_seconds=60.0,
            max_samples=2,
            retention_days=1,
            initial_delay_seconds=5.0,
        )
    )

    assert written == 2
    assert fake_event.wait_calls[0] == pytest.approx(5.0)
    assert fake_event.wait_calls[1] == pytest.approx(56.0)
    rows = store.list_samples(limit=10)
    assert len(rows) == 2
    assert all(row.recorded_at_ts > 100 for row in rows)


def test_background_gpu_monitor_lifecycle_and_exception_isolation(
    tmp_path: Path,
) -> None:
    store = GpuMetricsStore(tmp_path / "bg.db")

    class _ExplodingRunner(_FakeMonitorRunner):
        def list_sessions(self) -> list[SessionInfo]:
            raise KeyError("unexpected boom")

    bg = BackgroundGpuMonitor(
        _ExplodingRunner(),
        store,
        MonitorConfig(session_name="qwen4", interval_seconds=60.0),
        console=_silent_console(),
        quiet=True,
    )
    with bg:
        bg.stop(timeout=2.0)


def test_cli_monitor_and_metrics_commands(tmp_path: Path) -> None:
    cli_runner = CliRunner()
    db_file = tmp_path / "cli_metrics.db"

    missing_plain = cli_runner.invoke(app, ["metrics", "--db-path", str(db_file)])
    assert missing_plain.exit_code == 0
    assert not db_file.exists()

    missing_res = cli_runner.invoke(
        app, ["metrics", "--db-path", str(db_file), "--json"]
    )
    assert missing_res.exit_code == 0
    assert not db_file.exists()
    missing_payload = json.loads(missing_res.stdout)
    assert missing_payload["summary"]["total_samples"] == 0
    assert missing_payload["samples"] == []

    fake_runner = _FakeMonitorRunner(
        sessions=[
            SessionInfo(
                name="qwen4-a100-hm",
                endpoint="ep-cli",
                hardware="A100",
                shape="High-RAM",
                variant="GPU",
            )
        ]
    )
    with patch("colab_grabber.cli._create_runner", return_value=fake_runner):
        mon_res = cli_runner.invoke(
            app, ["monitor", "--once", "--db-path", str(db_file)]
        )
    assert mon_res.exit_code == 0
    assert db_file.is_file()

    table_res = cli_runner.invoke(
        app,
        ["metrics", "--db-path", str(db_file)],
        env={"COLUMNS": "160"},
    )
    assert table_res.exit_code == 0
    assert "qwen4-a100-hm" in table_res.stdout
    assert "45%" in table_res.stdout

    json_res = cli_runner.invoke(
        app, ["metrics", "--db-path", str(db_file), "--hours", "0", "--json"]
    )
    assert json_res.exit_code == 0
    payload = json.loads(json_res.stdout)
    assert payload["summary"]["total_samples"] == 1
    assert payload["summary"]["ok_samples"] == 1
    assert len(payload["samples"]) == 1
    assert payload["samples"][0]["session_name"] == "qwen4-a100-hm"

    fail_runner = _FakeMonitorRunner(sessions=[])
    with patch("colab_grabber.cli._create_runner", return_value=fail_runner):
        fail_res = cli_runner.invoke(
            app, ["monitor", "--once", "--db-path", str(db_file)]
        )
    assert fail_res.exit_code == 1

    bad_tunnel = cli_runner.invoke(app, ["tunnel", "--monitor-interval", "1"])
    assert bad_tunnel.exit_code == 2
