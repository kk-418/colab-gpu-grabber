"""Periodic GPU load monitoring loop and background daemon thread."""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from rich.console import Console

from colab_grabber.config import MonitorConfig
from colab_grabber.constants import (
    AUTO_SESSION_KEYWORD,
    DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    RETENTION_PRUNE_INTERVAL_SECONDS,
)
from colab_grabber.enums import MonitorSampleStatusEnum
from colab_grabber.metrics_store import GpuLoadSample, GpuMetricsStore
from colab_grabber.runner import (
    GpuMetricSnapshot,
    GpuMetricsQueryResult,
    SessionInfo,
    is_gpu_session,
    resolve_active_session,
)

logger = logging.getLogger(__name__)


class MonitorRunnerProtocol(Protocol):
    """Minimal runner interface required by `GpuMonitor`."""

    def list_sessions(self) -> list[SessionInfo]:
        """List active Colab sessions."""
        ...

    def query_gpu_metrics(
        self,
        session_name: str,
        *,
        prefer_exec: bool = False,
        timeout: float = DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    ) -> GpuMetricsQueryResult:
        """Query GPU load metrics for a Colab session."""
        ...


@dataclass(frozen=True)
class MonitorTickResult:
    """Outcome of a single GPU load polling tick."""

    recorded_at: str
    recorded_at_ts: int
    target_sessions: int
    written_rows: int
    ok_count: int
    error_count: int
    samples: tuple[GpuLoadSample, ...]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _format_gpu_sample_line(prefix: str, sample: GpuLoadSample) -> str:
    if sample.status != MonitorSampleStatusEnum.OK.value:
        return (
            f"[yellow]{prefix}{sample.session_name} 采集失败 "
            f"({sample.transport}): {sample.error_message}[/yellow]"
        )

    util_str = (
        f"{sample.utilization_gpu_pct:.0f}%"
        if sample.utilization_gpu_pct is not None
        else "N/A"
    )
    if sample.memory_used_mib is not None and sample.memory_total_mib is not None:
        vram_str = (
            f"{sample.memory_used_mib / 1024.0:.1f}/"
            f"{sample.memory_total_mib / 1024.0:.1f} GiB"
        )
    else:
        vram_str = "N/A"
    temp_str = (
        f"{sample.temperature_c:.0f}C" if sample.temperature_c is not None else "N/A"
    )
    power_str = (
        f"{sample.power_draw_w:.0f}W" if sample.power_draw_w is not None else "N/A"
    )
    return (
        f"[dim]{prefix}[{sample.recorded_at}] {sample.session_name} "
        f"gpu#{sample.gpu_index} ({sample.gpu_name}): "
        f"util={util_str} vram={vram_str} temp={temp_str} pwr={power_str} "
        f"via={sample.transport}[/dim]"
    )


def _sample_from_snapshot(
    *,
    recorded_at: str,
    recorded_at_ts: int,
    session: SessionInfo,
    snapshot: GpuMetricSnapshot,
    transport: str,
) -> GpuLoadSample:
    return GpuLoadSample(
        recorded_at=recorded_at,
        recorded_at_ts=recorded_at_ts,
        session_name=session.name,
        endpoint=session.endpoint,
        hardware=session.hardware,
        gpu_index=snapshot.gpu_index,
        gpu_name=snapshot.gpu_name,
        utilization_gpu_pct=snapshot.utilization_gpu_pct,
        utilization_memory_pct=snapshot.utilization_memory_pct,
        memory_used_mib=snapshot.memory_used_mib,
        memory_total_mib=snapshot.memory_total_mib,
        memory_used_pct=snapshot.memory_used_pct,
        temperature_c=snapshot.temperature_c,
        power_draw_w=snapshot.power_draw_w,
        power_limit_w=snapshot.power_limit_w,
        transport=transport,
        status=MonitorSampleStatusEnum.OK.value,
        error_message="",
    )


class GpuMonitor:
    """Queries Colab GPU utilization periodically and persists samples to SQLite."""

    def __init__(
        self,
        runner: MonitorRunnerProtocol,
        store: GpuMetricsStore,
        *,
        console: Console | None = None,
        stop_event: threading.Event | None = None,
        now_fn: Callable[[], datetime] = _utc_now,
        monotonic_fn: Callable[[], float] = time.monotonic,
        log_prefix: str = "",
        quiet: bool = False,
    ) -> None:
        self._runner = runner
        self._store = store
        self._console = console or Console()
        self._stop_event = stop_event or threading.Event()
        self._now = now_fn
        self._monotonic = monotonic_fn
        self._log_prefix = log_prefix
        self._quiet = quiet
        self._prefer_exec_keys: set[tuple[str, str]] = set()
        self._last_prune_monotonic: float | None = None

    def _resolve_target_sessions(self, config: MonitorConfig) -> list[SessionInfo]:
        req = config.session_name.strip()
        try:
            sessions = self._runner.list_sessions()
        except RuntimeError as exc:
            if config.all_sessions or req.lower() == AUTO_SESSION_KEYWORD:
                if not self._quiet:
                    self._console.print(
                        f"[yellow]{self._log_prefix}列举会话失败，跳过本轮采样: "
                        f"{exc}[/yellow]"
                    )
                return []
            return [
                SessionInfo(
                    name=req,
                    endpoint="",
                    hardware="",
                    shape="",
                    variant="GPU",
                )
            ]

        if config.all_sessions:
            gpu_sessions = [sess for sess in sessions if is_gpu_session(sess)]
            if not gpu_sessions and not self._quiet:
                self._console.print(
                    f"[dim]{self._log_prefix}当前无活跃 GPU 会话，跳过本轮采样。[/dim]"
                )
            return gpu_sessions

        try:
            resolved_name = resolve_active_session(sessions, config.session_name)
        except ValueError as exc:
            if not self._quiet:
                self._console.print(
                    f"[dim]{self._log_prefix}{exc} 跳过本轮采样。[/dim]"
                )
            return []

        return [sess for sess in sessions if sess.name == resolved_name]

    def _maybe_prune_retention(
        self,
        config: MonitorConfig,
        recorded_at_ts: int,
    ) -> None:
        if config.retention_days is None:
            return
        now_mono = self._monotonic()
        if (
            self._last_prune_monotonic is not None
            and (now_mono - self._last_prune_monotonic)
            < RETENTION_PRUNE_INTERVAL_SECONDS
        ):
            return
        cutoff_ts = recorded_at_ts - config.retention_days * 86400
        self._store.prune_older_than(cutoff_ts)
        self._last_prune_monotonic = now_mono

    def collect_once(self, config: MonitorConfig) -> MonitorTickResult:
        """Probe target session(s) once and persist the resulting samples."""
        raw_now = self._now()
        now_utc = (
            raw_now.astimezone(UTC)
            if raw_now.tzinfo is not None
            else raw_now.replace(tzinfo=UTC)
        )
        recorded_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        recorded_at_ts = int(now_utc.timestamp())

        target_sessions = self._resolve_target_sessions(config)
        samples: list[GpuLoadSample] = []
        ok_count = 0
        error_count = 0

        for sess in target_sessions:
            if config.dedupe_window_seconds > 0:
                latest_ts = self._store.latest_sample_ts(sess.name)
                if (
                    latest_ts is not None
                    and (recorded_at_ts - latest_ts) < config.dedupe_window_seconds
                ):
                    if not self._quiet:
                        self._console.print(
                            f"[dim]{self._log_prefix}{sess.name} 距上次采样不足 "
                            f"{config.dedupe_window_seconds:.0f}s，跳过重复探测。[/dim]"
                        )
                    continue

            key = (sess.name, sess.endpoint)
            prefer_exec = key in self._prefer_exec_keys
            result = self._runner.query_gpu_metrics(
                sess.name,
                prefer_exec=prefer_exec,
                timeout=config.probe_timeout_seconds,
            )
            if result.ssh_conflict:
                self._prefer_exec_keys.add(key)

            if result.ok:
                for snapshot in result.gpus:
                    samples.append(
                        _sample_from_snapshot(
                            recorded_at=recorded_at,
                            recorded_at_ts=recorded_at_ts,
                            session=sess,
                            snapshot=snapshot,
                            transport=result.transport.value,
                        )
                    )
                    ok_count += 1
            else:
                samples.append(
                    GpuLoadSample(
                        recorded_at=recorded_at,
                        recorded_at_ts=recorded_at_ts,
                        session_name=sess.name,
                        endpoint=sess.endpoint,
                        hardware=sess.hardware,
                        gpu_index=0,
                        gpu_name=sess.hardware,
                        transport=result.transport.value,
                        status=MonitorSampleStatusEnum.ERROR.value,
                        error_message=result.error or "unknown error",
                    )
                )
                error_count += 1

        written_rows = self._store.record_samples(samples)
        if not self._quiet:
            for sample in samples:
                self._console.print(_format_gpu_sample_line(self._log_prefix, sample))

        self._maybe_prune_retention(config, recorded_at_ts)

        return MonitorTickResult(
            recorded_at=recorded_at,
            recorded_at_ts=recorded_at_ts,
            target_sessions=len(target_sessions),
            written_rows=written_rows,
            ok_count=ok_count,
            error_count=error_count,
            samples=tuple(samples),
        )

    def run(self, config: MonitorConfig) -> int:
        """Run the periodic GPU load monitoring loop until stopped or capped."""
        total_written = 0
        iterations = 0

        if config.initial_delay_seconds > 0:
            if self._stop_event.wait(config.initial_delay_seconds):
                return 0

        try:
            while not self._stop_event.is_set():
                tick_started = self._monotonic()
                tick = self.collect_once(config)
                total_written += tick.written_rows
                iterations += 1

                if config.max_samples is not None and iterations >= config.max_samples:
                    break
                if self._stop_event.is_set():
                    break

                elapsed = self._monotonic() - tick_started
                wait_seconds = max(0.0, config.interval_seconds - elapsed)
                if self._stop_event.wait(wait_seconds):
                    break
        except KeyboardInterrupt:
            if not self._quiet:
                self._console.print("\n[yellow]GPU 负载监控已停止。[/yellow]")

        return total_written


class BackgroundGpuMonitor:
    """Context manager running `GpuMonitor` in a daemon background thread."""

    def __init__(
        self,
        runner: MonitorRunnerProtocol,
        store: GpuMetricsStore,
        config: MonitorConfig,
        *,
        console: Console | None = None,
        log_prefix: str = "[monitor] ",
        quiet: bool = False,
        stop_timeout: float = 5.0,
    ) -> None:
        self._stop_event = threading.Event()
        self._config = config
        self._console = console or Console()
        self._stop_timeout = stop_timeout
        self._monitor = GpuMonitor(
            runner,
            store,
            console=self._console,
            stop_event=self._stop_event,
            log_prefix=log_prefix,
            quiet=quiet,
        )
        self._thread: threading.Thread | None = None

    def _run_loop(self) -> None:
        try:
            self._monitor.run(self._config)
        except Exception as exc:  # pragma: no cover - defensive isolation
            logger.warning("Background GPU monitor exited unexpectedly: %s", exc)

    def start(self) -> None:
        """Start the background monitoring thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="colab-gpu-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the background monitor to stop and wait up to `timeout` seconds."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def __enter__(self) -> "BackgroundGpuMonitor":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop(timeout=self._stop_timeout)
