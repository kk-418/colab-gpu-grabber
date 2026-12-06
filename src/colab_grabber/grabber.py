"""Responsible Colab GPU polling and acquisition engine."""

import random
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Protocol

from rich.console import Console

from colab_grabber.config import GpuTarget, GrabConfig, candidate_session_name
from colab_grabber.constants import RATE_LIMIT_BACKOFF_MULTIPLIER
from colab_grabber.enums import AcceleratorEnum, AttemptOutcomeEnum
from colab_grabber.notifier import notify_macos, notify_webhook
from colab_grabber.runner import (
    AssignAttemptResult,
    CommandResult,
    GpuHardwareInfo,
    SessionInfo,
    UsageInfo,
)


class GrabberRunnerProtocol(Protocol):
    """Minimal runner interface required by `GpuGrabber`."""

    def get_usage(self) -> UsageInfo:
        """Fetch current account compute unit balance."""
        ...

    def list_sessions(self) -> list[SessionInfo]:
        """List active Colab sessions."""
        ...

    def try_assign(
        self,
        session_name: str,
        target: GpuTarget,
        request_timeout: float,
    ) -> AssignAttemptResult:
        """Attempt one runtime assignment."""
        ...

    def stop_session(self, session_name: str) -> CommandResult:
        """Stop and release an active runtime."""
        ...

    def query_gpu_hardware(self, session_name: str) -> GpuHardwareInfo | None:
        """Query actual GPU model and VRAM via SSH."""
        ...


@dataclass(frozen=True)
class GrabReport:
    """Summary of a GPU grabbing run."""

    succeeded: bool
    reused: bool
    session_name: str
    target: GpuTarget | None
    hardware: GpuHardwareInfo | None
    attempts: int
    elapsed_seconds: float
    stop_reason: str


def _default_jitter(max_jitter: float) -> float:
    if max_jitter <= 0:
        return 0.0
    return random.uniform(0.0, max_jitter)


def _target_from_session(session: SessionInfo) -> GpuTarget | None:
    """Best-effort parse of `GpuTarget` from a `SessionInfo` row."""
    hw_upper = session.hardware.strip().upper()
    if hw_upper == "CPU":
        acc = AcceleratorEnum.CPU
    else:
        try:
            acc = AcceleratorEnum(hw_upper)
        except ValueError:
            return None
    high_mem = "high-ram" in session.shape.lower()
    return GpuTarget(accelerator=acc, high_mem=high_mem)


def _chunk_targets(
    targets: list[GpuTarget],
    chunk_size: int,
) -> list[list[GpuTarget]]:
    return [
        targets[idx : idx + chunk_size] for idx in range(0, len(targets), chunk_size)
    ]


class GpuGrabber:
    """Polls Colab runtime assignment until a target GPU is acquired or stopped."""

    def __init__(
        self,
        runner: GrabberRunnerProtocol,
        *,
        console: Console | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float], float] = _default_jitter,
        macos_notify_fn: Callable[[str, str], bool] = notify_macos,
        webhook_notify_fn: Callable[
            [str, str, str, dict[str, str | int | float]], bool
        ] = notify_webhook,
    ) -> None:
        self._runner = runner
        self._console = console or Console()
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._jitter = jitter_fn
        self._notify_macos = macos_notify_fn
        self._notify_webhook = webhook_notify_fn

    def _fail_report(
        self,
        session_name: str,
        attempts: int,
        started_at: float,
        reason: str,
    ) -> GrabReport:
        return GrabReport(
            succeeded=False,
            reused=False,
            session_name=session_name,
            target=None,
            hardware=None,
            attempts=attempts,
            elapsed_seconds=self._clock() - started_at,
            stop_reason=reason,
        )

    def _emit_notifications(
        self,
        config: GrabConfig,
        session_name: str,
        target: GpuTarget | None,
        hardware: GpuHardwareInfo | None,
        attempts: int,
        elapsed: float,
    ) -> None:
        hw_label = (
            f"{hardware.name} ({hardware.memory_gb:.1f} GB)"
            if hardware is not None
            else (target.label if target is not None else "Unknown GPU")
        )
        title = "Colab GPU 已就绪"
        message = (
            f"会话 {session_name} 已成功分配 {hw_label}（共 {attempts} 次尝试）"
        )
        if config.notify:
            self._notify_macos(title, message)
        if config.webhook_url:
            payload: dict[str, str | int | float] = {
                "session": session_name,
                "target": target.label if target is not None else "",
                "hardware": hw_label,
                "attempts": attempts,
                "elapsed_seconds": round(elapsed, 1),
            }
            self._notify_webhook(config.webhook_url, title, message, payload)

    def _sleep_with_timeout_cap(
        self,
        wait_seconds: float,
        started_at: float,
        timeout_seconds: float | None,
    ) -> bool:
        """Sleep up to `wait_seconds`, returning False if timeout has elapsed."""
        if timeout_seconds is not None:
            remaining = timeout_seconds - (self._clock() - started_at)
            if remaining <= 0:
                return False
            wait_seconds = min(wait_seconds, remaining)
        if wait_seconds > 0:
            self._sleep(wait_seconds)
        return True

    def _find_reusable_session(
        self,
        config: GrabConfig,
        started_at: float,
    ) -> GrabReport | None:
        existing_sessions = self._runner.list_sessions()
        by_name = {sess.name: sess for sess in existing_sessions}

        ordered_names = [config.session_name]
        if config.concurrent:
            for target in config.targets:
                cand_name = candidate_session_name(
                    config.session_name, target, concurrent=True
                )
                if cand_name not in ordered_names:
                    ordered_names.append(cand_name)

        for name in ordered_names:
            sess = by_name.get(name)
            if sess is None:
                continue
            hardware = (
                self._runner.query_gpu_hardware(sess.name)
                if config.verify_gpu
                else None
            )
            reused_target = _target_from_session(sess)
            self._console.print(
                f"[green]Reusing active session '{sess.name}' "
                f"({sess.hardware} / {sess.shape}).[/green]"
            )
            return GrabReport(
                succeeded=True,
                reused=True,
                session_name=sess.name,
                target=reused_target,
                hardware=hardware,
                attempts=0,
                elapsed_seconds=self._clock() - started_at,
                stop_reason="Reused existing active session",
            )
        return None

    def _select_winner_and_cleanup(
        self,
        config: GrabConfig,
        successes: list[tuple[GpuTarget, str]],
        attempts: int,
        started_at: float,
    ) -> GrabReport | None:
        winner: tuple[GpuTarget, str, GpuHardwareInfo | None] | None = None
        for target, cand_session in successes:
            if winner is not None:
                winner_session = winner[1]
                self._console.print(
                    f"[yellow]Releasing extra session '{cand_session}' "
                    f"({target.label}) in favor of '{winner_session}'...[/yellow]"
                )
                self._runner.stop_session(cand_session)
                continue

            hardware = (
                self._runner.query_gpu_hardware(cand_session)
                if config.verify_gpu
                else None
            )
            if (
                config.min_vram_gb is not None
                and hardware is not None
                and hardware.memory_gb < float(config.min_vram_gb)
            ):
                self._console.print(
                    f"[yellow]Allocated {hardware.name} "
                    f"({hardware.memory_gb:.1f} GB) on '{cand_session}' is below "
                    f"--min-vram-gb {config.min_vram_gb}; "
                    "stopping session and continuing...[/yellow]"
                )
                self._runner.stop_session(cand_session)
                continue

            winner = (target, cand_session, hardware)

        if winner is None:
            return None

        win_target, win_session, win_hw = winner
        elapsed = self._clock() - started_at
        self._emit_notifications(
            config, win_session, win_target, win_hw, attempts, elapsed
        )
        return GrabReport(
            succeeded=True,
            reused=False,
            session_name=win_session,
            target=win_target,
            hardware=win_hw,
            attempts=attempts,
            elapsed_seconds=elapsed,
            stop_reason="GPU acquired",
        )

    def _run_concurrent_batch(
        self,
        config: GrabConfig,
        batch: list[GpuTarget],
        attempt_start: int,
    ) -> list[tuple[GpuTarget, str, AssignAttemptResult]]:
        submitted: list[tuple[GpuTarget, str, Future[AssignAttemptResult]]] = []
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            for idx, target in enumerate(batch, start=1):
                cand_session = candidate_session_name(
                    config.session_name, target, concurrent=True
                )
                self._console.print(
                    f"[bold][Attempt #{attempt_start + idx}][/bold] Requesting "
                    f"[yellow]{target.label}[/yellow] concurrently for "
                    f"'{cand_session}'..."
                )
                future = executor.submit(
                    self._runner.try_assign,
                    cand_session,
                    target,
                    config.request_timeout_seconds,
                )
                submitted.append((target, cand_session, future))

            try:
                wait([item[2] for item in submitted])
            except KeyboardInterrupt:
                wait([item[2] for item in submitted])
                for _, cand_session, future in submitted:
                    if not future.cancelled():
                        res = future.result()
                        if res.outcome == AttemptOutcomeEnum.SUCCESS:
                            self._console.print(
                                f"[yellow]Interrupted; cleaning up acquired "
                                f"session '{cand_session}'...[/yellow]"
                            )
                            self._runner.stop_session(cand_session)
                raise

        return [
            (target, cand_session, future.result())
            for target, cand_session, future in submitted
        ]

    def _run_serial_round(
        self,
        config: GrabConfig,
        active_targets: list[GpuTarget],
        attempts: int,
        current_backoff: float,
        started_at: float,
    ) -> tuple[GrabReport | None, int, float, bool]:
        """Run one serial priority round.

        Returns `(terminal_report, new_attempts, new_backoff, slept_in_round)`.
        """
        slept_since_last_attempt = False
        for target in list(active_targets):
            if config.max_attempts is not None and attempts >= config.max_attempts:
                return (
                    self._fail_report(
                        config.session_name,
                        attempts,
                        started_at,
                        f"Reached max_attempts ({config.max_attempts})",
                    ),
                    attempts,
                    current_backoff,
                    slept_since_last_attempt,
                )
            if (
                config.timeout_seconds is not None
                and (self._clock() - started_at) >= config.timeout_seconds
            ):
                return (
                    self._fail_report(
                        config.session_name,
                        attempts,
                        started_at,
                        "Timed out waiting for GPU allocation",
                    ),
                    attempts,
                    current_backoff,
                    slept_since_last_attempt,
                )

            attempts += 1
            slept_since_last_attempt = False
            self._console.print(
                f"[bold][Attempt #{attempts}][/bold] Requesting "
                f"[yellow]{target.label}[/yellow] for '{config.session_name}'..."
            )
            result = self._runner.try_assign(
                config.session_name,
                target,
                config.request_timeout_seconds,
            )

            if result.outcome == AttemptOutcomeEnum.SUCCESS:
                report = self._select_winner_and_cleanup(
                    config,
                    [(target, config.session_name)],
                    attempts,
                    started_at,
                )
                if report is not None:
                    return report, attempts, current_backoff, False
                continue

            if result.outcome == AttemptOutcomeEnum.REJECTED:
                self._console.print(
                    f"[red]Target {target.label} rejected by backend "
                    f"({result.detail}); removing from candidate pool.[/red]"
                )
                if target in active_targets:
                    active_targets.remove(target)
                continue

            if result.outcome == AttemptOutcomeEnum.TOO_MANY_SESSIONS:
                reason = (
                    "Too many active sessions (HTTP 412). "
                    "Run `colab sessions` and `colab stop` to release old VMs."
                )
                self._console.print(f"[red]{reason}[/red]")
                return (
                    self._fail_report(
                        config.session_name, attempts, started_at, reason
                    ),
                    attempts,
                    current_backoff,
                    False,
                )

            if result.outcome == AttemptOutcomeEnum.AUTH_ERROR:
                reason = (
                    "Authentication error. Run `colab logout` and re-auth "
                    "your Google account before retrying."
                )
                self._console.print(f"[red]{reason}[/red]")
                return (
                    self._fail_report(
                        config.session_name, attempts, started_at, reason
                    ),
                    attempts,
                    current_backoff,
                    False,
                )

            if result.outcome == AttemptOutcomeEnum.RATE_LIMITED:
                current_backoff = min(
                    current_backoff * RATE_LIMIT_BACKOFF_MULTIPLIER,
                    config.max_backoff_seconds,
                )
                wait_s = current_backoff + self._jitter(config.jitter_seconds)
                self._console.print(
                    f"[yellow]Rate limited (429) on {target.label}; "
                    f"backing off {wait_s:.1f}s...[/yellow]"
                )
                if not self._sleep_with_timeout_cap(
                    wait_s, started_at, config.timeout_seconds
                ):
                    return (
                        self._fail_report(
                            config.session_name,
                            attempts,
                            started_at,
                            "Timed out waiting for GPU allocation",
                        ),
                        attempts,
                        current_backoff,
                        True,
                    )
                return None, attempts, current_backoff, True

            self._console.print(
                f"[dim]{target.label} unavailable ({result.outcome.value}: "
                f"{result.detail}) in {result.elapsed_seconds:.1f}s[/dim]"
            )

        return None, attempts, current_backoff, slept_since_last_attempt

    def _run_concurrent_round(
        self,
        config: GrabConfig,
        active_targets: list[GpuTarget],
        attempts: int,
        current_backoff: float,
        started_at: float,
    ) -> tuple[GrabReport | None, int, float, bool]:
        """Run one concurrent priority round in `max_concurrency` batches."""
        batches = _chunk_targets(list(active_targets), config.max_concurrency)
        for batch in batches:
            if config.max_attempts is not None:
                remaining = config.max_attempts - attempts
                if remaining <= 0:
                    return (
                        self._fail_report(
                            config.session_name,
                            attempts,
                            started_at,
                            f"Reached max_attempts ({config.max_attempts})",
                        ),
                        attempts,
                        current_backoff,
                        False,
                    )
                batch = batch[:remaining]

            if (
                config.timeout_seconds is not None
                and (self._clock() - started_at) >= config.timeout_seconds
            ):
                return (
                    self._fail_report(
                        config.session_name,
                        attempts,
                        started_at,
                        "Timed out waiting for GPU allocation",
                    ),
                    attempts,
                    current_backoff,
                    False,
                )

            results = self._run_concurrent_batch(config, batch, attempts)
            attempts += len(results)

            successes: list[tuple[GpuTarget, str]] = []
            fatal_reason: str | None = None
            rate_limited_labels: list[str] = []

            for target, cand_session, res in results:
                if res.outcome == AttemptOutcomeEnum.SUCCESS:
                    successes.append((target, cand_session))
                elif res.outcome == AttemptOutcomeEnum.REJECTED:
                    self._console.print(
                        f"[red]Target {target.label} rejected by backend "
                        f"({res.detail}); removing from candidate pool.[/red]"
                    )
                    if target in active_targets:
                        active_targets.remove(target)
                elif res.outcome == AttemptOutcomeEnum.TOO_MANY_SESSIONS:
                    fatal_reason = (
                        "Too many active sessions (HTTP 412). "
                        "Run `colab sessions` and `colab stop` to release old VMs."
                    )
                elif res.outcome == AttemptOutcomeEnum.AUTH_ERROR:
                    fatal_reason = (
                        "Authentication error. Run `colab logout` and re-auth "
                        "your Google account before retrying."
                    )
                elif res.outcome == AttemptOutcomeEnum.RATE_LIMITED:
                    rate_limited_labels.append(target.label)
                else:
                    self._console.print(
                        f"[dim]{target.label} unavailable ({res.outcome.value}: "
                        f"{res.detail}) in {res.elapsed_seconds:.1f}s[/dim]"
                    )

            if successes:
                report = self._select_winner_and_cleanup(
                    config, successes, attempts, started_at
                )
                if report is not None:
                    return report, attempts, current_backoff, False

            if fatal_reason is not None:
                self._console.print(f"[red]{fatal_reason}[/red]")
                return (
                    self._fail_report(
                        config.session_name, attempts, started_at, fatal_reason
                    ),
                    attempts,
                    current_backoff,
                    False,
                )

            if rate_limited_labels:
                current_backoff = min(
                    current_backoff * RATE_LIMIT_BACKOFF_MULTIPLIER,
                    config.max_backoff_seconds,
                )
                wait_s = current_backoff + self._jitter(config.jitter_seconds)
                self._console.print(
                    f"[yellow]Rate limited (429) on "
                    f"{', '.join(rate_limited_labels)}; "
                    f"backing off {wait_s:.1f}s...[/yellow]"
                )
                if not self._sleep_with_timeout_cap(
                    wait_s, started_at, config.timeout_seconds
                ):
                    return (
                        self._fail_report(
                            config.session_name,
                            attempts,
                            started_at,
                            "Timed out waiting for GPU allocation",
                        ),
                        attempts,
                        current_backoff,
                        True,
                    )
                return None, attempts, current_backoff, True

        return None, attempts, current_backoff, False

    def run(self, config: GrabConfig) -> GrabReport:
        """Execute the GPU grabber loop until success, fatal error, or limit."""
        started_at = self._clock()
        attempts = 0

        if config.reuse_existing:
            reused = self._find_reusable_session(config, started_at)
            if reused is not None:
                return reused

        usage = self._runner.get_usage()
        if usage.balance_cu < config.min_cu:
            reason = (
                f"Compute unit balance {usage.balance_cu:.2f} is below "
                f"min_cu={config.min_cu:.2f}."
            )
            self._console.print(f"[red]{reason}[/red]")
            return self._fail_report(config.session_name, 0, started_at, reason)

        mode_desc = (
            f"concurrent(max={config.max_concurrency})"
            if config.concurrent
            else "serial"
        )
        self._console.print(
            f"[cyan]Account CU balance: {usage.balance_cu:.2f} | "
            f"Mode: {mode_desc} | "
            f"Targets: {', '.join(t.label for t in config.targets)} | "
            f"Session: {config.session_name}[/cyan]"
        )

        active_targets = list(config.targets)
        current_backoff = config.interval_seconds
        consecutive_failed_rounds = 0

        try:
            while active_targets:
                if (
                    config.timeout_seconds is not None
                    and (self._clock() - started_at) >= config.timeout_seconds
                ):
                    return self._fail_report(
                        config.session_name,
                        attempts,
                        started_at,
                        "Timed out waiting for GPU allocation",
                    )

                if config.concurrent:
                    report, attempts, current_backoff, slept = (
                        self._run_concurrent_round(
                            config,
                            active_targets,
                            attempts,
                            current_backoff,
                            started_at,
                        )
                    )
                else:
                    report, attempts, current_backoff, slept = self._run_serial_round(
                        config,
                        active_targets,
                        attempts,
                        current_backoff,
                        started_at,
                    )

                if report is not None:
                    return report
                if not active_targets:
                    break
                if (
                    config.max_attempts is not None
                    and attempts >= config.max_attempts
                ):
                    return self._fail_report(
                        config.session_name,
                        attempts,
                        started_at,
                        f"Reached max_attempts ({config.max_attempts})",
                    )
                if slept:
                    continue

                consecutive_failed_rounds += 1
                current_backoff = config.interval_seconds
                jitter_s = self._jitter(config.jitter_seconds)
                wait_s = current_backoff + jitter_s
                self._console.print(
                    f"[dim]Round #{consecutive_failed_rounds} finished without a GPU. "
                    f"Sleeping {wait_s:.1f}s before next round...[/dim]"
                )
                if not self._sleep_with_timeout_cap(
                    wait_s, started_at, config.timeout_seconds
                ):
                    return self._fail_report(
                        config.session_name,
                        attempts,
                        started_at,
                        "Timed out waiting for GPU allocation",
                    )

            return self._fail_report(
                config.session_name,
                attempts,
                started_at,
                "All candidate GPU targets were rejected by backend",
            )
        except KeyboardInterrupt:
            self._console.print("\n[yellow]Interrupted by user (Ctrl+C).[/yellow]")
            return self._fail_report(
                config.session_name,
                attempts,
                started_at,
                "Interrupted by user (Ctrl+C)",
            )
