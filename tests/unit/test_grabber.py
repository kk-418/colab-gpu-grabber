"""Unit tests for the `GpuGrabber` polling and backoff engine."""

import threading
import time

from rich.console import Console

from colab_grabber.config import GpuTarget, GrabConfig
from colab_grabber.enums import AcceleratorEnum, AttemptOutcomeEnum
from colab_grabber.grabber import GpuGrabber
from colab_grabber.runner import (
    AssignAttemptResult,
    CommandResult,
    GpuHardwareInfo,
    SessionInfo,
    UsageInfo,
)


class FakeRunner:
    """In-memory fake runner for deterministic grabber tests."""

    def __init__(
        self,
        *,
        usage: UsageInfo | None = None,
        sessions: list[SessionInfo] | None = None,
        outcomes: list[AttemptOutcomeEnum] | None = None,
        hardware_sequence: list[GpuHardwareInfo | None] | None = None,
    ) -> None:
        self.usage = usage or UsageInfo(
            balance_cu=2500.0,
            usage_rate=0.0,
            active_assignments=0,
        )
        self.sessions = sessions or []
        self.outcomes = list(outcomes or [])
        self.hardware_sequence = list(hardware_sequence or [])
        self.assigned_targets: list[GpuTarget] = []
        self.stopped_sessions: list[str] = []

    def get_usage(self) -> UsageInfo:
        return self.usage

    def list_sessions(self) -> list[SessionInfo]:
        return list(self.sessions)

    def try_assign(
        self,
        session_name: str,
        target: GpuTarget,
        request_timeout: float,
    ) -> AssignAttemptResult:
        del session_name, request_timeout
        self.assigned_targets.append(target)
        outcome = (
            self.outcomes.pop(0) if self.outcomes else AttemptOutcomeEnum.UNAVAILABLE
        )
        return AssignAttemptResult(
            target=target,
            outcome=outcome,
            detail=outcome.value,
            elapsed_seconds=1.0,
        )

    def stop_session(self, session_name: str) -> CommandResult:
        self.stopped_sessions.append(session_name)
        return CommandResult(returncode=0, stdout="stopped", stderr="")

    def query_gpu_hardware(self, session_name: str) -> GpuHardwareInfo | None:
        del session_name
        if self.hardware_sequence:
            return self.hardware_sequence.pop(0)
        return GpuHardwareInfo(name="NVIDIA H100 80GB HBM3", memory_mib=81559.0)


def _silent_console() -> Console:
    return Console(quiet=True)


def test_grabber_reuses_existing_session() -> None:
    runner = FakeRunner(
        sessions=[
            SessionInfo(
                name="qwen4",
                endpoint="m-s-1",
                hardware="G4",
                shape="Standard",
                variant="GPU",
            )
        ],
        hardware_sequence=[
            GpuHardwareInfo(name="NVIDIA RTX PRO 6000", memory_mib=97871.0)
        ],
    )
    grabber = GpuGrabber(runner, console=_silent_console())
    cfg = GrabConfig(targets=(GpuTarget(AcceleratorEnum.G4),), notify=False)
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert report.reused is True
    assert report.attempts == 0
    assert runner.assigned_targets == []


def test_grabber_aborts_when_balance_below_min_cu() -> None:
    runner = FakeRunner(
        usage=UsageInfo(balance_cu=2.5, usage_rate=0.0, active_assignments=0)
    )
    grabber = GpuGrabber(runner, console=_silent_console())
    cfg = GrabConfig(
        targets=(GpuTarget(AcceleratorEnum.G4),),
        min_cu=5.0,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is False
    assert "below min_cu" in report.stop_reason
    assert report.attempts == 0


def test_grabber_rotates_after_503_and_notifies_on_success() -> None:
    sleeps: list[float] = []
    notifications: list[tuple[str, str]] = []
    runner = FakeRunner(
        outcomes=[
            AttemptOutcomeEnum.UNAVAILABLE,  # G4 round 1
            AttemptOutcomeEnum.UNAVAILABLE,  # H100 round 1
            AttemptOutcomeEnum.SUCCESS,  # G4 round 2
        ],
        hardware_sequence=[
            GpuHardwareInfo(name="NVIDIA RTX PRO 6000", memory_mib=97871.0)
        ],
    )

    def record_notify(title: str, message: str) -> bool:
        notifications.append((title, message))
        return True

    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _: 0.0,
        macos_notify_fn=record_notify,
    )
    cfg = GrabConfig(
        targets=(
            GpuTarget(AcceleratorEnum.G4),
            GpuTarget(AcceleratorEnum.H100),
        ),
        interval_seconds=20.0,
        notify=True,
    )
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert report.attempts == 3
    assert report.target == GpuTarget(AcceleratorEnum.G4)
    assert sleeps == [20.0]
    assert len(notifications) == 1


def test_grabber_doubles_backoff_on_rate_limit() -> None:
    sleeps: list[float] = []
    runner = FakeRunner(
        outcomes=[
            AttemptOutcomeEnum.RATE_LIMITED,
            AttemptOutcomeEnum.RATE_LIMITED,
            AttemptOutcomeEnum.SUCCESS,
        ]
    )
    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _: 0.0,
        macos_notify_fn=lambda _t, _m: True,
    )
    cfg = GrabConfig(
        targets=(GpuTarget(AcceleratorEnum.G4),),
        interval_seconds=15.0,
        max_backoff_seconds=50.0,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert sleeps == [30.0, 50.0]


def test_grabber_drops_rejected_target_and_stops_when_pool_empty() -> None:
    runner = FakeRunner(
        outcomes=[
            AttemptOutcomeEnum.REJECTED,
            AttemptOutcomeEnum.REJECTED,
        ]
    )
    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        sleep_fn=lambda _s: None,
    )
    cfg = GrabConfig(
        targets=(
            GpuTarget(AcceleratorEnum.G4),
            GpuTarget(AcceleratorEnum.H100),
        ),
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is False
    assert report.attempts == 2
    assert "rejected" in report.stop_reason.lower()


def test_grabber_stops_immediately_on_412_or_auth_error() -> None:
    for fatal in (
        AttemptOutcomeEnum.TOO_MANY_SESSIONS,
        AttemptOutcomeEnum.AUTH_ERROR,
    ):
        runner = FakeRunner(outcomes=[fatal])
        grabber = GpuGrabber(runner, console=_silent_console())
        cfg = GrabConfig(
            targets=(
                GpuTarget(AcceleratorEnum.G4),
                GpuTarget(AcceleratorEnum.H100),
            ),
            notify=False,
        )
        report = grabber.run(cfg)
        assert report.succeeded is False
        assert report.attempts == 1


def test_grabber_releases_insufficient_vram_and_retries() -> None:
    runner = FakeRunner(
        outcomes=[
            AttemptOutcomeEnum.SUCCESS,
            AttemptOutcomeEnum.SUCCESS,
        ],
        hardware_sequence=[
            GpuHardwareInfo(name="NVIDIA A100-SXM4-40GB", memory_mib=40960.0),
            GpuHardwareInfo(name="NVIDIA A100-SXM4-80GB", memory_mib=81920.0),
        ],
    )
    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        sleep_fn=lambda _s: None,
        jitter_fn=lambda _: 0.0,
        macos_notify_fn=lambda _t, _m: True,
    )
    cfg = GrabConfig(
        targets=(GpuTarget(AcceleratorEnum.A100, high_mem=True),),
        min_vram_gb=70,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert report.attempts == 2
    assert runner.stopped_sessions == ["qwen4"]
    assert report.hardware is not None
    assert report.hardware.memory_gb == 80.0


class ConcurrentFakeRunner:
    """Thread-safe fake runner keyed by session name for concurrent grab tests."""

    def __init__(
        self,
        *,
        outcomes_by_target: dict[str, list[AttemptOutcomeEnum]],
        delays_by_target: dict[str, float] | None = None,
        hardware_by_session: dict[str, GpuHardwareInfo] | None = None,
        sessions: list[SessionInfo] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._outcomes = {k: list(v) for k, v in outcomes_by_target.items()}
        self._delays = delays_by_target or {}
        self._hardware = hardware_by_session or {}
        self._sessions = list(sessions or [])
        self.assigned_sessions: list[tuple[str, str]] = []
        self.stopped_sessions: list[str] = []

    def get_usage(self) -> UsageInfo:
        return UsageInfo(balance_cu=2500.0, usage_rate=0.0, active_assignments=0)

    def list_sessions(self) -> list[SessionInfo]:
        return list(self._sessions)

    def try_assign(
        self,
        session_name: str,
        target: GpuTarget,
        request_timeout: float,
    ) -> AssignAttemptResult:
        del request_timeout
        delay = self._delays.get(target.label, 0.0)
        if delay > 0:
            time.sleep(delay)
        with self._lock:
            self.assigned_sessions.append((session_name, target.label))
            queue = self._outcomes.get(target.label, [])
            outcome = queue.pop(0) if queue else AttemptOutcomeEnum.UNAVAILABLE
        return AssignAttemptResult(
            target=target,
            outcome=outcome,
            detail=outcome.value,
            elapsed_seconds=delay,
        )

    def stop_session(self, session_name: str) -> CommandResult:
        with self._lock:
            self.stopped_sessions.append(session_name)
        return CommandResult(returncode=0, stdout="stopped", stderr="")

    def query_gpu_hardware(self, session_name: str) -> GpuHardwareInfo | None:
        return self._hardware.get(session_name)


def test_concurrent_keeps_higher_priority_and_stops_extra_winner() -> None:
    runner = ConcurrentFakeRunner(
        outcomes_by_target={
            "G4": [AttemptOutcomeEnum.SUCCESS],
            "H100": [AttemptOutcomeEnum.SUCCESS],
        },
        delays_by_target={"G4": 0.05, "H100": 0.0},
        hardware_by_session={
            "qwen4-g4": GpuHardwareInfo("NVIDIA RTX PRO 6000", 97871.0),
            "qwen4-h100": GpuHardwareInfo("NVIDIA H100 80GB HBM3", 81559.0),
        },
    )
    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        macos_notify_fn=lambda _t, _m: True,
    )
    cfg = GrabConfig(
        targets=(
            GpuTarget(AcceleratorEnum.G4),
            GpuTarget(AcceleratorEnum.H100),
        ),
        concurrent=True,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert report.session_name == "qwen4-g4"
    assert report.target == GpuTarget(AcceleratorEnum.G4)
    assert runner.stopped_sessions == ["qwen4-h100"]


def test_concurrent_falls_back_to_second_winner_if_first_vram_too_small() -> None:
    runner = ConcurrentFakeRunner(
        outcomes_by_target={
            "A100:hm": [AttemptOutcomeEnum.SUCCESS],
            "H100": [AttemptOutcomeEnum.SUCCESS],
        },
        hardware_by_session={
            "qwen4-a100-hm": GpuHardwareInfo("NVIDIA A100-SXM4-40GB", 40960.0),
            "qwen4-h100": GpuHardwareInfo("NVIDIA H100 80GB HBM3", 81559.0),
        },
    )
    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        macos_notify_fn=lambda _t, _m: True,
    )
    cfg = GrabConfig(
        targets=(
            GpuTarget(AcceleratorEnum.A100, high_mem=True),
            GpuTarget(AcceleratorEnum.H100),
        ),
        min_vram_gb=70,
        concurrent=True,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert report.session_name == "qwen4-h100"
    assert runner.stopped_sessions == ["qwen4-a100-hm"]


def test_concurrent_sleeps_once_per_round_and_respects_max_attempts() -> None:
    sleeps: list[float] = []
    runner = ConcurrentFakeRunner(
        outcomes_by_target={
            "G4": [AttemptOutcomeEnum.UNAVAILABLE, AttemptOutcomeEnum.UNAVAILABLE],
            "H100": [AttemptOutcomeEnum.UNAVAILABLE],
        },
    )
    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _: 0.0,
    )
    cfg = GrabConfig(
        targets=(
            GpuTarget(AcceleratorEnum.G4),
            GpuTarget(AcceleratorEnum.H100),
        ),
        interval_seconds=20.0,
        max_attempts=3,
        concurrent=True,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is False
    assert report.attempts == 3
    assert sleeps == [20.0]


def test_concurrent_reuses_existing_candidate_session() -> None:
    runner = ConcurrentFakeRunner(
        outcomes_by_target={},
        sessions=[
            SessionInfo(
                name="qwen4-g4",
                endpoint="m-s-g4",
                hardware="G4",
                shape="Standard",
                variant="GPU",
            )
        ],
        hardware_by_session={
            "qwen4-g4": GpuHardwareInfo("NVIDIA RTX PRO 6000", 97871.0),
        },
    )
    grabber = GpuGrabber(runner, console=_silent_console())
    cfg = GrabConfig(
        targets=(
            GpuTarget(AcceleratorEnum.G4),
            GpuTarget(AcceleratorEnum.H100),
        ),
        concurrent=True,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert report.reused is True
    assert report.session_name == "qwen4-g4"
    assert runner.assigned_sessions == []


def test_grabber_keeps_constant_interval_across_many_503_rounds() -> None:
    sleeps: list[float] = []
    runner = FakeRunner(
        outcomes=[
            AttemptOutcomeEnum.UNAVAILABLE,
            AttemptOutcomeEnum.UNAVAILABLE,
            AttemptOutcomeEnum.UNAVAILABLE,
            AttemptOutcomeEnum.UNAVAILABLE,
            AttemptOutcomeEnum.UNAVAILABLE,
            AttemptOutcomeEnum.SUCCESS,
        ]
    )
    grabber = GpuGrabber(
        runner,
        console=_silent_console(),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _: 0.0,
        macos_notify_fn=lambda _t, _m: True,
    )
    cfg = GrabConfig(
        targets=(GpuTarget(AcceleratorEnum.G4),),
        interval_seconds=5.0,
        notify=False,
    )
    report = grabber.run(cfg)

    assert report.succeeded is True
    assert sleeps == [5.0, 5.0, 5.0, 5.0, 5.0]
