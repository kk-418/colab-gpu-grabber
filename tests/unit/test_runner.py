"""Unit tests for `colab` CLI output parsers and error classification."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from colab_grabber.config import GpuTarget
from colab_grabber.enums import AcceleratorEnum, AttemptOutcomeEnum
from colab_grabber.runner import (
    ColabBinaryNotFoundError,
    ColabCliRunner,
    CommandResult,
    SessionInfo,
    classify_assign_error,
    ensure_colab_ssh_key,
    parse_nvidia_smi_output,
    parse_sessions_output,
    parse_usage_output,
    resolve_active_session,
    resolve_colab_binary,
)


def test_classify_assign_error_priorities() -> None:
    assert classify_assign_error("HTTP 503 Service Unavailable") == (
        AttemptOutcomeEnum.UNAVAILABLE
    )
    assert classify_assign_error("HTTP 429 Too Many Requests") == (
        AttemptOutcomeEnum.RATE_LIMITED
    )
    assert classify_assign_error("Backend rejected accelerator 'G4'") == (
        AttemptOutcomeEnum.REJECTED
    )
    assert classify_assign_error("Allocation refused (precondition failed)") == (
        AttemptOutcomeEnum.TOO_MANY_SESSIONS
    )
    assert classify_assign_error("HTTP 401 Unauthorized: invalid_grant") == (
        AttemptOutcomeEnum.AUTH_ERROR
    )
    assert classify_assign_error("HTTP 403 Forbidden") == (
        AttemptOutcomeEnum.AUTH_ERROR
    )
    assert classify_assign_error("google.auth.exceptions.RefreshError") == (
        AttemptOutcomeEnum.AUTH_ERROR
    )
    assert classify_assign_error("unexpected failure") == (
        AttemptOutcomeEnum.UNKNOWN_ERROR
    )


def test_classify_assign_error_ignores_digits_inside_nbh_uuid() -> None:
    raw = (
        "ColabRequestError: Failed to issue request POST "
        "https://colab.research.google.com/tun/m/assign?"
        "nbh=ab507e12_4aff_4031_4012_40042941251b........"
        "&variant=GPU&accelerator=G4: Service Unavailable"
    )
    assert classify_assign_error(raw) == AttemptOutcomeEnum.UNAVAILABLE


def test_parse_usage_output_valid() -> None:
    raw = (
        "Current balance: 2500.00 compute units\n"
        "Usage rate: 8.75/hr\n"
        "Active assignments: 1\n"
    )
    usage = parse_usage_output(raw)
    assert usage.balance_cu == pytest.approx(2500.0)
    assert usage.usage_rate == pytest.approx(8.75)
    assert usage.active_assignments == 1


def test_parse_usage_output_invalid_raises() -> None:
    with pytest.raises(ValueError, match="balance"):
        parse_usage_output("unexpected output")


def test_parse_sessions_output_parses_rows() -> None:
    raw = (
        "[qwen4] m-s-abc123 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        "[other] m-s-xyz999 | Hardware: A100 | Shape: High-RAM | "
        "Variant: GPU | Status: IDLE\n"
    )
    sessions = parse_sessions_output(raw)
    assert len(sessions) == 2
    assert sessions[0].name == "qwen4"
    assert sessions[0].hardware == "G4"
    assert sessions[1].shape == "High-RAM"
    assert sessions[1].status == "IDLE"


def test_parse_nvidia_smi_output() -> None:
    info = parse_nvidia_smi_output("NVIDIA RTX PRO 6000 Blackwell, 97871\n")
    assert info is not None
    assert info.name == "NVIDIA RTX PRO 6000 Blackwell"
    assert info.memory_gb == pytest.approx(95.6)


def test_resolve_colab_binary_missing_raises(tmp_path: Path) -> None:
    with (
        patch("colab_grabber.runner.shutil.which", return_value=None),
        patch("colab_grabber.runner.Path.home", return_value=tmp_path),
    ):
        with pytest.raises(ColabBinaryNotFoundError):
            resolve_colab_binary()


def test_try_assign_disables_internal_retries(tmp_path: Path) -> None:
    fake_bin = tmp_path / "colab"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    runner = ColabCliRunner(colab_binary=str(fake_bin))

    captured_calls: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        timeout: float | None = None,
        stdin_text: str | None = None,
    ) -> CommandResult:
        del timeout, stdin_text
        captured_calls.append((args, extra_env))
        return CommandResult(returncode=0, stdout="[colab] Session READY.", stderr="")

    with patch.object(runner, "_run", side_effect=fake_run):
        res = runner.try_assign(
            "qwen4",
            GpuTarget(AcceleratorEnum.A100, high_mem=True),
            request_timeout=40.0,
        )

    assert res.outcome == AttemptOutcomeEnum.SUCCESS
    assert captured_calls[0][0] == ["new", "-s", "qwen4", "--gpu", "A100", "--high-mem"]
    assert captured_calls[0][1] == {
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "40.0",
    }


def test_resolve_active_session_variants() -> None:
    sessions = [
        SessionInfo(
            name="cpu-box",
            endpoint="ep1",
            hardware="CPU",
            shape="Standard",
            variant="DEFAULT",
        ),
        SessionInfo(
            name="qwen4-a100-hm",
            endpoint="ep2",
            hardware="A100",
            shape="High-RAM",
            variant="GPU",
        ),
    ]
    assert resolve_active_session(sessions, "auto") == "qwen4-a100-hm"
    assert resolve_active_session(sessions, "cpu-box") == "cpu-box"
    assert resolve_active_session(sessions, "qwen4") == "qwen4-a100-hm"

    with pytest.raises(ValueError, match="没有活跃"):
        resolve_active_session([], "auto")
    with pytest.raises(ValueError, match="未找到会话"):
        resolve_active_session(sessions, "missing")


def test_ensure_colab_ssh_key_existing_and_generated(tmp_path: Path) -> None:
    ecdsa = tmp_path / "id_ecdsa.pub"
    ecdsa.write_text("ecdsa-sha2-nistp256 AAAA\n")
    assert ensure_colab_ssh_key(tmp_path) == ecdsa

    gen_dir = tmp_path / "new_ssh"

    def fake_keygen(
        args: list[str],
        *,
        text: bool = True,
        capture_output: bool = True,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        del text, capture_output, check
        priv = Path(args[-1])
        priv.write_text("PRIVATE")
        priv.with_suffix(".pub").write_text("ssh-ed25519 AAAA test@local\n")
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="", stderr=""
        )

    with patch("colab_grabber.runner.subprocess.run", side_effect=fake_keygen):
        pub = ensure_colab_ssh_key(gen_dir)

    assert pub == gen_dir / "id_ed25519.pub"
    assert pub.is_file()


def test_runner_ssh_retries_with_force_on_429(tmp_path: Path) -> None:
    fake_bin = tmp_path / "colab"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    runner = ColabCliRunner(colab_binary=str(fake_bin))

    calls: list[list[str]] = []

    def fake_run(
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        timeout: float | None = None,
        stdin_text: str | None = None,
    ) -> CommandResult:
        del extra_env, timeout, stdin_text
        calls.append(args)
        if len(calls) == 1:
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
            stdout="NVIDIA A100-SXM4-80GB, 81920\n",
            stderr="",
        )

    with (
        patch(
            "colab_grabber.runner.ensure_colab_ssh_key",
            return_value=tmp_path / "id_ed25519.pub",
        ),
        patch.object(runner, "_run", side_effect=fake_run),
    ):
        hw = runner.query_gpu_hardware("qwen4-a100-hm")

    assert hw is not None
    assert hw.name == "NVIDIA A100-SXM4-80GB"
    assert len(calls) == 2
    assert calls[0][:3] == ["ssh", "-s", "qwen4-a100-hm"]
    assert calls[1][:4] == ["ssh", "--force", "-s", "qwen4-a100-hm"]
