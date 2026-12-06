"""Wrapper and output parsers around the official `google-colab-cli` (`colab`)."""

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from colab_grabber.config import GpuTarget
from colab_grabber.constants import (
    AUTH_ERROR_PATTERNS,
    AUTO_SESSION_KEYWORD,
    COLAB_BINARY_NAME,
    COLAB_FALLBACK_RELPATH,
    ENV_COLAB_ASSIGN_RETRIES,
    ENV_COLAB_REQUEST_TIMEOUT,
    NBH_QUERY_PARAM_RE,
    NVIDIA_SMI_LINE_RE,
    RATE_LIMITED_PATTERNS,
    REJECTED_PATTERNS,
    SESSION_LINE_RE,
    SSH_ALREADY_ACTIVE_PATTERNS,
    SSH_DEFAULT_KEY_NAME,
    SSH_KEY_CANDIDATES,
    TOO_MANY_SESSIONS_PATTERNS,
    UNAVAILABLE_PATTERNS,
    USAGE_ASSIGNMENTS_RE,
    USAGE_BALANCE_RE,
    USAGE_RATE_RE,
)
from colab_grabber.enums import (
    HIGH_MEM_SUPPORTED_ACCELERATORS,
    AcceleratorEnum,
    AttemptOutcomeEnum,
)


class ColabBinaryNotFoundError(RuntimeError):
    """Raised when the `colab` CLI executable cannot be located."""


@dataclass(frozen=True)
class CommandResult:
    """Result from executing a subprocess command."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def combined_output(self) -> str:
        """Return stripped stdout and stderr joined by newline."""
        parts = [part.strip() for part in (self.stdout, self.stderr) if part.strip()]
        return "\n".join(parts)


@dataclass(frozen=True)
class UsageInfo:
    """Parsed output of `colab usage`."""

    balance_cu: float
    usage_rate: float
    active_assignments: int


@dataclass(frozen=True)
class SessionInfo:
    """Parsed line from `colab sessions`."""

    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str = ""
    status: str | None = None


@dataclass(frozen=True)
class GpuHardwareInfo:
    """Parsed GPU model and total memory from `nvidia-smi`."""

    name: str
    memory_mib: float

    @property
    def memory_gb(self) -> float:
        """Return VRAM capacity in GiB rounded to 1 decimal place."""
        return round(self.memory_mib / 1024.0, 1)


@dataclass(frozen=True)
class AssignAttemptResult:
    """Outcome of a single `colab new` attempt."""

    target: GpuTarget
    outcome: AttemptOutcomeEnum
    detail: str
    elapsed_seconds: float


def resolve_colab_binary(explicit_path: str | None = None) -> str:
    """Locate the `colab` CLI binary via explicit path, PATH, or ~/.local/bin."""
    if explicit_path:
        expanded = Path(explicit_path).expanduser()
        if expanded.is_file() and os.access(expanded, os.X_OK):
            return str(expanded)
        raise ColabBinaryNotFoundError(
            f"Explicit colab binary not executable: {explicit_path}"
        )

    from_path = shutil.which(COLAB_BINARY_NAME)
    if from_path:
        return from_path

    fallback = Path.home() / COLAB_FALLBACK_RELPATH
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)

    raise ColabBinaryNotFoundError(
        "Could not find `colab` executable. Install via `uv tool install "
        "google-colab-cli`."
    )


_ERROR_CLASSIFICATION_RULES = (
    (AttemptOutcomeEnum.AUTH_ERROR, AUTH_ERROR_PATTERNS),
    (AttemptOutcomeEnum.TOO_MANY_SESSIONS, TOO_MANY_SESSIONS_PATTERNS),
    (AttemptOutcomeEnum.REJECTED, REJECTED_PATTERNS),
    (AttemptOutcomeEnum.RATE_LIMITED, RATE_LIMITED_PATTERNS),
    (AttemptOutcomeEnum.UNAVAILABLE, UNAVAILABLE_PATTERNS),
)


def classify_assign_error(output: str) -> AttemptOutcomeEnum:
    """Classify failed `colab new` output by error priority."""
    sanitized = NBH_QUERY_PARAM_RE.sub("nbh=REDACTED", output)
    for outcome, patterns in _ERROR_CLASSIFICATION_RULES:
        if any(pattern.search(sanitized) is not None for pattern in patterns):
            return outcome
    return AttemptOutcomeEnum.UNKNOWN_ERROR


def parse_usage_output(output: str) -> UsageInfo:
    """Parse `colab usage` output into structured compute unit info."""
    balance_match = USAGE_BALANCE_RE.search(output)
    if balance_match is None:
        raise ValueError(
            f"Unable to parse compute unit balance from output: {output!r}"
        )

    rate_match = USAGE_RATE_RE.search(output)
    assignments_match = USAGE_ASSIGNMENTS_RE.search(output)

    return UsageInfo(
        balance_cu=float(balance_match.group(1)),
        usage_rate=float(rate_match.group(1)) if rate_match else 0.0,
        active_assignments=int(assignments_match.group(1)) if assignments_match else 0,
    )


def parse_sessions_output(output: str) -> list[SessionInfo]:
    """Parse `colab sessions` output lines into `SessionInfo` records."""
    sessions: list[SessionInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = SESSION_LINE_RE.match(line)
        if match is None:
            continue
        status = match.group("status")
        sessions.append(
            SessionInfo(
                name=match.group("name").strip(),
                endpoint=match.group("endpoint").strip(),
                hardware=match.group("hardware").strip(),
                shape=match.group("shape").strip(),
                variant=match.group("variant").strip(),
                status=status.strip() if status else None,
            )
        )
    return sessions


def parse_nvidia_smi_output(output: str) -> GpuHardwareInfo | None:
    """Parse `nvidia-smi --query-gpu=name,memory.total` CSV output."""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = NVIDIA_SMI_LINE_RE.match(line)
        if match is not None:
            return GpuHardwareInfo(
                name=match.group("name").strip(),
                memory_mib=float(match.group("memory_mib")),
            )
    return None


def _summarize_error(output: str) -> str:
    """Extract the most informative error tail line for concise status display."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return "no output"
    for line in reversed(lines):
        if not line.startswith(("│", "╭", "╰", "❱")):
            return line[:180]
    return lines[-1][:180]


def _is_ssh_session_conflict(output: str) -> bool:
    """Return True if `colab ssh` failed due to an occupied SSH slot (HTTP 429)."""
    return any(
        pattern.search(output) is not None for pattern in SSH_ALREADY_ACTIVE_PATTERNS
    )


def ensure_colab_ssh_key(ssh_dir: Path | None = None) -> Path:
    """Ensure an Ed25519/ECDSA SSH public key exists for `colab ssh`.

    `google-colab-cli` rejects RSA keys and requires `id_ed25519.pub` or
    `id_ecdsa.pub` in `~/.ssh`.
    """
    target_dir = ssh_dir if ssh_dir is not None else Path.home() / ".ssh"
    for name in SSH_KEY_CANDIDATES:
        candidate = target_dir / name
        if candidate.is_file():
            return candidate

    target_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(target_dir, 0o700)
    priv_path = target_dir / SSH_DEFAULT_KEY_NAME
    pub_path = target_dir / f"{SSH_DEFAULT_KEY_NAME}.pub"
    if not priv_path.exists():
        completed = subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0 or not pub_path.is_file():
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(f"无法生成 Ed25519 SSH 密钥: {detail}")
    elif not pub_path.is_file():
        completed = subprocess.run(
            ["ssh-keygen", "-y", "-f", str(priv_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(f"无法从 {priv_path} 导出公钥: {detail}")
        pub_path.write_text(completed.stdout.strip() + "\n", encoding="utf-8")
        os.chmod(pub_path, 0o644)

    return pub_path


def _is_gpu_session(session: SessionInfo) -> bool:
    return (
        session.variant.strip().upper() == "GPU"
        or session.hardware.strip().upper() != "CPU"
    )


def resolve_active_session(sessions: list[SessionInfo], requested: str) -> str:
    """Resolve `requested` (or `auto`) to an active Colab session name."""
    if not sessions:
        raise ValueError("当前没有活跃的 Colab 会话。")

    req = requested.strip()
    if not req or req.lower() == AUTO_SESSION_KEYWORD:
        for sess in sessions:
            if _is_gpu_session(sess):
                return sess.name
        return sessions[0].name

    for sess in sessions:
        if sess.name == req:
            return sess.name

    prefix_matches = [sess for sess in sessions if sess.name.startswith(f"{req}-")]
    if prefix_matches:
        for sess in prefix_matches:
            if _is_gpu_session(sess):
                return sess.name
        return prefix_matches[0].name

    active_list = ", ".join(f"{sess.name}({sess.hardware})" for sess in sessions)
    raise ValueError(f"未找到会话 '{req}'。当前活跃会话: {active_list}")


class ColabCliRunner:
    """Executes `colab` subcommands via subprocess."""

    def __init__(self, colab_binary: str | None = None) -> None:
        self._colab_binary = resolve_colab_binary(colab_binary)

    @property
    def colab_binary(self) -> str:
        """Return resolved `colab` executable path."""
        return self._colab_binary

    def _run(
        self,
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        timeout: float | None = None,
        stdin_text: str | None = None,
    ) -> CommandResult:
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)

        completed = subprocess.run(
            [self._colab_binary, *args],
            env=env,
            input=stdin_text,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return CommandResult(
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    def get_usage(self) -> UsageInfo:
        """Fetch current compute unit balance and burn rate."""
        result = self._run(["usage"], timeout=30.0)
        if result.returncode != 0:
            raise RuntimeError(
                f"`colab usage` failed ({result.returncode}): {result.combined_output}"
            )
        return parse_usage_output(result.combined_output)

    def list_sessions(self) -> list[SessionInfo]:
        """List active Colab sessions on the server."""
        result = self._run(["sessions"], timeout=30.0)
        if result.returncode != 0:
            raise RuntimeError(
                "`colab sessions` failed "
                f"({result.returncode}): {result.combined_output}"
            )
        return parse_sessions_output(result.combined_output)

    def try_assign(
        self,
        session_name: str,
        target: GpuTarget,
        request_timeout: float,
    ) -> AssignAttemptResult:
        """Attempt a single runtime assignment without internal CLI retries."""
        args = ["new", "-s", session_name]
        if target.accelerator != AcceleratorEnum.CPU:
            args.extend(["--gpu", target.accelerator.value])
        if target.high_mem and target.accelerator in HIGH_MEM_SUPPORTED_ACCELERATORS:
            args.append("--high-mem")

        extra_env = {
            ENV_COLAB_ASSIGN_RETRIES: "0",
            ENV_COLAB_REQUEST_TIMEOUT: str(request_timeout),
        }

        started = time.monotonic()
        try:
            result = self._run(
                args,
                extra_env=extra_env,
                timeout=request_timeout + 15.0,
            )
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - started
            return AssignAttemptResult(
                target=target,
                outcome=AttemptOutcomeEnum.UNAVAILABLE,
                detail=f"Request timed out after {elapsed:.1f}s",
                elapsed_seconds=elapsed,
            )

        elapsed = time.monotonic() - started
        output = result.combined_output
        if result.returncode == 0:
            return AssignAttemptResult(
                target=target,
                outcome=AttemptOutcomeEnum.SUCCESS,
                detail="Session READY",
                elapsed_seconds=elapsed,
            )

        outcome = classify_assign_error(output)
        return AssignAttemptResult(
            target=target,
            outcome=outcome,
            detail=_summarize_error(output),
            elapsed_seconds=elapsed,
        )

    def stop_session(self, session_name: str) -> CommandResult:
        """Stop and unassign an active session."""
        return self._run(["stop", "-s", session_name], timeout=45.0)

    def _run_ssh(
        self,
        session_name: str,
        remote_args: list[str],
        *,
        timeout: float | None = None,
        stdin_text: str | None = None,
    ) -> CommandResult:
        """Run a remote command via `colab ssh`, retrying with `--force` on 429."""
        ensure_colab_ssh_key()
        result = self._run(
            ["ssh", "-s", session_name, "--", *remote_args],
            timeout=timeout,
            stdin_text=stdin_text,
        )
        if result.returncode != 0 and _is_ssh_session_conflict(result.combined_output):
            return self._run(
                ["ssh", "--force", "-s", session_name, "--", *remote_args],
                timeout=timeout,
                stdin_text=stdin_text,
            )
        return result

    def query_gpu_hardware(self, session_name: str) -> GpuHardwareInfo | None:
        """Query actual GPU name and VRAM over SSH."""
        result = self._run_ssh(
            session_name,
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=45.0,
        )
        if result.returncode != 0:
            return None
        return parse_nvidia_smi_output(result.combined_output)

    def run_remote_bash(
        self,
        session_name: str,
        script: str,
        timeout: float | None = None,
    ) -> CommandResult:
        """Execute a bash script over SSH on the target Colab runtime."""
        return self._run_ssh(
            session_name,
            ["bash", "-s"],
            stdin_text=script,
            timeout=timeout,
        )
