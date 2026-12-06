"""Configuration dataclasses and GPU target specification parser."""

from dataclasses import dataclass
from pathlib import Path

from colab_grabber.constants import (
    AUTO_SESSION_KEYWORD,
    DEFAULT_DEPLOY_WAIT_SECONDS,
    DEFAULT_INTERVAL_SECONDS,
    DEFAULT_JITTER_SECONDS,
    DEFAULT_MAX_BACKOFF_SECONDS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MIN_CU,
    DEFAULT_MONITOR_INTERVAL_SECONDS,
    DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    DEFAULT_QWEN4_MODEL,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_SESSION_NAME,
    DEFAULT_VLLM_PORT,
    DEFAULT_WF_CREDENTIAL_NAME,
    DEFAULT_WF_MAX_CONCURRENCY,
    DEFAULT_WF_PRIORITY,
    DEFAULT_WF_TIMEOUT_SECONDS,
    DEFAULT_WORKFLOW_CONSOLE_URL,
    HIGH_MEM_SUFFIX,
    MAX_ALLOWED_CONCURRENCY,
    MIN_INTERVAL_SECONDS,
    MIN_MONITOR_INTERVAL_SECONDS,
)
from colab_grabber.enums import HIGH_MEM_SUPPORTED_ACCELERATORS, AcceleratorEnum


@dataclass(frozen=True)
class GpuTarget:
    """Single GPU/runtime candidate requested during grabbing."""

    accelerator: AcceleratorEnum
    high_mem: bool = False

    @property
    def label(self) -> str:
        """Return display label such as `G4` or `A100:hm`."""
        if self.high_mem:
            return f"{self.accelerator.value}:{HIGH_MEM_SUFFIX}"
        return self.accelerator.value


def candidate_session_name(
    base_session: str,
    target: GpuTarget,
    *,
    concurrent: bool,
) -> str:
    """Return the Colab session name to use for a specific candidate target."""
    if not concurrent:
        return base_session
    acc_slug = target.accelerator.value.lower()
    if target.high_mem:
        return f"{base_session}-{acc_slug}-{HIGH_MEM_SUFFIX}"
    return f"{base_session}-{acc_slug}"


def parse_gpu_targets(spec: str) -> list[GpuTarget]:
    """Parse a comma-separated GPU priority list like `G4,H100,A100:hm`."""
    raw_items = [item.strip() for item in spec.split(",") if item.strip()]
    if not raw_items:
        raise ValueError("GPU target specification cannot be empty.")

    supported_hm_names = "/".join(
        acc.value for acc in sorted(HIGH_MEM_SUPPORTED_ACCELERATORS, key=str)
    )
    valid_names = ", ".join(acc.value for acc in AcceleratorEnum)

    parsed: list[GpuTarget] = []
    seen: set[GpuTarget] = set()
    for raw in raw_items:
        parts = [p.strip() for p in raw.split(":")]
        if len(parts) > 2 or not parts[0]:
            raise ValueError(
                f"Invalid GPU target '{raw}'. "
                f"Expected <ACC> or <ACC>:{HIGH_MEM_SUFFIX}."
            )

        acc_token = parts[0].upper()
        try:
            accelerator = AcceleratorEnum(acc_token)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported accelerator '{parts[0]}'. Supported: {valid_names}."
            ) from exc

        high_mem = False
        if len(parts) == 2:
            suffix = parts[1].lower()
            if suffix not in {HIGH_MEM_SUFFIX, "high-mem", "high_mem"}:
                raise ValueError(
                    f"Unsupported modifier ':{parts[1]}' on '{raw}'. "
                    f"Use ':{HIGH_MEM_SUFFIX}'."
                )
            if accelerator not in HIGH_MEM_SUPPORTED_ACCELERATORS:
                raise ValueError(
                    f"Accelerator '{accelerator.value}' does not support "
                    f"':hm' / --high-mem. Only {supported_hm_names} support it."
                )
            high_mem = True

        target = GpuTarget(accelerator=accelerator, high_mem=high_mem)
        if target not in seen:
            seen.add(target)
            parsed.append(target)

    return parsed


@dataclass(frozen=True)
class GrabConfig:
    """Configuration controlling the GPU grabber polling loop."""

    targets: tuple[GpuTarget, ...]
    session_name: str = DEFAULT_SESSION_NAME
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS
    jitter_seconds: float = DEFAULT_JITTER_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS
    max_attempts: int | None = None
    timeout_seconds: float | None = None
    min_cu: float = DEFAULT_MIN_CU
    min_vram_gb: int | None = None
    verify_gpu: bool = True
    reuse_existing: bool = True
    notify: bool = True
    webhook_url: str | None = None
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    concurrent: bool = False
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY

    def __post_init__(self) -> None:
        if not self.targets:
            raise ValueError("At least one GPU target is required.")
        if not self.session_name.strip():
            raise ValueError("Session name cannot be empty.")
        if self.interval_seconds < MIN_INTERVAL_SECONDS:
            raise ValueError(
                f"interval_seconds must be >= {MIN_INTERVAL_SECONDS:.0f}s "
                "to avoid aggressive polling."
            )
        if self.jitter_seconds < 0:
            raise ValueError("jitter_seconds must be >= 0.")
        if self.max_backoff_seconds < self.interval_seconds:
            raise ValueError("max_backoff_seconds must be >= interval_seconds.")
        if self.min_cu < 0:
            raise ValueError("min_cu must be >= 0.")
        if self.max_attempts is not None and self.max_attempts <= 0:
            raise ValueError("max_attempts must be > 0 when provided.")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0 when provided.")
        if self.min_vram_gb is not None and self.min_vram_gb <= 0:
            raise ValueError("min_vram_gb must be > 0 when provided.")
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be > 0.")
        if not (1 <= self.max_concurrency <= MAX_ALLOWED_CONCURRENCY):
            raise ValueError(
                f"max_concurrency must be between 1 and {MAX_ALLOWED_CONCURRENCY}."
            )


@dataclass(frozen=True)
class DeployConfig:
    """Configuration for deploying Qwen4 vLLM on an active Colab session."""

    session_name: str = DEFAULT_SESSION_NAME
    model: str = DEFAULT_QWEN4_MODEL
    port: int = DEFAULT_VLLM_PORT
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    api_key: str = ""
    enable_nvfp4: bool = True
    use_rust_frontend: bool = False
    wait_ready_seconds: int = DEFAULT_DEPLOY_WAIT_SECONDS

    def __post_init__(self) -> None:
        if not self.session_name.strip():
            raise ValueError("session_name cannot be empty.")
        if not self.model.strip():
            raise ValueError("model cannot be empty.")
        if not (1 <= self.port <= 65535):
            raise ValueError("port must be between 1 and 65535.")
        if self.max_model_len <= 0:
            raise ValueError("max_model_len must be > 0.")
        if self.wait_ready_seconds <= 0:
            raise ValueError("wait_ready_seconds must be > 0.")


@dataclass(frozen=True)
class WorkflowConsoleConfig:
    """Configuration for registering Colab Qwen4 endpoints into workflow-console."""

    base_url: str = DEFAULT_WORKFLOW_CONSOLE_URL
    credential_name: str = DEFAULT_WF_CREDENTIAL_NAME
    max_concurrency: int = DEFAULT_WF_MAX_CONCURRENCY
    priority: int = DEFAULT_WF_PRIORITY
    timeout_seconds: float = DEFAULT_WF_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("workflow-console base_url cannot be empty.")
        if not self.credential_name.strip():
            raise ValueError("credential_name cannot be empty.")
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be > 0.")
        if self.priority < 0:
            raise ValueError("priority must be >= 0.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")


@dataclass(frozen=True)
class MonitorConfig:
    """Configuration controlling periodic Colab GPU load monitoring."""

    session_name: str = AUTO_SESSION_KEYWORD
    all_sessions: bool = False
    interval_seconds: float = DEFAULT_MONITOR_INTERVAL_SECONDS
    probe_timeout_seconds: float = DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS
    db_path: Path | None = None
    retention_days: int | None = None
    max_samples: int | None = None
    initial_delay_seconds: float = 0.0
    dedupe_window_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not self.all_sessions and not self.session_name.strip():
            raise ValueError(
                "session_name cannot be empty unless all_sessions is True."
            )
        if self.interval_seconds < MIN_MONITOR_INTERVAL_SECONDS:
            raise ValueError(
                f"interval_seconds must be >= {MIN_MONITOR_INTERVAL_SECONDS:.0f}s."
            )
        if self.probe_timeout_seconds <= 0:
            raise ValueError("probe_timeout_seconds must be > 0.")
        if self.retention_days is not None and self.retention_days <= 0:
            raise ValueError("retention_days must be > 0 when provided.")
        if self.max_samples is not None and self.max_samples <= 0:
            raise ValueError("max_samples must be > 0 when provided.")
        if self.initial_delay_seconds < 0:
            raise ValueError("initial_delay_seconds must be >= 0.")
        if self.dedupe_window_seconds < 0:
            raise ValueError("dedupe_window_seconds must be >= 0.")
