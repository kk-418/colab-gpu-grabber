"""Constants, defaults, error patterns, and parser expressions."""

import re

DEFAULT_SESSION_NAME = "qwen4"
DEFAULT_GPU_SPEC = "G4,H100"
DEFAULT_INTERVAL_SECONDS = 8.0
MIN_INTERVAL_SECONDS = 5.0
DEFAULT_JITTER_SECONDS = 3.0
DEFAULT_MAX_BACKOFF_SECONDS = 300.0
DEFAULT_MIN_CU = 5.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 45.0
DEFAULT_VLLM_PORT = 8000
DEFAULT_QWEN4_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_MAX_MODEL_LEN = 131072
DEFAULT_DEPLOY_WAIT_SECONDS = 900
DEFAULT_WEBHOOK_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_CONCURRENCY = 3
MAX_ALLOWED_CONCURRENCY = 4

AUTO_SESSION_KEYWORD = "auto"
DEFAULT_WORKFLOW_CONSOLE_URL = "http://127.0.0.1:5051"
DEFAULT_WF_CREDENTIAL_NAME = "qwen-colab"
DEFAULT_WF_MAX_CONCURRENCY = 4
DEFAULT_WF_PRIORITY = 100
DEFAULT_WF_TIMEOUT_SECONDS = 15.0
DEFAULT_WF_ENGINE = "qwen"
DEFAULT_QWEN4_EFFORTS: tuple[str, ...] = ("low", "high", "xhigh")
DEFAULT_QWEN4_DEFAULT_EFFORT = "high"

VLLM_NIGHTLY_INDEX_URL = "https://wheels.vllm.ai/nightly"
MIN_TRANSFORMERS_SPEC = "transformers>=5.26.0"

SSH_KEY_CANDIDATES: tuple[str, ...] = ("id_ed25519.pub", "id_ecdsa.pub")
SSH_DEFAULT_KEY_NAME = "id_ed25519"

RATE_LIMIT_BACKOFF_MULTIPLIER = 2.0
TUNNEL_RECONNECT_DELAY_SECONDS = 3.0

ENV_COLAB_ASSIGN_RETRIES = "COLAB_CLI_ASSIGN_RETRIES"
ENV_COLAB_REQUEST_TIMEOUT = "COLAB_CLI_REQUEST_TIMEOUT"

HIGH_MEM_SUFFIX = "hm"
COLAB_BINARY_NAME = "colab"
COLAB_FALLBACK_RELPATH = ".local/bin/colab"

DEFAULT_MONITOR_INTERVAL_SECONDS = 60.0
MIN_MONITOR_INTERVAL_SECONDS = 5.0
DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS = 30.0
TUNNEL_MONITOR_INITIAL_DELAY_SECONDS = 5.0
DEFAULT_METRICS_HOURS = 24.0
DEFAULT_METRICS_LIMIT = 30
DEFAULT_METRICS_API_LIMIT = 1440
MAX_METRICS_API_LIMIT = 10080
DEFAULT_MONITOR_API_HOST = "127.0.0.1"
DEFAULT_MONITOR_API_PORT = 8788
DEFAULT_MONITOR_WEB_PORT = 5178
DEFAULT_LIVE_STATUS_CACHE_SECONDS = 15.0
DEFAULT_DEDUPE_RATIO = 0.8
DEFAULT_METRICS_DB_RELPATH = ".local/share/colab-gpu-grabber/gpu_metrics.db"
ENV_COLAB_GRAB_DB_PATH = "COLAB_GRAB_DB_PATH"
RETENTION_PRUNE_INTERVAL_SECONDS = 3600.0
NVIDIA_SMI_METRICS_FIELDS = (
    "index,name,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,temperature.gpu,power.draw,power.limit"
)
NVIDIA_SMI_NA_TOKENS: frozenset[str] = frozenset(
    {"n/a", "[n/a]", "not supported", "[not supported]"}
)
REMOTE_NVIDIA_SMI_EXEC_SCRIPT = (
    "import subprocess as _sp, sys as _sys\n"
    f'_r = _sp.run(["nvidia-smi", "--query-gpu={NVIDIA_SMI_METRICS_FIELDS}", '
    '"--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)\n'
    "if _r.stdout:\n"
    "    print(_r.stdout, end='')\n"
    "if _r.returncode != 0:\n"
    "    if _r.stderr:\n"
    "        print(_r.stderr, file=_sys.stderr, end='')\n"
    "    _sys.exit(_r.returncode)\n"
)


def _compile_patterns(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pat, re.IGNORECASE) for pat in patterns)


NBH_QUERY_PARAM_RE = re.compile(r"nbh=[^&\s]+", re.IGNORECASE)

# Error patterns ordered from highest priority (fatal/auth) to transient.
# Status codes require an explicit HTTP/Status/Error prefix so random hex/UUID
# tokens in URLs never trigger false positives.
AUTH_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = _compile_patterns(
    r"\b(?:http|status|error)\s*(?:code\s*)?(?:401|403)\b",
    r"\bunauthorized\b",
    r"\bforbidden\b",
    r"\binvalid_grant\b",
    r"\brefresherror\b",
    r"\boauth[^\n]*(?:error|failed|expired|invalid)\b",
    r"\bcredentials[^\n]*(?:expired|invalid|missing|not found)\b",
    r"\bnot authenticated\b",
    r"\blogin required\b",
)
TOO_MANY_SESSIONS_PATTERNS: tuple[re.Pattern[str], ...] = _compile_patterns(
    r"\b(?:http|status|error)\s*(?:code\s*)?412\b",
    r"\ballocation refused\b",
    r"\bprecondition failed\b",
    r"\btoo many active sessions\b",
)
REJECTED_PATTERNS: tuple[re.Pattern[str], ...] = _compile_patterns(
    r"\b(?:http|status|error)\s*(?:code\s*)?400\b",
    r"\bbad request\b",
    r"\bbackend rejected accelerator\b",
    r"\bno quota or entitlement\b",
)
RATE_LIMITED_PATTERNS: tuple[re.Pattern[str], ...] = _compile_patterns(
    r"\b(?:http|status|error)\s*(?:code\s*)?429\b",
    r"\btoo many requests\b",
    r"\brate limit\b",
    r"\bquota exceeded\b",
)
UNAVAILABLE_PATTERNS: tuple[re.Pattern[str], ...] = _compile_patterns(
    r"\b(?:http|status|error)\s*(?:code\s*)?(?:502|503|504)\b",
    r"\bservice unavailable\b",
    r"\bbad gateway\b",
    r"\bgateway timeout\b",
    r"\breadtimeout\b",
    r"\bread timed out\b",
    r"\btimed out\b",
)
SSH_ALREADY_ACTIVE_PATTERNS: tuple[re.Pattern[str], ...] = _compile_patterns(
    r"already-active ssh session",
    r"ssh session limit reached",
    r"\bhttp\s*429\b",
    r"retry with `--force`",
)

# Regex patterns for parsing `colab usage`, `colab sessions`, and `nvidia-smi`.
USAGE_BALANCE_RE = re.compile(
    r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units",
    re.IGNORECASE,
)
USAGE_RATE_RE = re.compile(
    r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr",
    re.IGNORECASE,
)
USAGE_ASSIGNMENTS_RE = re.compile(
    r"Active assignments:\s*([0-9]+)",
    re.IGNORECASE,
)
SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*"
    r"Hardware:\s*(?P<hardware>[^|]+?)\s*\|\s*"
    r"Shape:\s*(?P<shape>[^|]+?)\s*\|\s*"
    r"Variant:\s*(?P<variant>[^|\n]+?)(?:\s*\|\s*Status:\s*(?P<status>.+))?$"
)
NVIDIA_SMI_LINE_RE = re.compile(
    r"^\s*(?P<name>[^,]+?)\s*,\s*(?P<memory_mib>[0-9]+(?:\.[0-9]+)?)\s*$"
)
