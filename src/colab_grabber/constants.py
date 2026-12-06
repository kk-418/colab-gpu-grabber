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
DEFAULT_DEPLOY_WAIT_SECONDS = 480
DEFAULT_WEBHOOK_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_CONCURRENCY = 3
MAX_ALLOWED_CONCURRENCY = 4

RATE_LIMIT_BACKOFF_MULTIPLIER = 2.0
TUNNEL_RECONNECT_DELAY_SECONDS = 3.0

ENV_COLAB_ASSIGN_RETRIES = "COLAB_CLI_ASSIGN_RETRIES"
ENV_COLAB_REQUEST_TIMEOUT = "COLAB_CLI_REQUEST_TIMEOUT"

HIGH_MEM_SUFFIX = "hm"
COLAB_BINARY_NAME = "colab"
COLAB_FALLBACK_RELPATH = ".local/bin/colab"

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
