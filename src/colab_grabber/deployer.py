"""Qwen4 vLLM deployment script generator and SSH tunnel helpers."""

import secrets
import shlex
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from rich.console import Console

from colab_grabber.config import DeployConfig
from colab_grabber.constants import (
    MIN_TRANSFORMERS_SPEC,
    TUNNEL_RECONNECT_DELAY_SECONDS,
    VLLM_NIGHTLY_INDEX_URL,
)
from colab_grabber.runner import CommandResult, ensure_colab_ssh_key


class DeployerRunnerProtocol(Protocol):
    """Minimal runner interface required by `deploy_qwen4`."""

    def run_remote_bash(
        self,
        session_name: str,
        script: str,
        timeout: float | None = None,
    ) -> CommandResult:
        """Execute a bash script over SSH on the active Colab runtime."""
        ...


def generate_api_key() -> str:
    """Generate a random bearer API key formatted as `sk-qwen4-<24hex>`."""
    return f"sk-qwen4-{secrets.token_hex(12)}"


def build_vllm_deploy_script(config: DeployConfig) -> str:
    """Build the remote bash script that installs uv/vLLM and serves Qwen4."""
    model_q = shlex.quote(config.model)
    max_len = str(config.max_model_len)
    port = str(config.port)
    wait_iters = max(1, (config.wait_ready_seconds + 4) // 5)
    index_url_q = shlex.quote(VLLM_NIGHTLY_INDEX_URL)
    transformers_q = shlex.quote(MIN_TRANSFORMERS_SPEC)

    vllm_flags: list[str] = [
        f"  --host 127.0.0.1 --port {port} \\",
    ]
    if config.api_key:
        vllm_flags.append(f"  --api-key {shlex.quote(config.api_key)} \\")
    vllm_flags.extend(
        [
            "  --trust-remote-code \\",
            "  --enable-prefix-caching \\",
            "  --tensor-parallel-size 1 \\",
            f"  --max-model-len {max_len} \\",
            "  --disable-flashinfer-autotune \\",
        ]
    )
    if config.enable_nvfp4:
        vllm_flags.extend(
            [
                "  --kv-cache-dtype nvfp4 \\",
                "  --attention-config.indexer_kv_dtype fp8 \\",
            ]
        )
    else:
        vllm_flags.extend(
            [
                "  --kv-cache-dtype auto \\",
                "  --attention-config.indexer_kv_dtype bf16 \\",
            ]
        )
    vllm_flags.extend(
        [
            "  --enable-auto-tool-choice \\",
            "  --tool-call-parser qwen4 \\",
            "  --reasoning-parser qwen4 \\",
            '  --speculative-config \'{"method":"mtp","num_speculative_tokens":3,'
            '"index_share_for_mtp_iteration":true}\' \\',
        ]
    )

    rust_frontend_line = (
        "export VLLM_USE_RUST_FRONTEND=1\n" if config.use_rust_frontend else ""
    )
    if config.api_key:
        auth_header_arg = shlex.quote(f"Authorization: Bearer {config.api_key}")
        models_curl = f"curl -sf -H {auth_header_arg} http://127.0.0.1:{port}/v1/models"
    else:
        models_curl = f"curl -sf http://127.0.0.1:{port}/v1/models"

    flags_block = "\n".join(vllm_flags)
    return f"""set -euo pipefail

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x /usr/local/bin/uv ]; then
  UV_BIN="/usr/local/bin/uv"
fi
if [ -z "$UV_BIN" ]; then
  pip install -q uv
  UV_BIN="$(command -v uv)"
fi

if [ ! -d /content/qwen4-env ]; then
  "$UV_BIN" venv /content/qwen4-env --python 3.12
fi
"$UV_BIN" pip install --python /content/qwen4-env/bin/python \\
  -U --prerelease=allow \\
  vllm {transformers_q} accelerate hf_transfer \\
  --torch-backend=auto --extra-index-url {index_url_q}

export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -d /usr/local/cuda/bin ]; then
  export CUDA_HOME=/usr/local/cuda
  export PATH="/usr/local/cuda/bin:$PATH"
fi
{rust_frontend_line}
pkill -f "vllm serve" >/dev/null 2>&1 || true
sleep 1
rm -f /tmp/vllm.log

nohup /content/qwen4-env/bin/vllm serve {model_q} \\
{flags_block}
  </dev/null > /tmp/vllm.log 2>&1 &

echo "STARTED_VLLM pid=$!"
for i in $(seq 1 {wait_iters}); do
  if curl -sf http://127.0.0.1:{port}/health >/dev/null 2>&1 \\
    || grep -q "Application startup complete" /tmp/vllm.log 2>/dev/null; then
    {models_curl} >/dev/null 2>&1 || true
    echo "VLLM_READY"
    tail -n 20 /tmp/vllm.log || true
    exit 0
  fi
  if ! pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "VLLM_EXITED_EARLY"
    tail -n 80 /tmp/vllm.log || true
    exit 1
  fi
  sleep 5
done

echo "VLLM_TIMEOUT"
tail -n 60 /tmp/vllm.log || true
exit 1
"""


def build_ssh_tunnel_command(
    colab_binary: str,
    session_name: str,
    local_port: int,
    remote_port: int,
    *,
    force: bool = False,
) -> list[str]:
    """Construct the OpenSSH port-forwarding command via `colab ssh --proxy-mode`."""
    force_flag = "--force " if force else ""
    proxy_cmd = (
        f"{shlex.quote(colab_binary)} ssh --proxy-mode {force_flag}"
        f"-s {shlex.quote(session_name)}"
    )
    return [
        "ssh",
        "-N",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-L",
        f"{local_port}:127.0.0.1:{remote_port}",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        f"root@colab-{session_name}",
    ]


def deploy_qwen4(
    runner: DeployerRunnerProtocol,
    config: DeployConfig,
) -> CommandResult:
    """Install and start Qwen4 vLLM on an active Colab session."""
    script = build_vllm_deploy_script(config)
    return runner.run_remote_bash(
        config.session_name,
        script,
        timeout=float(config.wait_ready_seconds + 360),
    )


def run_ssh_tunnel(
    colab_binary: str,
    session_name: str,
    local_port: int,
    remote_port: int,
    *,
    auto_reconnect: bool = True,
    force: bool = False,
    force_on_reconnect: bool = True,
    console: Console | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    ensure_key_fn: Callable[[], Path] = ensure_colab_ssh_key,
) -> int:
    """Run and optionally keep-alive an SSH port forward until Ctrl+C."""
    out = console or Console()
    ensure_key_fn()
    out.print(
        f"[cyan]Starting SSH tunnel: http://127.0.0.1:{local_port} "
        f"-> {session_name}:127.0.0.1:{remote_port} (Ctrl+C to stop)[/cyan]"
    )
    use_force = force
    try:
        while True:
            cmd = build_ssh_tunnel_command(
                colab_binary=colab_binary,
                session_name=session_name,
                local_port=local_port,
                remote_port=remote_port,
                force=use_force,
            )
            completed = subprocess.run(cmd, check=False)
            if not auto_reconnect:
                return completed.returncode
            if force_on_reconnect:
                use_force = True
            out.print(
                f"[yellow]SSH tunnel exited ({completed.returncode}); "
                f"reconnecting in {TUNNEL_RECONNECT_DELAY_SECONDS:.0f}s...[/yellow]"
            )
            sleep_fn(TUNNEL_RECONNECT_DELAY_SECONDS)
    except KeyboardInterrupt:
        out.print("\n[yellow]SSH tunnel stopped by user.[/yellow]")
        return 0
