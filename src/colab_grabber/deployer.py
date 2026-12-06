"""Qwen4 vLLM deployment script generator and SSH tunnel helpers."""

import secrets
import shlex
import subprocess
import time
from collections.abc import Callable
from typing import Protocol

from rich.console import Console

from colab_grabber.config import DeployConfig
from colab_grabber.constants import TUNNEL_RECONNECT_DELAY_SECONDS
from colab_grabber.runner import CommandResult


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
    vllm_flags.extend(
        [
            "  --enable-auto-tool-choice \\",
            "  --tool-call-parser qwen4 \\",
            "  --reasoning-parser qwen4 \\",
            '  --speculative-config \'{"method":"mtp","num_speculative_tokens":3,'
            '"index_share_for_mtp_iteration":true}\' \\',
        ]
    )

    flags_block = "\n".join(vllm_flags)
    return f"""set -euo pipefail

pip install -q uv
if [ ! -d /content/qwen4-env ]; then
  uv venv /content/qwen4-env --python 3.12
fi
uv pip install --python /content/qwen4-env/bin/python \\
  vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
uv pip install --python /content/qwen4-env/bin/python \\
  -U transformers accelerate hf_transfer

export VLLM_USE_RUST_FRONTEND=1
export HF_HUB_ENABLE_HF_TRANSFER=1

pkill -f "vllm serve" >/dev/null 2>&1 || true
rm -f /tmp/vllm.log

nohup /content/qwen4-env/bin/vllm serve {model_q} \\
{flags_block}
  > /tmp/vllm.log 2>&1 &

echo "STARTED_VLLM pid=$!"
for i in $(seq 1 {wait_iters}); do
  if grep -q "Application startup complete" /tmp/vllm.log 2>/dev/null; then
    echo "VLLM_READY"
    tail -n 20 /tmp/vllm.log
    exit 0
  fi
  if ! pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "VLLM_EXITED_EARLY"
    tail -n 60 /tmp/vllm.log || true
    exit 1
  fi
  sleep 5
done

echo "VLLM_TIMEOUT"
tail -n 40 /tmp/vllm.log || true
exit 1
"""


def build_ssh_tunnel_command(
    colab_binary: str,
    session_name: str,
    local_port: int,
    remote_port: int,
) -> list[str]:
    """Construct the OpenSSH port-forwarding command via `colab ssh --proxy-mode`."""
    proxy_cmd = (
        f"{shlex.quote(colab_binary)} ssh --proxy-mode "
        f"-s {shlex.quote(session_name)}"
    )
    return [
        "ssh",
        "-N",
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
        timeout=float(config.wait_ready_seconds + 240),
    )


def run_ssh_tunnel(
    colab_binary: str,
    session_name: str,
    local_port: int,
    remote_port: int,
    *,
    auto_reconnect: bool = True,
    console: Console | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Run and optionally keep-alive an SSH port forward until Ctrl+C."""
    out = console or Console()
    cmd = build_ssh_tunnel_command(
        colab_binary=colab_binary,
        session_name=session_name,
        local_port=local_port,
        remote_port=remote_port,
    )
    out.print(
        f"[cyan]Starting SSH tunnel: http://127.0.0.1:{local_port} "
        f"-> {session_name}:127.0.0.1:{remote_port} (Ctrl+C to stop)[/cyan]"
    )
    try:
        while True:
            completed = subprocess.run(cmd, check=False)
            if not auto_reconnect:
                return completed.returncode
            out.print(
                f"[yellow]SSH tunnel exited ({completed.returncode}); "
                f"reconnecting in {TUNNEL_RECONNECT_DELAY_SECONDS:.0f}s...[/yellow]"
            )
            sleep_fn(TUNNEL_RECONNECT_DELAY_SECONDS)
    except KeyboardInterrupt:
        out.print("\n[yellow]SSH tunnel stopped by user.[/yellow]")
        return 0
