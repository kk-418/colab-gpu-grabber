"""Unit tests for Qwen4 deployment script and SSH tunnel command builder."""

import subprocess
from pathlib import Path
from unittest.mock import patch

from colab_grabber.config import DeployConfig
from colab_grabber.deployer import (
    build_ssh_tunnel_command,
    build_vllm_deploy_script,
    generate_api_key,
    run_ssh_tunnel,
)


def test_generate_api_key_format() -> None:
    key = generate_api_key()
    assert key.startswith("sk-qwen4-")
    assert len(key) == len("sk-qwen4-") + 24


def test_build_vllm_deploy_script_with_nvfp4_and_api_key() -> None:
    cfg = DeployConfig(
        session_name="qwen4",
        port=8000,
        api_key="sk-qwen4-test123",
        enable_nvfp4=True,
    )
    script = build_vllm_deploy_script(cfg)
    assert "--prerelease=allow" in script
    assert "transformers>=5.26.0" in script
    assert "--kv-cache-dtype nvfp4" in script
    assert "--attention-config.indexer_kv_dtype fp8" in script
    assert "--api-key sk-qwen4-test123" in script
    assert "--enable-auto-tool-choice" in script
    assert "--tool-call-parser qwen4" in script
    assert "--reasoning-parser qwen4" in script
    assert "http://127.0.0.1:8000/health" in script
    assert "Application startup complete" in script
    assert "VLLM_USE_RUST_FRONTEND" not in script


def test_build_vllm_deploy_script_without_nvfp4_for_a100() -> None:
    cfg = DeployConfig(
        session_name="qwen4-a100-hm",
        enable_nvfp4=False,
        use_rust_frontend=True,
    )
    script = build_vllm_deploy_script(cfg)
    assert "--kv-cache-dtype nvfp4" not in script
    assert "--kv-cache-dtype auto" in script
    assert "--attention-config.indexer_kv_dtype bf16" in script
    assert "--api-key" not in script
    assert "export VLLM_USE_RUST_FRONTEND=1" in script


def test_build_ssh_tunnel_command() -> None:
    cmd = build_ssh_tunnel_command(
        colab_binary="/home/user/.local/bin/colab",
        session_name="qwen4",
        local_port=8000,
        remote_port=8000,
    )
    assert cmd[0] == "ssh"
    assert "BatchMode=yes" in cmd
    assert "StrictHostKeyChecking=no" in cmd
    assert "UserKnownHostsFile=/dev/null" in cmd
    assert "8000:127.0.0.1:8000" in cmd
    assert (
        "ProxyCommand=/home/user/.local/bin/colab ssh --proxy-mode -s qwen4" in cmd
    )
    assert cmd[-1] == "root@colab-qwen4"

    forced_cmd = build_ssh_tunnel_command(
        colab_binary="/home/user/.local/bin/colab",
        session_name="qwen4",
        local_port=8000,
        remote_port=8000,
        force=True,
    )
    assert (
        "ProxyCommand=/home/user/.local/bin/colab "
        "ssh --proxy-mode --force -s qwen4" in forced_cmd
    )


def test_run_ssh_tunnel_reconnects_with_force(tmp_path: Path) -> None:
    seen_cmds: list[list[str]] = []
    key_calls: list[Path] = []
    sleeps: list[float] = []

    def fake_ensure_key() -> Path:
        p = tmp_path / "id_ed25519.pub"
        key_calls.append(p)
        return p

    def fake_run(
        cmd: list[str], check: bool = False
    ) -> subprocess.CompletedProcess[str]:
        del check
        seen_cmds.append(cmd)
        if len(seen_cmds) >= 2:
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(args=cmd, returncode=255)

    with patch("colab_grabber.deployer.subprocess.run", side_effect=fake_run):
        rc = run_ssh_tunnel(
            colab_binary="/usr/local/bin/colab",
            session_name="qwen4-a100-hm",
            local_port=8000,
            remote_port=8000,
            auto_reconnect=True,
            force=False,
            sleep_fn=sleeps.append,
            ensure_key_fn=fake_ensure_key,
        )

    assert rc == 0
    assert len(key_calls) == 1
    assert len(sleeps) == 1
    assert "--force" not in " ".join(seen_cmds[0])
    assert "--force" in " ".join(seen_cmds[1])
