"""Unit tests for Qwen4 deployment script and SSH tunnel command builder."""

from colab_grabber.config import DeployConfig
from colab_grabber.deployer import (
    build_ssh_tunnel_command,
    build_vllm_deploy_script,
    generate_api_key,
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
    assert "--kv-cache-dtype nvfp4" in script
    assert "--attention-config.indexer_kv_dtype fp8" in script
    assert "--api-key sk-qwen4-test123" in script
    assert "--enable-auto-tool-choice" in script
    assert "--tool-call-parser qwen4" in script
    assert "--reasoning-parser qwen4" in script
    assert "Application startup complete" in script


def test_build_vllm_deploy_script_without_nvfp4_for_a100() -> None:
    cfg = DeployConfig(
        session_name="qwen4",
        enable_nvfp4=False,
    )
    script = build_vllm_deploy_script(cfg)
    assert "--kv-cache-dtype nvfp4" not in script
    assert "--attention-config.indexer_kv_dtype fp8" not in script
    assert "--api-key" not in script


def test_build_ssh_tunnel_command() -> None:
    cmd = build_ssh_tunnel_command(
        colab_binary="/home/user/.local/bin/colab",
        session_name="qwen4",
        local_port=8000,
        remote_port=8000,
    )
    assert cmd[0] == "ssh"
    assert "8000:127.0.0.1:8000" in cmd
    assert (
        "ProxyCommand=/home/user/.local/bin/colab ssh --proxy-mode -s qwen4"
        in cmd
    )
    assert cmd[-1] == "root@colab-qwen4"
