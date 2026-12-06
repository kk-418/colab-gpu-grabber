"""Unit tests for GPU target parsing and configuration validation."""

import pytest

from colab_grabber.config import (
    DeployConfig,
    GpuTarget,
    GrabConfig,
    candidate_session_name,
    parse_gpu_targets,
)
from colab_grabber.enums import AcceleratorEnum


def test_parse_gpu_targets_preserves_order_and_deduplicates() -> None:
    targets = parse_gpu_targets("g4, H100, a100:hm, G4, l4")
    assert targets == [
        GpuTarget(AcceleratorEnum.G4, high_mem=False),
        GpuTarget(AcceleratorEnum.H100, high_mem=False),
        GpuTarget(AcceleratorEnum.A100, high_mem=True),
        GpuTarget(AcceleratorEnum.L4, high_mem=False),
    ]
    assert targets[0].label == "G4"
    assert targets[2].label == "A100:hm"


def test_parse_gpu_targets_rejects_high_mem_on_g4_or_h100() -> None:
    with pytest.raises(ValueError, match="A100"):
        parse_gpu_targets("G4:hm")
    with pytest.raises(ValueError, match="A100"):
        parse_gpu_targets("H100:hm")


def test_parse_gpu_targets_rejects_empty_and_unknown() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_gpu_targets(" , ")
    with pytest.raises(ValueError, match="Unsupported accelerator"):
        parse_gpu_targets("B200")


def test_grab_config_validates_minimum_interval() -> None:
    targets = (GpuTarget(AcceleratorEnum.G4),)
    cfg = GrabConfig(targets=targets, interval_seconds=5.0)
    assert cfg.interval_seconds == 5.0
    with pytest.raises(ValueError, match="interval_seconds"):
        GrabConfig(targets=targets, interval_seconds=3.0)


def test_deploy_config_validates_port_range() -> None:
    with pytest.raises(ValueError, match="port"):
        DeployConfig(port=70000)


def test_candidate_session_name_serial_and_concurrent() -> None:
    g4 = GpuTarget(AcceleratorEnum.G4)
    a100_hm = GpuTarget(AcceleratorEnum.A100, high_mem=True)

    assert candidate_session_name("qwen4", g4, concurrent=False) == "qwen4"
    assert candidate_session_name("qwen4", a100_hm, concurrent=False) == "qwen4"
    assert candidate_session_name("qwen4", g4, concurrent=True) == "qwen4-g4"
    assert candidate_session_name("qwen4", a100_hm, concurrent=True) == "qwen4-a100-hm"


def test_grab_config_validates_max_concurrency() -> None:
    targets = (GpuTarget(AcceleratorEnum.G4),)
    with pytest.raises(ValueError, match="max_concurrency"):
        GrabConfig(targets=targets, max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency"):
        GrabConfig(targets=targets, max_concurrency=5)
