"""Accelerator enum and capability sets."""

from enum import StrEnum


class AcceleratorEnum(StrEnum):
    """Supported Google Colab compute accelerators."""

    G4 = "G4"
    H100 = "H100"
    A100 = "A100"
    L4 = "L4"
    T4 = "T4"
    CPU = "CPU"


# `google-colab-cli` rejects or triggers HTTP 400 when `--high-mem` is passed
# for accelerators that only offer a single machine shape (e.g. G4, H100, L4).
HIGH_MEM_SUPPORTED_ACCELERATORS: frozenset[AcceleratorEnum] = frozenset(
    {
        AcceleratorEnum.A100,
        AcceleratorEnum.T4,
        AcceleratorEnum.CPU,
    }
)

NVFP4_CAPABLE_ACCELERATORS: frozenset[AcceleratorEnum] = frozenset(
    {
        AcceleratorEnum.G4,
        AcceleratorEnum.H100,
    }
)
