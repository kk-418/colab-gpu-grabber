"""Domain enumerations for colab-gpu-grabber."""

from colab_grabber.enums.accelerator import (
    HIGH_MEM_SUPPORTED_ACCELERATORS,
    NVFP4_CAPABLE_ACCELERATORS,
    AcceleratorEnum,
)
from colab_grabber.enums.monitor import MonitorSampleStatusEnum, ProbeTransportEnum
from colab_grabber.enums.outcome import AttemptOutcomeEnum

__all__ = [
    "AcceleratorEnum",
    "AttemptOutcomeEnum",
    "HIGH_MEM_SUPPORTED_ACCELERATORS",
    "MonitorSampleStatusEnum",
    "NVFP4_CAPABLE_ACCELERATORS",
    "ProbeTransportEnum",
]
