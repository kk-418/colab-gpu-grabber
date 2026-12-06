"""Enumerations for GPU load monitoring and probe transport."""

from enum import StrEnum


class ProbeTransportEnum(StrEnum):
    """Transport channel used to query GPU metrics on a Colab runtime."""

    SSH = "ssh"
    EXEC = "exec"


class MonitorSampleStatusEnum(StrEnum):
    """Outcome status persisted for each GPU monitoring sample."""

    OK = "OK"
    ERROR = "ERROR"
