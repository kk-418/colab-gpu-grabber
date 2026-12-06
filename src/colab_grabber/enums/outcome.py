"""Outcome classifications for GPU assignment attempts."""

from enum import StrEnum


class AttemptOutcomeEnum(StrEnum):
    """Classified result of a single runtime assignment attempt."""

    SUCCESS = "SUCCESS"
    UNAVAILABLE = "UNAVAILABLE"
    RATE_LIMITED = "RATE_LIMITED"
    REJECTED = "REJECTED"
    TOO_MANY_SESSIONS = "TOO_MANY_SESSIONS"
    AUTH_ERROR = "AUTH_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"
