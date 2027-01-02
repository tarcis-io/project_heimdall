"""Trial ephemerides with independent recovery diagnostics in transit durations."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .detection import TransitCandidate
from .ephemeris import EventTiming, LinearEphemeris, TimingDiagnostics
from .exceptions import InvalidInput
from .review import ReviewedCandidate


class RecoveryState(StrEnum):
    CONVERGED = "converged_uncalibrated"
    UNSUPPORTED = "insufficient_events"
    UNSTABLE = "unstable"


@dataclass(frozen=True, slots=True)
class RecoveryConfig:
    minimum_snr: float = 4.0
    max_period_fraction: float = 0.01
    max_rms_durations: float = 0.3
    minimum_events: int = 4
    max_cycles: int = 500

    def __post_init__(self) -> None:
        if not (
            0 < self.minimum_snr < float("inf")
            and 0 < self.max_period_fraction <= 0.1
            and 0 < self.max_rms_durations < 1
            and type(self.max_cycles) is int
            and type(self.minimum_events) is int
            and 3 <= self.minimum_events <= self.max_cycles <= 10000
        ):
            raise InvalidInput("Invalid local timing limits")


@dataclass(frozen=True, slots=True)
class TimingReference:
    period_days: float
    epoch_bjd_tdb: float
    duration_hours: float

    def __post_init__(self) -> None:
        if not (
            isfinite(self.epoch_bjd_tdb)
            and isfinite(self.period_days)
            and 0 < self.duration_hours < 24 * self.period_days
        ):
            raise InvalidInput("Invalid timing reference")


@dataclass(frozen=True, slots=True)
class Alignment:
    period_error_seconds: float
    original_epoch: float
    midpoint: float
    drift: float
    rms: float
    maximum: float
    future: float
    harmonic: str | None
    events: int


@dataclass(frozen=True, slots=True)
class TimingAlternative:
    ratio: float
    state: RecoveryState
    events: tuple[EventTiming, ...]
    ephemeris: LinearEphemeris | None = None
    diagnostics: TimingDiagnostics | None = None
    candidate: TransitCandidate | None = None


@dataclass(frozen=True, slots=True)
class TimingRecovery:
    source: ReviewedCandidate
    settings: RecoveryConfig
    method: str
    primary: TimingAlternative
    harmonics: tuple[TimingAlternative, ...]
