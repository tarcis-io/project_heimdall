"""Immutable event timing and linear ephemeris evidence. Time scale is BJD TDB."""

from dataclasses import dataclass
from enum import StrEnum
from math import sqrt

from .characterization import TransitCharacterization
from .exceptions import InvalidInput


class EphemerisState(StrEnum):
    INSUFFICIENT = "insufficient_support"
    UNRESOLVED = "unresolved"
    AMBIGUOUS = "ambiguous"
    UNSTABLE = "unstable"
    UNCALIBRATED = "uncalibrated"
    CALIBRATED = "calibrated"


@dataclass(frozen=True, slots=True)
class TimingConfig:
    bootstrap_draws: int = 128
    block_size: int = 5
    seed: int = 121
    min_snr: float = 4.0

    def __post_init__(self) -> None:
        if not (
            all(
                type(n) is int
                for n in (self.bootstrap_draws, self.block_size, self.seed)
            )
            and 16 <= self.bootstrap_draws <= 4096
            and 1 <= self.block_size <= 128
            and self.seed >= 0
            and 0 < self.min_snr < float("inf")
        ):
            raise InvalidInput("Invalid timing settings")


@dataclass(frozen=True, slots=True)
class EventTiming:
    cycle: int
    predicted: float
    in_transit: int
    before: int
    after: int
    reason: str | None
    observed: float | None = None
    sigma_seconds: float | None = None
    bootstrap_seconds: float | None = None
    baseline_shift_seconds: float | None = None
    snr: float | None = None

    @property
    def oc_seconds(self) -> float | None:
        return (
            None if self.observed is None else (self.observed - self.predicted) * 86400
        )


@dataclass(frozen=True, slots=True)
class LinearEphemeris:
    reference_cycle: int
    epoch_bjd_tdb: float
    period_days: float
    # Epoch variance, epoch-period covariance, period variance (seconds squared).
    covariance: tuple[float, float, float]

    def predict(self, cycle: int) -> tuple[float, float]:
        n = cycle - self.reference_cycle
        v, c, w = self.covariance
        return self.epoch_bjd_tdb + n * self.period_days, sqrt(
            v + 2 * n * c + n * n * w
        )


@dataclass(frozen=True, slots=True)
class TimingResidual:
    cycle: int
    residual_seconds: float
    weight_fraction: float
    holdout_seconds: float | None
    holdout_z: float | None


@dataclass(frozen=True, slots=True)
class TimingDiagnostics:
    residuals: tuple[TimingResidual, ...]
    rms_seconds: float
    reduced_chi_square: float
    drift_seconds_per_cycle: float
    outliers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EphemerisAssessment:
    source: TransitCharacterization
    settings: TimingConfig
    events: tuple[EventTiming, ...]
    state: EphemerisState
    flags: tuple[str, ...]
    ephemeris: LinearEphemeris | None = None
    diagnostics: TimingDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class TimingCalibration:
    horizon: str
    development_ids: frozenset[str]
    scale: float
