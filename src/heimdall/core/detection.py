"""Immutable periodic search settings and diagnostics. Times are BJD TDB."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .provenance import AnalysisConfig, DataProvenance


@dataclass(frozen=True, slots=True)
class TransitCandidate:
    """A candidate with period in days and depth expressed as a fraction."""

    period_days: float
    epoch_bjd_tdb: float
    fractional_depth: float

    def __post_init__(self) -> None:
        if not isfinite(self.period_days) or self.period_days <= 0:
            raise InvalidInput("Period must be finite and positive")
        if not isfinite(self.epoch_bjd_tdb):
            raise InvalidInput("Epoch must be finite")
        if not 0 < self.fractional_depth <= 1:
            raise InvalidInput("Fractional depth must be in (0, 1]")


class GridSpacing(StrEnum):
    LOG_PERIOD = "log_period"
    PERIOD = "period"
    FREQUENCY = "frequency"


@dataclass(frozen=True, slots=True)
class BLSConfig:
    min_period_days: float = 0.7
    max_period_days: float = 15.0
    durations_hours: tuple[float, ...] = (
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0,
        8.0,
        10.0,
        12.0,
    )
    spacing: GridSpacing = GridSpacing.LOG_PERIOD
    grid_size: int | None = None
    frequency_oversample: int = 3
    phase_oversample: int = 10
    min_events: int = 2
    min_snr: float = 8.0
    max_peaks: int = 10
    harmonic_tolerance: float = 0.005
    max_duty_cycle: float = 0.2

    def __post_init__(self) -> None:
        if not 0 < self.min_period_days < self.max_period_days < float("inf"):
            raise InvalidInput("Invalid period range")
        durations = tuple(sorted(map(float, self.durations_hours)))
        if (
            not durations
            or durations[0] <= 0
            or not all(map(isfinite, durations))
            or len(set(durations)) != len(durations)
        ):
            raise InvalidInput("Expected distinct positive finite transit durations")
        if (
            not 0 < self.max_duty_cycle < 1
            or durations[0] >= 24 * self.max_period_days * self.max_duty_cycle
        ):
            raise InvalidInput("No allowed duration in the period range")
        if self.grid_size is not None and (
            type(self.grid_size) is not int or self.grid_size < 3
        ):
            raise InvalidInput("Expected at least three trial periods")
        if (
            any(
                type(n) is not int or n < 1
                for n in (
                    self.frequency_oversample,
                    self.phase_oversample,
                    self.min_events,
                    self.max_peaks,
                )
            )
            or self.min_events < 2
        ):
            raise InvalidInput("Invalid search counts or oversampling")
        if (
            not isfinite(self.min_snr)
            or self.min_snr <= 0
            or not 0 <= self.harmonic_tolerance < 0.1
        ):
            raise InvalidInput("Invalid peak thresholds")
        try:
            object.__setattr__(self, "spacing", GridSpacing(self.spacing))
        except ValueError as exc:
            raise InvalidInput("Unknown grid spacing") from exc
        object.__setattr__(self, "durations_hours", durations)


@dataclass(frozen=True, slots=True)
class Periodogram:
    periods_days: tuple[float, ...] = field(repr=False)
    power: tuple[float, ...] = field(repr=False)
    epochs_bjd: tuple[float, ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class DetectionPeak:
    index: int
    candidate: TransitCandidate
    duration_hours: float
    depth_error: float
    snr: float
    event_count: int
    in_transit_samples: int
    harmonic_of_primary: str | None


@dataclass(frozen=True, slots=True)
class DetectionResult:
    config: AnalysisConfig
    periodogram: Periodogram
    peaks: tuple[DetectionPeak, ...]
    candidates: tuple[TransitCandidate, ...]
    samples: int
    excluded_indices: tuple[int, ...] = field(repr=False)
    weighted: bool
    empirical_sigma: float | None
    reference_bjd: float
    baseline_days: float
    durations_hours: tuple[float, ...]
    duration_ranges: tuple[tuple[float, float], ...]
    normalization: AnalysisConfig | None
    detrending: tuple[AnalysisConfig, ...]
    noise: AnalysisConfig | None
    sources: tuple[DataProvenance, ...]
