"""Opt-in adaptive profile contracts. Depth units are signed parts per million."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .profiles import ProfileState, TransitProfile


class ProfileWindow(StrEnum):
    FIXED = "fixed"
    CADENCE = "cadence"
    COUNT = "sample_count"


class ProfileBaseline(StrEnum):
    CONSTANT = "constant"
    LINEAR = "linear"
    ROBUST = "robust"


class ExposureMode(StrEnum):
    CENTER = "center"
    OVERLAP = "overlap"


class EventWeighting(StrEnum):
    MEAN = "mean"
    MEDIAN = "median"
    HUBER = "huber"
    CAPPED = "capped_precision"


@dataclass(frozen=True, slots=True)
class AdaptiveProfileConfig:
    window: ProfileWindow = ProfileWindow.COUNT
    baseline: ProfileBaseline = ProfileBaseline.ROBUST
    exposure: ExposureMode = ExposureMode.OVERLAP
    aggregation: EventWeighting = EventWeighting.MEAN
    shoulder_target: int = 4
    max_half_window: float = 4.0
    gap_factor: float = 3.0
    draws: int = 256
    block_size: int = 5
    seed: int = 131
    # Closed BJD TDB intervals contaminated by other transits or artifacts.
    masks: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if not (
            isinstance(self.window, ProfileWindow)
            and isinstance(self.baseline, ProfileBaseline)
            and isinstance(self.exposure, ExposureMode)
            and isinstance(self.aggregation, EventWeighting)
            and all(
                type(n) is int
                for n in (self.draws, self.block_size, self.seed, self.shoulder_target)
            )
            and 2 <= self.shoulder_target <= 64
            and 1.5 <= self.max_half_window <= 10
            and 1 < self.gap_factor <= 10
            and 32 <= self.draws <= 4096
            and 1 <= self.block_size <= 128
            and self.seed >= 0
            and isinstance(self.masks, tuple)
            and all(
                isinstance(m, tuple)
                and len(m) == 2
                and isfinite(m[0])
                and isfinite(m[1])
                and m[0] <= m[1]
                for m in self.masks
            )
        ):
            raise InvalidInput("Invalid adaptive profile settings")


@dataclass(frozen=True, slots=True)
class AdaptiveEvent:
    cycle: int
    exclusion: str | None
    left: int = 0
    right: int = 0
    central: int = 0
    half_window_hours: float | None = None
    depth_ppm: float | None = None
    baseline_shift_ppm: float | None = None
    central_coverage: float | None = None
    weight: float | None = None
    omission_shift_ppm: float | None = None


@dataclass(frozen=True, slots=True)
class AdaptiveBin:
    left: float
    right: float
    exposures: int
    events: int
    effective_exposures: float
    deficit_ppm: float | None


@dataclass(frozen=True, slots=True)
class DepthInterval:
    method: str
    level: float
    low_ppm: float
    high_ppm: float


@dataclass(frozen=True, slots=True)
class AdaptiveProfile:
    reference: TransitProfile
    settings: AdaptiveProfileConfig
    estimators: tuple[str, ...]
    events: tuple[AdaptiveEvent, ...]
    bins: tuple[AdaptiveBin, ...]
    # Conditional on fitted baselines and aggregation weights. Unsupported rows are absent.
    measurement_covariance: tuple[tuple[float | None, ...], ...] | None
    depth_ppm: float | None
    sem_ppm: float | None
    intervals: tuple[DepthInterval, ...]
    effective_events: float
    refined_depth_ppm: float | None
    timing_shift_ppm: float | None
    state: ProfileState
    flags: tuple[str, ...]
