"""Immutable diagnostics for relative-flux measurements."""

from dataclasses import dataclass, field

from .provenance import AnalysisConfig


@dataclass(frozen=True, slots=True)
class DurationNoise:
    """Scatter of non-overlapping bin means and the white-noise comparison."""

    hours: float
    bins: int
    samples: int
    precision_ppm: float | None
    white_ppm: float | None
    beta: float | None
    excess_ppm: float | None
    measurement_ppm: float | None = None
    robust_ppm: float | None = None


@dataclass(frozen=True, slots=True)
class SegmentNoise:
    """Half-open input row bounds. Unavailable estimates are None, never NaN."""

    start: int
    stop: int
    cadence_seconds: float | None
    samples: int
    pairs: int
    rms_ppm: float | None
    scatter_ppm: float | None
    robust_ppm: float | None
    difference_ppm: float | None
    lag_one: float | None
    measurement_ppm: float | None
    durations: tuple[DurationNoise, ...]


@dataclass(frozen=True, slots=True)
class NoiseReport:
    config: AnalysisConfig
    normalization: AnalysisConfig | None
    detrending: tuple[AnalysisConfig, ...]
    segments: tuple[SegmentNoise, ...]
    durations: tuple[DurationNoise, ...]
    excluded_indices: tuple[int, ...] = field(repr=False)

    @property
    def samples(self) -> int:
        return sum(s.samples for s in self.segments)
