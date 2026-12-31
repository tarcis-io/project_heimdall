"""Immutable diagnostics for relative-flux measurements."""

from dataclasses import dataclass, field
from enum import StrEnum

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


class NoiseReliability(StrEnum):
    INSUFFICIENT = "insufficient"
    VERY_LOW = "very_low"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


@dataclass(frozen=True, slots=True)
class AlignmentDiagnostics:
    """Offsets share observations. Never sum their bin counts."""

    fractions: tuple[float, ...]
    estimates: tuple[DurationNoise, ...]
    precision_ppm: float | None
    robust_ppm: float | None
    minimum_ppm: float | None
    maximum_ppm: float | None
    dispersion_ppm: float | None
    support_bins: int
    reliability: NoiseReliability
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LagCorrelation:
    hours: float
    pairs: int
    coefficient: float | None


@dataclass(frozen=True, slots=True)
class LocalNoiseEstimate:
    start: int
    stop: int
    first_bjd: float
    last_bjd: float
    samples: int
    robust_ppm: float | None
    alignment: AlignmentDiagnostics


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
    alignments: tuple[AlignmentDiagnostics, ...] = ()
    correlations: tuple[LagCorrelation, ...] = ()
    local: tuple[LocalNoiseEstimate, ...] = ()
    coverage: float = 0.0


@dataclass(frozen=True, slots=True)
class NoiseReport:
    config: AnalysisConfig
    normalization: AnalysisConfig | None
    detrending: tuple[AnalysisConfig, ...]
    segments: tuple[SegmentNoise, ...]
    durations: tuple[DurationNoise, ...]
    excluded_indices: tuple[int, ...] = field(repr=False)

    alignments: tuple[AlignmentDiagnostics, ...] = ()

    @property
    def samples(self) -> int:
        return sum(s.samples for s in self.segments)
