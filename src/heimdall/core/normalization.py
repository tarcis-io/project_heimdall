"""Relative flux and its mapping back to the original archive rows."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .observations import ObservationSegment, QualityReport
from .provenance import AnalysisConfig, DataProvenance


class SegmentWarning(StrEnum):
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    INSUFFICIENT_DURATION = "insufficient_duration"


@dataclass(frozen=True, slots=True)
class SegmentPolicy:
    """Advisory thresholds only. Three samples allow a median to resist one outlier."""

    min_samples: int = 3
    min_duration_seconds: float = 0.0

    def __post_init__(self) -> None:
        if type(self.min_samples) is not int or self.min_samples < 1:
            raise InvalidInput("Expected a positive minimum sample count")
        if not isfinite(self.min_duration_seconds) or self.min_duration_seconds < 0:
            raise InvalidInput("Expected a finite nonnegative minimum duration")


@dataclass(frozen=True, slots=True)
class NormalizedSegment:
    """A contiguous output interval with its native flux scale and input rows."""

    start: int
    median_flux: float
    source: ObservationSegment
    report: QualityReport = field(repr=False)
    policy: SegmentPolicy = SegmentPolicy()

    applied_scale: float | None = None

    @property
    def normalization_scale(self) -> float:
        """Older segment records always used the native median."""
        return self.median_flux if self.applied_scale is None else self.applied_scale

    @property
    def sample_count(self) -> int:
        return len(self.source.indices)

    @property
    def stop(self) -> int:
        """Exclusive end in the combined light curve."""
        return self.start + self.sample_count

    @property
    def duration_seconds(self) -> float:
        """Elapsed time between first and last cadence centers."""
        rows = self.report.observation.rows
        indices = self.source.indices
        return (rows[indices[-1]].time_bjd_tdb - rows[indices[0]].time_bjd_tdb) * 86400

    @property
    def warnings(self) -> tuple[SegmentWarning, ...]:
        issues = []
        if self.sample_count < self.policy.min_samples:
            issues.append(SegmentWarning.INSUFFICIENT_SAMPLES)
        if self.duration_seconds < self.policy.min_duration_seconds:
            issues.append(SegmentWarning.INSUFFICIENT_DURATION)
        return tuple(issues)


@dataclass(frozen=True, slots=True)
class NormalizationMetadata:
    config: AnalysisConfig
    segments: tuple[NormalizedSegment, ...]

    @property
    def sources(self) -> tuple[DataProvenance, ...]:
        return tuple(
            dict.fromkeys(s.report.observation.provenance for s in self.segments)
        )

    def validate_alignment(
        self, times: tuple[float, ...], quality: tuple[int, ...] | None
    ) -> None:
        """Reject stale row mappings before a curve enters the pipeline."""
        offset = 0
        for segment in self.segments:
            if (
                segment.start != offset
                or segment.stop > len(times)
                or not segment.sample_count
            ):
                raise InvalidInput("Invalid normalization segment bounds")
            for i, row in enumerate(segment.report.rows(segment.source), offset):
                if (
                    times[i] != row.time_bjd_tdb
                    or quality is None
                    or quality[i] != row.quality
                ):
                    raise InvalidInput(
                        "Normalization metadata does not match curve rows"
                    )
            offset = segment.stop
        if offset != len(times):
            raise InvalidInput("Incomplete normalization segment coverage")
