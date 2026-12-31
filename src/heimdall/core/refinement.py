"""Immutable candidate reconstruction records. Times in BJD TDB, flux near unity."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

from .detection import DetectionPeak, TransitCandidate
from .exceptions import InvalidInput
from .provenance import AnalysisConfig
from .refinement_quality import RefinementQuality, Reliability
from .significance import Association, CandidateHandoff


class Baseline(StrEnum):
    LINEAR = "linear"
    CONSTANT = "constant"


class FitStatus(StrEnum):
    CONVERGED = "converged"
    LIMIT = "iteration_limit"
    SUPPORT = "insufficient_support"
    NO_DIP = "no_supported_dip"
    INVALID = "invalid_baseline"
    NUMERICAL = "numerical_failure"
    TOO_MANY = "window_limit"


@dataclass(frozen=True, slots=True)
class RefinementConfig:
    """The first mask and baseline define the primary path before examining flux."""

    masks: tuple[float, ...] = (1.5, 1.0, 2.0)
    baselines: tuple[Baseline, ...] = (Baseline.LINEAR, Baseline.CONSTANT)
    radius_durations: float = 2.5
    min_side: int = 3
    min_events: int = 2
    min_coverage: float = 0.5
    max_gap_days: float | None = None
    iterations: int = 3
    tolerance: float = 0.03
    max_candidates: int = 5
    max_windows: int = 2048
    validation_limit: int = 32

    def __post_init__(self) -> None:
        masks = tuple(map(float, self.masks))
        models = tuple(Baseline(b) for b in self.baselines)
        if (
            not 1 <= len(masks) <= 10
            or len(set(masks)) != len(masks)
            or not all(1 <= m < 2 * self.radius_durations for m in masks)
            or not isfinite(self.radius_durations)
            or not models
            or len(set(models)) != len(models)
        ):
            raise InvalidInput("Choose distinct masks with room for local baselines")
        if (
            any(
                type(v) is not int or v < 1
                for v in (
                    self.min_side,
                    self.min_events,
                    self.iterations,
                    self.max_candidates,
                    self.max_windows,
                )
            )
            or type(self.validation_limit) is not int
            or not 0 <= self.validation_limit <= 64
            or self.min_events < 2
            or self.iterations > 10
            or self.max_candidates > 10
            or self.min_side < 2
            or not 0 < self.min_coverage <= 1
            or not 0 <= self.tolerance < 1
            or self.max_gap_days is not None
            and not 0 < self.max_gap_days < float("inf")
        ):
            raise InvalidInput("Invalid refinement limits or coverage")
        object.__setattr__(self, "masks", masks)
        object.__setattr__(self, "baselines", models)


@dataclass(frozen=True, slots=True)
class TransitWindow:
    """Half-open local and mask row ranges. Excluded windows have a reason."""

    cycle: int
    center_bjd: float
    start: int
    stop: int
    mask_start: int
    mask_stop: int
    coverage: float
    reason: str | None = None
    intercept: float | None = None
    slope_per_day: float | None = None


@dataclass(frozen=True, slots=True)
class LocalNoise:
    inside: int
    outside: int
    inside_ppm: float
    outside_ppm: float
    event_depths: tuple[float, ...]
    event_scatter_ppm: float
    sideband_bins: int
    duration_precision_ppm: float | None


@dataclass(frozen=True, slots=True)
class RefinedBox:
    candidate: TransitCandidate
    duration_hours: float
    depth_error: float
    snr: float
    noise: LocalNoise


@dataclass(frozen=True, slots=True)
class FitStep:
    prediction: TransitCandidate
    duration_hours: float
    windows: tuple[TransitWindow, ...] = field(repr=False)
    fit: RefinedBox | None
    relative_change: float | None


@dataclass(frozen=True, slots=True)
class RefinementPath:
    mask: float
    baseline: Baseline
    status: FitStatus
    steps: tuple[FitStep, ...]

    @property
    def final(self) -> RefinedBox | None:
        return self.steps[-1].fit


@dataclass(frozen=True, slots=True)
class FitChanges:
    """Signed differences against the input peak at the same cycle."""

    period_seconds: float
    epoch_minutes: float
    duration_minutes: float
    depth_ppm: float
    snr: float


@dataclass(frozen=True, slots=True)
class CandidateRefinement:
    group: Association
    paths: tuple[RefinementPath, ...]
    mask_depth_span_ppm: float | None
    baseline_depth_span_ppm: float | None
    quality: RefinementQuality

    @property
    def preferred(self) -> DetectionPeak | RefinedBox:
        """Parameter source only. Never change the detection score or decision."""
        if self.quality.reliability == Reliability.RELIABLE and self.primary.final:
            return self.primary.final
        return self.initial

    @property
    def initial(self) -> DetectionPeak:
        return self.group.members[0].peak

    @property
    def primary(self) -> RefinementPath:
        return self.paths[0]

    @property
    def changes(self) -> FitChanges | None:
        result = self.primary.final
        if not result:
            return None
        before, after = self.initial.candidate, result.candidate
        return FitChanges(
            (after.period_days - before.period_days) * 86400,
            (after.epoch_bjd_tdb - before.epoch_bjd_tdb) * 1440,
            (result.duration_hours - self.initial.duration_hours) * 60,
            (after.fractional_depth - before.fractional_depth) * 1e6,
            result.snr - self.initial.snr,
        )

    @property
    def depth_change_ppm(self) -> float | None:
        box = self.primary.final
        return (
            None
            if box is None
            else 1e6
            * (box.candidate.fractional_depth - self.initial.candidate.fractional_depth)
        )


@dataclass(frozen=True, slots=True)
class RefinementResult:
    handoff: CandidateHandoff
    algorithm: AnalysisConfig
    settings: RefinementConfig
    candidates: tuple[CandidateRefinement, ...]
