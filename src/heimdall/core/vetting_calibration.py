"""Immutable Phase 9.1 evidence. The calibration unit is one searched light curve."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .significance import EmpiricalNull


@dataclass(frozen=True, slots=True)
class PhaseSignal:
    phase: float
    duration_hours: float
    depth_ppm: float
    error_ppm: float
    events: int
    depth_ratio: float


@dataclass(frozen=True, slots=True)
class VettingConfig:
    contrast_limit: float = 3.0
    phase_bins: int = 40
    min_per_group: int = 2
    max_windows: int = 2048

    def __post_init__(self) -> None:
        if not (
            0 < self.contrast_limit < float("inf")
            and type(self.phase_bins) is int
            and 8 <= self.phase_bins <= 200
            and self.phase_bins % 2 == 0
            and type(self.min_per_group) is int
            and self.min_per_group >= 2
            and type(self.max_windows) is int
            and 1 <= self.max_windows <= 4096
        ):
            raise InvalidInput("Invalid diagnostic thresholds or budgets")


class ErrorModel(StrEnum):
    EVENT = "event"
    DURATION = "duration"
    REGULARIZED = "regularized"


class ScanKind(StrEnum):
    TARGETED = "targeted"
    FREE = "unrestricted"
    INVERTED = "inverted"
    WIDE = "wide_primary"
    EXCLUDED = "secondary_excluded"
    MATCHED = "quadrature"
    JOINT = "joint"


class SecondarySupport(StrEnum):
    INSUFFICIENT = "insufficient"
    VERY_LIMITED = "very_limited"
    LIMITED = "limited"
    MODERATE = "moderate"
    EXTENDED = "extended"


@dataclass(frozen=True, slots=True)
class SecondaryEvent:
    cycle: int
    depth_ppm: float
    measurement_ppm: float
    band_error_ppm: float
    samples: int
    contribution: float
    omitted_depth_ppm: float


@dataclass(frozen=True, slots=True)
class SecondaryHypothesis:
    signal: PhaseSignal
    events: tuple[SecondaryEvent, ...]
    support: SecondarySupport
    duration_floor_ppm: float | None
    regularized_ppm: float
    effective_events: float
    dominance: float
    max_omission_change_ppm: float
    split_depths_ppm: tuple[float, float] | None

    def statistic(self, model: ErrorModel) -> float:
        error = self.signal.error_ppm
        if model == ErrorModel.DURATION:
            error = max(error, self.duration_floor_ppm or 0.0)
        elif model == ErrorModel.REGULARIZED:
            error = self.regularized_ppm
        return abs(self.signal.depth_ppm) / error


@dataclass(frozen=True, slots=True)
class SecondaryScanResult:
    kind: ScanKind
    attempted: int
    eligible: int
    hypotheses: tuple[SecondaryHypothesis, ...]

    def best(self, model: ErrorModel) -> SecondaryHypothesis | None:
        return max(self.hypotheses, key=lambda h: h.statistic(model), default=None)


@dataclass(frozen=True, slots=True)
class SecondaryAssessment:
    primary_events: int
    minimum: int
    scans: tuple[SecondaryScanResult, ...]
    settings: VettingConfig

    observations: tuple[tuple[str, float, str, int], ...] = ()

    def scan(self, kind: ScanKind) -> SecondaryScanResult:
        return next(s for s in self.scans if s.kind == kind)


@dataclass(frozen=True, slots=True)
class CalibrationDomain:
    mission: str
    cadence_seconds: float
    procedure: str
    settings: VettingConfig
    kind: ScanKind
    estimator: ErrorModel
    template: tuple[str, int] | None = None
    selection: str = "first-ranked-preferred"
    version: str = "9.1.0"

    def __post_init__(self) -> None:
        if not all(
            (self.mission, self.procedure, self.selection, self.version)
        ) or not 0 < self.cadence_seconds < float("inf"):
            raise InvalidInput("Expected a complete calibration domain")


class AssessmentState(StrEnum):
    EXPERIMENTAL = "experimental"
    OUTSIDE = "out_of_domain"
    INSUFFICIENT = "insufficient_controls"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class VettingSignificance:
    state: AssessmentState
    maximum: float
    probability: float | None


@dataclass(frozen=True, slots=True)
class VettingCalibrationProfile:
    domain: CalibrationDomain
    null: EmpiricalNull

    def __post_init__(self) -> None:
        if min(self.null.maxima) < 0:
            raise InvalidInput("Expected nonnegative maxima")

    def evaluate(
        self, domain: CalibrationDomain, maximum: float, compatible: bool
    ) -> VettingSignificance:
        if not isfinite(maximum) or maximum < 0:
            raise InvalidInput("Invalid maximum statistic")
        if domain != self.domain:
            state = AssessmentState.OUTSIDE
        elif not compatible or maximum == 0:
            state = AssessmentState.INCONCLUSIVE
        elif len(self.null.maxima) < 99:
            state = AssessmentState.INSUFFICIENT
        else:
            return VettingSignificance(
                AssessmentState.EXPERIMENTAL, maximum, self.null.probability(maximum)
            )
        return VettingSignificance(state, maximum, None)


@dataclass(frozen=True, slots=True)
class IntervalCoverage:
    hits: int
    total: int
    lower: float
    upper: float
