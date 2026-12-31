"""Diagnostic evidence only. Periods are days, widths hours and flux contrasts ppm."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .provenance import AnalysisConfig
from .refinement import CandidateRefinement, RefinementResult
from .vetting_calibration import PhaseSignal, SecondaryAssessment, VettingConfig


class CalibrationState(StrEnum):
    EXPERIMENTAL = "experimental"
    INSUFFICIENT = "insufficient_data"
    OUTSIDE = "out_of_domain"


@dataclass(frozen=True, slots=True)
class DepthCalibration:
    domain: str
    samples: int
    state: CalibrationState
    # Absolute standardized residual quantiles at 68%, 90% and 95%.
    factors: tuple[float, ...]

    def widths(
        self, domain: str, error_ppm: float
    ) -> tuple[CalibrationState, tuple[float, ...]]:
        if not isfinite(error_ppm) or error_ppm <= 0:
            raise InvalidInput("Expected a positive finite depth error")
        if domain != self.domain:
            return CalibrationState.OUTSIDE, ()
        return self.state, tuple(x * error_ppm for x in self.factors)


class Finding(StrEnum):
    MEASURED = "measured"
    REVIEW = "review"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class EclipseEvent:
    cycle: int
    depth_ppm: float
    error_ppm: float
    duration_hours: float
    offset_hours: float
    quality_flags: int
    largest_share: float
    baseline_step_ppm: float


@dataclass(frozen=True, slots=True)
class Comparison:
    first_count: int
    second_count: int
    first_depth_ppm: float
    second_depth_ppm: float
    difference_error_ppm: float
    first_duration_hours: float
    second_duration_hours: float
    timing_shift_hours: float


@dataclass(frozen=True, slots=True)
class PeriodTest:
    ratio: float
    predicted: int
    observed: int
    missing: int
    depth_ppm: float
    scatter_ppm: float
    duration_hours: float


@dataclass(frozen=True, slots=True)
class Morphology:
    ingress_hours: float
    egress_hours: float
    flat_fraction: float
    asymmetry: float
    duty_cycle: float


@dataclass(frozen=True, slots=True)
class VettingEvidence:
    name: str
    state: Finding
    detail: str


@dataclass(frozen=True, slots=True)
class Diagnostics:
    events: tuple[EclipseEvent, ...]
    odd_even: Comparison | None
    early_late: Comparison | None
    secondary: PhaseSignal | None
    inverted: PhaseSignal | None
    periods: tuple[PeriodTest, ...]
    shape: Morphology | None
    evidence: tuple[VettingEvidence, ...]
    excluded: tuple[tuple[int, str], ...]
    scan: SecondaryAssessment


@dataclass(frozen=True, slots=True)
class VettedCandidate:
    source: CandidateRefinement
    diagnostics: Diagnostics


@dataclass(frozen=True, slots=True)
class VettingResult:
    refinement: RefinementResult
    settings: VettingConfig
    algorithm: AnalysisConfig
    candidates: tuple[VettedCandidate, ...]
