"""Immutable scientific review records. Scores are internal ordering keys."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .profile_quality import AdaptiveProfile
from .profiles import CandidateProfiles, TransitProfile
from .refinement import CandidateRefinement, RefinementResult
from .significance import Association, CandidateHandoff
from .vetting import VettedCandidate, VettingResult

type PrioritySource = (
    CandidateHandoff | RefinementResult | VettingResult | CandidateProfiles
)


class ReviewQueue(StrEnum):
    FOLLOW_UP = "follow_up"
    REVIEW = "review"
    ABSTAIN = "abstain"


class EvidenceState(StrEnum):
    AVAILABLE = "available"
    MISSING = "missing"
    UNCERTAIN = "uncertain"
    CONCERN = "concern"
    CONFLICT = "conflict"
    INCOMPARABLE = "incomparable"


@dataclass(frozen=True, slots=True)
class PriorityPolicy:
    minimum_events: int = 3
    minimum_score: float = 8.0
    signal_cap: float = 20.0
    concern_penalty: float = 3.0
    period_fraction: float = 0.01
    center_durations: float = 0.5
    duration_fraction: float = 0.5
    depth_fraction: float = 0.3
    depth_floor_ppm: float = 100.0
    error_multiple: float = 3.0

    def __post_init__(self) -> None:
        values = (
            self.minimum_score,
            self.signal_cap,
            self.concern_penalty,
            self.period_fraction,
            self.center_durations,
            self.duration_fraction,
            self.depth_fraction,
            self.depth_floor_ppm,
            self.error_multiple,
        )
        if (
            type(self.minimum_events) is not int
            or self.minimum_events < 2
            or not all(
                type(v) in (int, float) and isfinite(v) and v > 0 for v in values
            )
            or self.minimum_score > self.signal_cap
            or self.period_fraction >= 0.25
        ):
            raise InvalidInput("Invalid review thresholds")


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    """Rank is one-based within the original search, including unscored groups."""

    rank: int
    group: Association
    refinement: CandidateRefinement | None
    vetted: VettedCandidate | None
    profile: TransitProfile | None
    adaptive: AdaptiveProfile | None


@dataclass(frozen=True, slots=True)
class ScientificMeasurement:
    stage: str
    definition: str
    value: float
    unit: str
    uncertainty_method: str
    calibration: str
    error: float | None = None


@dataclass(frozen=True, slots=True)
class EvidenceNote:
    family: str
    state: EvidenceState
    reason: str


@dataclass(frozen=True, slots=True)
class CandidateAssessment:
    evidence: CandidateEvidence
    measurements: tuple[ScientificMeasurement, ...]
    notes: tuple[EvidenceNote, ...]
    queue: ReviewQueue
    contributions: tuple[tuple[str, float], ...]
    score: float | None


@dataclass(frozen=True, slots=True)
class CandidatePriorities:
    source: PrioritySource
    policy: PriorityPolicy
    candidates: tuple[CandidateAssessment, ...]
    version: str = "14.0"
