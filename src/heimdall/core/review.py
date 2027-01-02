"""Review policy inputs and outputs, independent of numerical estimators."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from .detection import TransitCandidate
from .priority import CandidateAssessment, CandidatePriorities, PriorityPolicy
from .refinement_quality import Reliability


class ReviewRoute(StrEnum):
    FOLLOW_UP = "follow_up"
    REVIEW = "review"
    SPARSE = "sparse_review"
    ALIAS = "alias_review"
    ABSTAIN = "abstain"


class Severity(StrEnum):
    INFO = "information"
    CAUTION = "caution"
    MAJOR = "major"
    BLOCK = "insufficient_support"


@dataclass(frozen=True, slots=True)
class ReviewFlag:
    dimension: str
    severity: Severity
    reason: str


@dataclass(frozen=True, slots=True)
class ReviewEvidence:
    """Support counts refer to distinct cycles. Missing windows are not non-dips."""

    blind_score: float | None
    blind_events: int
    vetted_cycles: int
    positive_cycles: int
    predicted: int | None
    covered_non_dips: int | None
    consistent: bool
    refinement: Reliability | None
    grazing: bool
    use_blind: bool
    parameters: TransitCandidate
    alternatives: tuple[int, ...]
    flags: tuple[ReviewFlag, ...]


@dataclass(frozen=True, slots=True)
class ReviewDecision:
    route: ReviewRoute
    score: float | None
    contributions: tuple[tuple[str, float], ...]
    reason: str


class ReviewStrategy(Protocol):
    @property
    def name(self) -> str: ...

    def decide(
        self, row: CandidateAssessment, evidence: ReviewEvidence, policy: PriorityPolicy
    ) -> ReviewDecision: ...


@dataclass(frozen=True, slots=True)
class ReviewedCandidate:
    original: CandidateAssessment
    evidence: ReviewEvidence
    decision: ReviewDecision


@dataclass(frozen=True, slots=True)
class ScientificReview:
    baseline: CandidatePriorities
    strategy: ReviewStrategy
    candidates: tuple[ReviewedCandidate, ...]
    version: str = "14.1"
