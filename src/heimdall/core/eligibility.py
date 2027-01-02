"""Independent human follow-up decisions. No route changes a search score."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Protocol

from .exceptions import InvalidInput
from .review import ReviewedCandidate, ScientificReview


class EvidencePath(StrEnum):
    CENTER = "center_sampled"
    OVERLAP = "exposure_overlap"
    MODEL = "integrated_model"
    EVENTS = "event_depths"


class EligibilityState(StrEnum):
    FOLLOW_UP = "follow_up"
    REVIEW = "review"
    ABSTAIN = "abstain"


@dataclass(frozen=True, slots=True)
class EligibilityConfig:
    minimum_events: int = 4
    minimum_coverage: float = 0.4
    event_snr: float = 3.0

    def __post_init__(self) -> None:
        if (
            type(self.minimum_events) is not int
            or self.minimum_events < 4
            or not 0 < self.minimum_coverage <= 1
            or not isfinite(self.event_snr)
            or self.event_snr <= 0
        ):
            raise InvalidInput("Invalid fallback evidence thresholds")


@dataclass(frozen=True, slots=True)
class MeasurementSupport:
    path: EvidencePath
    available: bool
    supported: bool
    events: int
    detail: str


@dataclass(frozen=True, slots=True)
class EligibilityAssessment:
    source: ReviewedCandidate
    state: EligibilityState
    selected: EvidencePath | None
    measurements: tuple[MeasurementSupport, ...]
    blockers: tuple[str, ...]
    cautions: tuple[str, ...]


class EligibilityStrategy(Protocol):
    @property
    def name(self) -> str: ...
    def assess(
        self, candidate: ReviewedCandidate, review: ScientificReview
    ) -> EligibilityAssessment: ...


@dataclass(frozen=True, slots=True)
class FollowUpAssessment:
    source: ScientificReview
    strategy: EligibilityStrategy
    candidates: tuple[EligibilityAssessment, ...]
    version: str = "14.2"
