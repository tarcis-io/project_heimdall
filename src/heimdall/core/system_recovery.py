"""Phase 15.1 records. Detection never grants removal or follow-up permission."""

from dataclasses import dataclass, field
from math import isfinite

from .detection import TransitCandidate
from .eligibility import EligibilityAssessment
from .exceptions import InvalidInput
from .multisignal import (
    MultiSignalResult,
    RecoveredSignal,
    SignalRemovalResult,
    StopReason,
)


@dataclass(frozen=True, slots=True)
class AdaptiveSearchConfig:
    max_signals: int = 5
    expanded_rank: int = 5
    beam_width: int = 1
    extra_searches: int = 2
    minimum_duration_snr: float = 5.5
    minimum_leave_one_out: float = 6
    minimum_contrast: float = 4
    adaptive_mask: bool = True

    def __post_init__(self) -> None:
        budgets = (
            (self.max_signals, 1, 10),
            (self.expanded_rank, 1, 5),
            (self.beam_width, 1, 3),
            (self.extra_searches, 0, 10),
        )
        if not all(
            type(x) is int and lo <= x <= hi for x, lo, hi in budgets
        ) or not all(
            isfinite(x) and x > 0
            for x in (
                self.minimum_duration_snr,
                self.minimum_leave_one_out,
                self.minimum_contrast,
            )
        ):
            raise InvalidInput(
                "Invalid adaptive search budget or significance threshold"
            )


@dataclass(frozen=True, slots=True)
class SystemReassessment:
    events: int
    positive: int
    excluded_samples: int
    depth_ppm: float
    noise_ppm: float
    contrast: float
    weakest_subset: float
    supported: bool


@dataclass(frozen=True, slots=True)
class SignalSupportAssessment:
    iteration: int
    rank: int
    source: EligibilityAssessment = field(repr=False)
    candidate: TransitCandidate
    duration_hours: float
    scales: int
    duration_snr: float
    leave_one_out: float
    legacy_rejections: tuple[str, ...]
    recovery_rejections: tuple[str, ...]
    detected: bool
    independent: bool
    removal_eligible: bool
    follow_up: bool
    original: SystemReassessment
    branch: int = 0


@dataclass(frozen=True, slots=True)
class ResidualBranch:
    number: int
    parent: int
    iteration: int
    target: RecoveredSignal
    proposal: SignalRemovalResult
    mask_width: float
    stop: StopReason | None
    searched: bool
    candidates: tuple[SignalSupportAssessment, ...]
    retained: bool


@dataclass(frozen=True, slots=True)
class SystemRecoveryResult:
    baseline: MultiSignalResult = field(repr=False)
    settings: AdaptiveSearchConfig
    assessments: tuple[SignalSupportAssessment, ...]
    signals: tuple[SignalSupportAssessment, ...]
    branches: tuple[ResidualBranch, ...]
    expanded: tuple[int, ...]
    extra_searches: int
    version: str = "15.1"
