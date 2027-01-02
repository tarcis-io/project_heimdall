"""Immutable iterative search ledger. All cadence indices address the original curve."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

from .detection import BLSConfig, TransitCandidate
from .eligibility import EligibilityAssessment, FollowUpAssessment
from .exceptions import InvalidInput
from .modeling import PhysicalFitConfig, QuadraticLimbDarkening
from .models import LightCurve
from .noise import NoiseReport
from .significance import RankingConfig, Statistic
from .timing_recovery import TimingRecovery


class RemovalMode(StrEnum):
    MASK = "mask"
    BOX = "box"
    PHYSICAL = "physical"
    HYBRID = "hybrid"


class SignalRelation(StrEnum):
    INDEPENDENT = "independent"
    DUPLICATE = "duplicate"
    HARMONIC = "harmonic"
    AMBIGUOUS = "ambiguous"


class StopReason(StrEnum):
    BUDGET = "iteration_budget"
    EXHAUSTED = "no_supported_signal"
    REPEATED = "no_independent_signal"
    UNSAFE = "unreliable_removal"
    SUPPORT = "insufficient_support"
    NOISE = "increased_noise"
    ARTIFACT = "correction_artifact"
    STALLED = "insufficient_improvement"


@dataclass(frozen=True, slots=True)
class SignalRemovalConfig:
    mode: RemovalMode = RemovalMode.HYBRID
    mask_width: float = 1.5
    minimum_factor: float = 0.8
    protected: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if not (
            isinstance(self.mode, RemovalMode)
            and 1 <= self.mask_width <= 3
            and 0 < self.minimum_factor < 1
            and isinstance(self.protected, tuple)
            and all(isfinite(a) and isfinite(b) and a <= b for a, b in self.protected)
        ):
            raise InvalidInput("Invalid signal removal settings")


@dataclass(frozen=True, slots=True)
class MultiSignalConfig:
    max_iterations: int = 3
    candidates_per_pass: int = 3
    minimum_score: float = 8.0
    minimum_samples: int = 50
    minimum_retained: float = 0.7
    maximum_noise_ratio: float = 1.25
    minimum_improvement: float = 0.25
    period_tolerance: float = 0.01
    removal: SignalRemovalConfig = SignalRemovalConfig()
    bls: BLSConfig = BLSConfig(grid_size=2001)
    ranking: RankingConfig = RankingConfig(
        Statistic.DURATION, consensus_bonus=0.2, event_weight=0.25
    )
    physical: PhysicalFitConfig = PhysicalFitConfig(
        QuadraticLimbDarkening(0.3, 0.2), 0.0
    )
    windows: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0)

    def __post_init__(self) -> None:
        if not (
            type(self.max_iterations) is int
            and 1 <= self.max_iterations <= 10
            and type(self.candidates_per_pass) is int
            and 1 <= self.candidates_per_pass <= 5
            and type(self.minimum_samples) is int
            and self.minimum_samples >= 10
            and 0 < self.minimum_score < float("inf")
            and 0 < self.minimum_retained <= 1
            and 1 <= self.maximum_noise_ratio < float("inf")
            and 0 < self.minimum_improvement <= 1
            and 0 < self.period_tolerance < 0.1
            and isinstance(self.windows, tuple)
            and self.windows
            and all(0 < w < float("inf") for w in self.windows)
        ):
            raise InvalidInput("Invalid multi-signal budgets or thresholds")


@dataclass(frozen=True, slots=True)
class RecoveredSignal:
    iteration: int
    assessment: EligibilityAssessment
    candidate: TransitCandidate
    duration_hours: float
    timing: TimingRecovery
    supported_cycles: int


@dataclass(frozen=True, slots=True)
class SignalAssociation:
    rank: int
    prior_iteration: int
    relation: SignalRelation
    period_ratio: float
    shared_events: int
    overlap_fraction: float
    epoch_distance_hours: float


@dataclass(frozen=True, slots=True)
class ResidualDiagnostics:
    before: NoiseReport
    after: NoiseReport
    noise_ratio: float
    retained_fraction: float
    original_depth_ppm: float
    residual_depth_ppm: float | None
    improvement: float
    artifact: bool
    protected_samples: int

    @property
    def remaining_power_fraction(self) -> float | None:
        """Squared relative depth at the fixed window, undefined after masking."""
        if self.residual_depth_ppm is None:
            return None
        ratio = self.residual_depth_ppm / self.original_depth_ppm
        return ratio * ratio


@dataclass(frozen=True, slots=True)
class SignalRemovalResult:
    mode: RemovalMode
    residual: LightCurve = field(repr=False)
    indices: tuple[int, ...] = field(repr=False)
    affected: tuple[int, ...] = field(repr=False)
    factors: tuple[float, ...] = field(repr=False)
    diagnostics: ResidualDiagnostics


@dataclass(frozen=True, slots=True)
class SearchIteration:
    number: int
    input_indices: tuple[int, ...] = field(repr=False)
    assessment: FollowUpAssessment
    associations: tuple[SignalAssociation, ...]
    signal: RecoveredSignal | None
    removal: SignalRemovalResult | None
    stop: StopReason | None


@dataclass(frozen=True, slots=True)
class MultiSignalResult:
    original: LightCurve = field(repr=False)
    settings: MultiSignalConfig
    strategies: tuple[str, ...]
    iterations: tuple[SearchIteration, ...]
    signals: tuple[RecoveredSignal, ...]
    residual: LightCurve = field(repr=False)
    stop: StopReason
    version: str = "15.0"
