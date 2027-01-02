"""Versioned scientific runs. Numerical buffers and sampler chains stay local."""

import json
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from hashlib import sha256
from math import isfinite

from .detection import TransitCandidate
from .ephemeris import TimingConfig
from .exceptions import InvalidInput
from .inference_strategy import StrategyConfig
from .modeling_quality import AssessmentConfig
from .morphology_detection import CombinedCalibration
from .multisignal import MultiSignalConfig
from .normalization import SegmentPolicy
from .priority import PriorityPolicy
from .profile_quality import AdaptiveProfileConfig
from .profiles import ProfileConfig
from .refinement import RefinementConfig
from .system_recovery import AdaptiveSearchConfig
from .vetting_calibration import VettingConfig
from .weak import WeakCalibration


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


class ExecutionProfile(StrEnum):
    FAST = "fast"
    STANDARD = "standard"
    DEEP = "deep"
    EXPERIMENTAL = "experimental"
    VALIDATION = "validation"


class ScienceState(StrEnum):
    LIMITED = "limited"
    EMPTY = "no_supported_signal"
    INSUFFICIENT = "insufficient_support"
    INVALID = "invalid_input"
    NUMERICAL = "numerical_failure"


@dataclass(frozen=True, slots=True)
class PreparationConfig:
    quality_mask: int | None = None
    gap_factor: float = 5.0
    segments: SegmentPolicy = SegmentPolicy()

    def __post_init__(self) -> None:
        if not (
            isfinite(self.gap_factor)
            and self.gap_factor > 1
            and (
                self.quality_mask is None
                or type(self.quality_mask) is int
                and 0 <= self.quality_mask < 2**64
            )
        ):
            raise InvalidInput("Invalid quality settings")


@dataclass(frozen=True, slots=True)
class ScienceConfig:
    profile: ExecutionProfile = ExecutionProfile.STANDARD
    preparation: PreparationConfig = PreparationConfig()
    search: MultiSignalConfig = MultiSignalConfig()
    recovery: AdaptiveSearchConfig = AdaptiveSearchConfig()
    noise_hours: tuple[float, ...] = (0.5, 1, 2, 3, 6, 12)
    refinement: RefinementConfig = RefinementConfig(max_candidates=3)
    vetting: VettingConfig = VettingConfig()
    assessment: AssessmentConfig = AssessmentConfig(profile_steps=0, bootstrap_draws=0)
    inference: StrategyConfig = StrategyConfig()
    cycles: tuple[int, ...] = (0,)
    timing: TimingConfig = TimingConfig()
    folding: ProfileConfig = ProfileConfig()
    adaptive: AdaptiveProfileConfig = AdaptiveProfileConfig()
    priority: PriorityPolicy = PriorityPolicy()
    weak: WeakCalibration | None = None
    morphology: CombinedCalibration | None = None

    def __post_init__(self) -> None:
        if self.profile == ExecutionProfile.FAST:
            # A FAST request always caps work, including direct construction.
            object.__setattr__(
                self,
                "search",
                replace(
                    self.search,
                    max_iterations=1,
                    candidates_per_pass=1,
                    windows=(1.0,),
                    physical=replace(self.search.physical, profile=False),
                ),
            )
            object.__setattr__(
                self, "refinement", replace(self.refinement, max_candidates=1)
            )
            object.__setattr__(
                self,
                "recovery",
                replace(
                    self.recovery, max_signals=1, expanded_rank=1, extra_searches=0
                ),
            )
        if not (
            isinstance(self.profile, ExecutionProfile)
            and isinstance(self.cycles, tuple)
            and self.cycles
            and all(type(i) is int for i in self.cycles)
            and isinstance(self.noise_hours, tuple)
            and self.noise_hours
            and all(0 < h < float("inf") for h in self.noise_hours)
            and self.search.max_iterations <= self.recovery.max_signals
            and self.refinement.max_candidates == self.search.candidates_per_pass
            and (
                self.profile == ExecutionProfile.EXPERIMENTAL
                or (self.weak is None and self.morphology is None)
            )
        ):
            raise InvalidInput("Incompatible scientific settings")

    @property
    def manifest(self) -> str:
        return canonical({"schema": "16.0", "settings": asdict(self)})

    @property
    def fingerprint(self) -> str:
        return digest(self.manifest)


@dataclass(frozen=True, slots=True)
class ScienceStage:
    name: str
    version: str
    pass_number: int
    state: str
    input_digest: str
    evidence: str
    elapsed_seconds: float = field(compare=False)

    @property
    def fingerprint(self) -> str:
        return digest(
            canonical(
                (
                    self.name,
                    self.version,
                    self.pass_number,
                    self.state,
                    self.input_digest,
                    self.evidence,
                )
            )
        )


@dataclass(frozen=True, slots=True)
class ScienceSignal:
    candidate: TransitCandidate
    duration_hours: float
    iteration: int
    pass_number: int
    rank: int
    branch: int
    priority: str
    supported: bool
    follow_up: bool


@dataclass(frozen=True, slots=True)
class ScienceResult:
    """Evidence JSON is canonical and immutable. Durations are telemetry only."""

    configuration: str
    environment: str
    observations: str
    state: ScienceState
    stages: tuple[ScienceStage, ...]
    signals: tuple[ScienceSignal, ...]
    limitations: tuple[str, ...]
    schema: str = "16.0"

    @property
    def fingerprint(self) -> str:
        return digest(
            canonical(
                (
                    self.schema,
                    self.configuration,
                    self.environment,
                    self.observations,
                    self.state,
                    [s.fingerprint for s in self.stages],
                    [asdict(x) for x in self.signals],
                    self.limitations,
                )
            )
        )
