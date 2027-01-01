"""Backend-independent decisions and computational evidence for a local transit."""

from dataclasses import dataclass, field
from enum import StrEnum

from .exceptions import InvalidInput
from .inference import ChainDiagnostics
from .inference_geometry import Reconstruction, UmbrellaConfig, WeightedEstimate
from .modeling_quality import TransitAssessment


class InferenceStrategy(StrEnum):
    AUTOMATIC = "automatic"
    METROPOLIS = "metropolis"
    DIFFERENTIAL = "differential_evolution"
    TEMPERED = "tempered"
    UMBRELLA = "umbrella"
    NESTED = "nested"


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    strategy: InferenceStrategy = InferenceStrategy.AUTOMATIC
    windows: UmbrellaConfig = UmbrellaConfig(centers=(0.2, 1.1, 5.0), bandwidth=1.1)
    fallback: InferenceStrategy | None = None
    temperature: float = 3.0
    differential_windows: bool = True
    block_probability: float = 0.15

    def __post_init__(self) -> None:
        if not (
            isinstance(self.strategy, InferenceStrategy)
            and (
                self.fallback is None
                or isinstance(self.fallback, InferenceStrategy)
                and self.fallback not in (InferenceStrategy.AUTOMATIC, self.strategy)
            )
            and 1 < self.temperature <= 100
            and 0 <= self.block_probability < 1
            and not self.windows.stages
        ):
            raise InvalidInput(
                "Invalid strategy, fallback, budget or proposal settings"
            )


@dataclass(frozen=True, slots=True)
class ChainProfile:
    acceptance: float
    calls: int
    rejected: tuple[tuple[str, int], ...]
    covariance_condition: float
    warmup: tuple[tuple[int, float, float], ...]
    swaps: int
    elapsed_seconds: float = field(compare=False)


@dataclass(frozen=True, slots=True)
class ParameterDiagnostic:
    name: str
    statistics: ChainDiagnostics
    failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StrategyWindow:
    center: float | None
    chains: tuple[ChainProfile, ...]
    parameters: tuple[ParameterDiagnostic, ...]
    mass: float | None


@dataclass(frozen=True, slots=True)
class ParameterReliability:
    name: str
    state: str
    estimate: WeightedEstimate | None
    prior_shift: float | None
    width_ratio: float | None
    strongest_correlation: float | None


@dataclass(frozen=True, slots=True)
class NestedRun:
    calls: int
    limit: int
    effective_size: float
    log_evidence: float
    evidence_error: float


@dataclass(frozen=True, slots=True)
class StrategyAttempt:
    strategy: InferenceStrategy
    reason: str
    failures: tuple[str, ...]
    windows: tuple[StrategyWindow, ...] = ()
    reconstruction: Reconstruction | None = None
    nested: tuple[NestedRun, ...] = ()
    grazing_mass: float | None = None
    parameters: tuple[ParameterReliability, ...] = ()
    rank_draws: tuple[tuple[float, ...], ...] = ()
    correlations: tuple[tuple[float, ...], ...] = ()
    eigenvalues: tuple[float, ...] = ()
    predictive: tuple[tuple[str, float | None], ...] = ()
    setup_calls: int = 0
    elapsed_seconds: float = field(default=0.0, compare=False)


@dataclass(frozen=True, slots=True)
class StrategyResult:
    source: TransitAssessment
    config: StrategyConfig
    attempts: tuple[StrategyAttempt, ...]
    alternatives: tuple[StrategyAttempt, ...]
    parameters: tuple[ParameterReliability, ...]
    calibrated: bool = False
