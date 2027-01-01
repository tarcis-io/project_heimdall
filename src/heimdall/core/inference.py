"""Immutable contracts for candidate-local circular posterior inference."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .modeling import PhysicalUncertainty
from .modeling_quality import ModelingAssessment, TransitAssessment


class NoiseLaw(StrEnum):
    GAUSSIAN = "gaussian"
    JITTER = "jitter"
    STUDENT = "student"
    AR1 = "ar1"


class InferenceStatus(StrEnum):
    CONVERGED = "converged"
    UNCONVERGED = "unconverged"
    SUPPORT = "insufficient_support"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class PhysicalPrior:
    """Uniform within bounds, optionally weighted by a Gaussian in physical units."""

    name: str
    lower: float
    upper: float
    gaussian: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not (
            self.name
            in (
                "period_days",
                "epoch_bjd_tdb",
                "radius_ratio",
                "impact",
                "scaled_axis",
                "jitter",
                "u1",
                "u2",
                "dilution",
            )
            and isfinite(self.lower)
            and isfinite(self.upper)
            and self.lower < self.upper
            and (
                self.gaussian is None
                or (
                    len(self.gaussian) == 2
                    and all(map(isfinite, self.gaussian))
                    and self.gaussian[1] > 0
                )
            )
        ):
            raise InvalidInput("Invalid physical prior")


@dataclass(frozen=True, slots=True)
class LikelihoodConfig:
    law: NoiseLaw = NoiseLaw.GAUSSIAN
    correlation: float = 0.5
    degrees: float = 4.0
    # Otherwise condition on the original sideband continuum.
    unit_baseline: bool = False

    def __post_init__(self) -> None:
        if not (
            isinstance(self.law, NoiseLaw)
            and 0 <= self.correlation < 1
            and 2 < self.degrees < 1e5
        ):
            raise InvalidInput("Invalid observation noise settings")


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    chains: int = 4
    warmup: int = 1200
    draws: int = 8000
    seed: int = 1100
    max_rhat: float = 1.01
    min_bulk: int = 400
    min_tail: int = 400
    max_relative_mcse: float = 0.05
    predictive_draws: int = 32

    def __post_init__(self) -> None:
        if not (
            all(
                type(n) is int
                for n in (
                    self.chains,
                    self.warmup,
                    self.draws,
                    self.seed,
                    self.min_bulk,
                    self.min_tail,
                    self.predictive_draws,
                )
            )
            and 2 <= self.chains <= 16
            and 0 <= self.warmup <= 50000
            and 16 <= self.draws <= 50000
            and self.seed >= 0
            and 1 <= self.max_rhat <= 1.2
            and min(self.min_bulk, self.min_tail) > 0
            and 0 < self.max_relative_mcse <= 0.5
            and 1 <= self.predictive_draws <= 256
        ):
            raise InvalidInput("Invalid chain budget or convergence criteria")


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    sampler: SamplerConfig = SamplerConfig()
    likelihood: LikelihoodConfig = LikelihoodConfig()
    priors: tuple[PhysicalPrior, ...] = ()
    # Independent Gaussian stellar density constraint in kg/m³.
    density: tuple[float, float] | None = None
    recovery_evaluations: int = 200

    def __post_init__(self) -> None:
        names = {p.name for p in self.priors}
        if (
            len(names) != len(self.priors)
            or type(self.recovery_evaluations) is not int
            or not 0 <= self.recovery_evaluations <= 1000
            or ("jitter" in names and self.likelihood.law != NoiseLaw.JITTER)
            or (
                self.density is not None
                and (
                    len(self.density) != 2
                    or not all(v > 0 and isfinite(v) for v in self.density)
                )
            )
        ):
            raise InvalidInput("Incompatible prior or recovery settings")


@dataclass(frozen=True, slots=True)
class ChainDiagnostics:
    rhat: float
    bulk_ess: float
    tail_ess: float
    autocorrelation_time: float
    mcse: float
    relative_mcse: float
    boundary_fraction: float
    passed: bool


@dataclass(frozen=True, slots=True)
class CredibleInterval:
    level: float
    equal_tail: tuple[float, float]
    shortest: tuple[float, float]
    lower_limit: float
    upper_limit: float
    informative: bool
    eligible: bool


@dataclass(frozen=True, slots=True)
class PosteriorSummary:
    name: str
    median: float
    intervals: tuple[CredibleInterval, ...]
    diagnostics: ChainDiagnostics
    information_nats: float
    # Change in median after removing Gaussian prior weights, in posterior SDs.
    prior_shift: float


@dataclass(frozen=True, slots=True)
class PredictiveCurve:
    indices: tuple[int, ...]
    mean_flux: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    residual_rms_ppm: float
    replicated_rms_probability: float


@dataclass(frozen=True, slots=True)
class Posterior:
    names: tuple[str, ...]
    chains: tuple[tuple[tuple[float, ...], ...], ...]
    acceptance: tuple[float, ...]
    summaries: tuple[PosteriorSummary, ...]
    maximum_likelihood: tuple[float, ...]
    maximum_posterior: tuple[float, ...]
    correlations: tuple[tuple[float, ...], ...]
    grazing_probability: float
    prior_grazing_probability: float
    chain_grazing: tuple[float, ...]
    chain_medians: tuple[tuple[float, ...], ...]
    # Conditional medians for each populated geometric regime.
    geometry_medians: tuple[tuple[str, int, tuple[float, ...]], ...]
    mode_disagreement: bool
    predictive: PredictiveCurve
    uncertainty: PhysicalUncertainty = PhysicalUncertainty.UNCALIBRATED


@dataclass(frozen=True, slots=True)
class InferenceResult:
    source: TransitAssessment
    config: InferenceConfig
    status: InferenceStatus
    geometry_status: str
    sampler: str
    recovery: TransitAssessment | None = None
    posterior: Posterior | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class CandidatePosteriors:
    source: ModelingAssessment
    results: tuple[InferenceResult, ...]
