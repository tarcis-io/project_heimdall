"""Contracts for independent, overlapping biased chains."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .inference import ChainDiagnostics, InferenceConfig, PredictiveCurve
from .inference_quality import PopulationConfig, RegionalStart
from .modeling_quality import TransitAssessment


class GeometryChart(StrEnum):
    GAMMA = "gamma"
    CHORD = "chord"
    DENSITY = "density"


class GeometryOutcome(StrEnum):
    IDENTIFIED = "converged_identifiable"
    DEGENERATE = "converged_degenerate"
    MULTIMODAL = "converged_multimodal"
    PRIOR = "prior_dominated"
    INSUFFICIENT = "insufficient_information"
    EXPLORATION = "exploration_failed"
    NORMALIZATION = "normalization_failed"
    FAILURE = "numerical_failure"


@dataclass(frozen=True, slots=True)
class UmbrellaConfig:
    model: PopulationConfig = PopulationConfig()
    chart: GeometryChart = GeometryChart.GAMMA
    centers: tuple[float, ...] = (-0.65, 0.15, 1.0, 2.0, 5.0, 12.0)
    bandwidth: float = 0.55
    stages: tuple[int, ...] = ()
    min_overlap: float = 0.001
    max_mass_error: float = 0.05
    min_growth: float = 1.1
    refits: tuple[InferenceConfig, ...] = ()

    def __post_init__(self) -> None:
        s = self.model.inference.sampler
        schedule = (s.draws, *self.stages)
        if not (
            isinstance(self.chart, GeometryChart)
            and isinstance(self.centers, tuple)
            and 2 <= len(self.centers) <= 16
            and all(isfinite(v) and v > -1 for v in self.centers)
            and tuple(sorted(set(self.centers))) == self.centers
            and 0.05 <= self.bandwidth <= 4
            and 0 < self.min_overlap < 1
            and 0 < self.max_mass_error <= 0.5
            and 1 <= self.min_growth <= 10
            and isinstance(self.stages, tuple)
            and len(schedule) <= 10
            and all(type(d) is int and d <= 65536 for d in schedule)
            and tuple(sorted(set(schedule))) == schedule
            and not self.model.alternatives
            and not self.model.extra_draws
            and self.model.temperatures == (1.0,)
            and isinstance(self.refits, tuple)
            and all(
                v.sampler == s
                and v.likelihood == self.model.inference.likelihood
                and (v.priors, v.density)
                != (self.model.inference.priors, self.model.inference.density)
                for v in self.refits
            )
        ):
            raise InvalidInput("Invalid umbrella windows, budgets or comparisons")


@dataclass(frozen=True, slots=True)
class WindowAudit:
    center: float
    acceptance: tuple[float, ...]
    diagnostics: tuple[ChainDiagnostics, ...]


@dataclass(frozen=True, slots=True)
class Reconstruction:
    overlap: tuple[tuple[float, ...], ...]
    normalizers: tuple[float, ...]
    normalization_sd: tuple[float, ...]
    effective_size: float
    mass_sd: float
    connected: bool
    stable: bool


@dataclass(frozen=True, slots=True)
class WeightedEstimate:
    name: str
    median: float
    intervals: tuple[tuple[float, float, float], ...]
    contraction: float
    eligible: bool = False


@dataclass(frozen=True, slots=True)
class PriorComparison:
    outcome: GeometryOutcome
    shift: float | None = None
    width_ratio: float | None = None
    mass_change: float | None = None
    distance: float | None = None


@dataclass(frozen=True, slots=True)
class UmbrellaResult:
    source: TransitAssessment
    config: UmbrellaConfig
    outcome: GeometryOutcome
    starts: tuple[RegionalStart, ...] = ()
    windows: tuple[WindowAudit, ...] = ()
    reconstruction: Reconstruction | None = None
    estimates: tuple[WeightedEstimate, ...] = ()
    grazing_mass: float | None = None
    correlations: tuple[tuple[float, ...], ...] = ()
    predictive: PredictiveCurve | None = None
    checks: tuple[tuple[str, float | None], ...] = ()
    comparisons: tuple[PriorComparison, ...] = ()
    prior_stable: bool | None = None
    budgets: tuple[int, ...] = ()
    reason: str | None = None
    calibrated: bool = False
    rank_draws: tuple[tuple[float, ...], ...] = ()
