"""Independent measurement quality and uncertainty contracts for circular fits."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .modeling import (
    CircularTransit,
    PhysicalFit,
    PhysicalFitConfig,
    PhysicalUncertainty,
)
from .vetting import VettingResult


class ConstraintState(StrEnum):
    WELL_CONSTRAINED = "well_constrained"
    WEAK = "weakly_constrained"
    BOUNDARY = "boundary_limited"
    DEGENERATE = "degenerate"
    MULTIMODAL = "multimodal"
    UNIDENTIFIABLE = "unidentifiable"
    INSUFFICIENT = "insufficient_data"


class GeometryState(StrEnum):
    RESOLVED = "fully_resolved"
    PARTIAL = "partially_resolved"
    POSSIBLE = "possibly_grazing"
    GRAZING = "fitted_grazing"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class FitExperiment:
    """Fixed input perturbation or independent a/R★ constraint (mean, sigma)."""

    name: str
    config: PhysicalFitConfig
    axis_constraint: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.name or (
            self.axis_constraint is not None
            and (
                len(self.axis_constraint) != 2
                or not all(isfinite(v) and v > 0 for v in self.axis_constraint)
            )
        ):
            raise InvalidInput("Supply a named experiment and positive constraint")


@dataclass(frozen=True, slots=True)
class AssessmentConfig:
    profile_steps: int = 5
    bootstrap_draws: int = 128
    block_size: int = 5
    seed: int = 101
    experiments: tuple[FitExperiment, ...] = ()

    def __post_init__(self) -> None:
        if not (
            all(
                type(v) is int
                for v in (
                    self.profile_steps,
                    self.bootstrap_draws,
                    self.block_size,
                    self.seed,
                )
            )
            and 0 <= self.profile_steps <= 16
            and (self.bootstrap_draws == 0 or 2 <= self.bootstrap_draws <= 2048)
            and 1 <= self.block_size <= 128
            and self.seed >= 0
            and len({e.name for e in self.experiments}) == len(self.experiments)
        ):
            raise InvalidInput("Invalid scan budget, seed or experiment names")


@dataclass(frozen=True, slots=True)
class ParameterInterval:
    method: str
    level: float
    # Open ends indicate missing crossings, never clipped confidence limits.
    regions: tuple[tuple[float | None, float | None], ...]
    informative: bool


@dataclass(frozen=True, slots=True)
class ParameterAssessment:
    name: str
    state: ConstraintState
    calibration: PhysicalUncertainty
    intervals: tuple[ParameterInterval, ...]
    profile: tuple[tuple[float, float | None], ...]
    # Maximum shift across successful sensitivity refits.
    sensitivity: float | None

    def eligible(self, level: float, method: str = "envelope") -> bool:
        """A central constraint alone cannot authorize a wider interval."""
        return self.state == ConstraintState.WELL_CONSTRAINED and any(
            b.level == level and b.method == method and b.informative
            for b in self.intervals
        )


@dataclass(frozen=True, slots=True)
class GeometryDiagnostics:
    state: GeometryState
    events: int
    ingress_seconds: float
    ingress_samples: int
    egress_samples: int
    full_samples: int
    exposure_over_ingress: float
    singular_values: tuple[float, ...]
    correlations: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class OrbitMode:
    orbit: CircularTransit
    delta_chi_square: float
    strategy: str


@dataclass(frozen=True, slots=True)
class TransitAssessment:
    fit: PhysicalFit
    settings: AssessmentConfig
    parameters: tuple[ParameterAssessment, ...]
    geometry: GeometryDiagnostics | None = None
    modes: tuple[OrbitMode, ...] = ()
    experiments: tuple[tuple[str, CircularTransit | None], ...] = ()
    restarted: bool = False


@dataclass(frozen=True, slots=True)
class ModelingAssessment:
    vetting: VettingResult
    assessments: tuple[TransitAssessment, ...]
