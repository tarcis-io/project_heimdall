"""Opt-in population inference. Unknown evidence is distinct from a failed check."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput
from .inference import InferenceConfig, NoiseLaw, Posterior
from .modeling import PhysicalBaseline
from .modeling_quality import TransitAssessment


class Coordinates(StrEnum):
    PHYSICAL = "physical"
    NORMALIZED = "normalized"
    DURATION = "duration"
    CONTACT = "contact"
    INGRESS = "ingress"


@dataclass(frozen=True, slots=True)
class PopulationConfig:
    inference: InferenceConfig = InferenceConfig()
    coordinates: Coordinates = Coordinates.DURATION
    walkers: int = 6
    temperatures: tuple[float, ...] = (1.0,)
    baseline: PhysicalBaseline = PhysicalBaseline.LINEAR
    continuum_sd: float = 0.002
    infer_ar: bool = False
    moving_average: bool = False
    evaluations: int = 60
    extra_draws: int = 0
    alternatives: tuple[InferenceConfig, ...] = ()

    def __post_init__(self) -> None:
        law = self.inference.likelihood.law
        t = self.temperatures
        if not (
            isinstance(self.coordinates, Coordinates)
            and isinstance(self.baseline, PhysicalBaseline)
            and type(self.walkers) is int
            and 3 <= self.walkers <= 32
            and type(self.evaluations) is int
            and 1 <= self.evaluations <= 1000
            and type(self.extra_draws) is int
            and 0 <= self.extra_draws <= 50000 - self.inference.sampler.draws
            and isinstance(t, tuple)
            and 1 <= len(t) <= 12
            and t[0] == 1
            and all(isfinite(b) and a < b for a, b in zip(t, t[1:], strict=False))
            and isfinite(self.continuum_sd)
            and self.continuum_sd > 0
            and (not self.infer_ar or law == NoiseLaw.AR1)
            and (not self.moving_average or law == NoiseLaw.GAUSSIAN)
            and (law != NoiseLaw.STUDENT or self.baseline == PhysicalBaseline.FIXED)
            and isinstance(self.alternatives, tuple)
            and all(
                v.likelihood == self.inference.likelihood
                and v.sampler == self.inference.sampler
                and (v.priors, v.density)
                != (self.inference.priors, self.inference.density)
                for v in self.alternatives
            )
        ):
            raise InvalidInput(
                "Invalid population, correlation, continuum or sensitivity settings"
            )


@dataclass(frozen=True, slots=True)
class RegionalStart:
    region: str
    optimized: bool
    point: tuple[float, ...]
    log_posterior: float | None
    separation: float
    message: str


@dataclass(frozen=True, slots=True)
class Mixing:
    occupancy: tuple[float, ...]
    transitions: tuple[int, ...]
    half_drift: float
    disagreement: float
    indicator_ess: float | None
    swap_rates: tuple[tuple[float, ...], ...]
    round_trips: tuple[int, ...]
    grazing_mass: float | None


@dataclass(frozen=True, slots=True)
class InferenceReliability:
    numerical: bool = False
    exploration: bool = False
    identifiable: bool = False
    prior_stable: bool | None = None
    predictive: bool | None = None
    calibrated: bool | None = None


@dataclass(frozen=True, slots=True)
class PopulationResult:
    source: TransitAssessment
    config: PopulationConfig
    quality: InferenceReliability = InferenceReliability()
    starts: tuple[RegionalStart, ...] = ()
    posterior: Posterior | None = None
    mixing: Mixing | None = None
    checks: tuple[tuple[str, float | None], ...] = ()
    shifts: tuple[float | None, ...] = ()
    reason: str | None = None
    extended: bool = False
