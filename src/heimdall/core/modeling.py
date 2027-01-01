"""Circular transit contracts. Distances are in units of stellar radius."""

from dataclasses import dataclass
from enum import StrEnum
from math import acos, asin, degrees, isfinite, pi, sqrt

from .detection import TransitCandidate
from .exceptions import InvalidInput
from .refinement import FitStatus
from .vetting import VettingResult


@dataclass(frozen=True, slots=True)
class QuadraticLimbDarkening:
    u1: float
    u2: float

    def __post_init__(self) -> None:
        if not (0 <= self.u1 <= 2 and -self.u1 / 2 <= self.u2 <= 1 - self.u1):
            raise InvalidInput("Require nonnegative, monotone stellar intensity")


@dataclass(frozen=True, slots=True)
class CircularTransit:
    period_days: float
    epoch_bjd_tdb: float
    radius_ratio: float
    impact: float
    scaled_axis: float

    def __post_init__(self) -> None:
        k = self.radius_ratio
        if not (
            0 < self.period_days < float("inf")
            and isfinite(self.epoch_bjd_tdb)
            and 0 < k < 1
            and 0 <= self.impact < 1 + k < self.scaled_axis < float("inf")
        ):
            raise InvalidInput("Require a detached transiting circular orbit")

    @property
    def inclination_degrees(self) -> float:
        return degrees(acos(self.impact / self.scaled_axis))

    @property
    def duration_hours(self) -> float:
        b2 = self.impact**2
        return (
            24
            * self.period_days
            / pi
            * asin(
                sqrt(((1 + self.radius_ratio) ** 2 - b2) / (self.scaled_axis**2 - b2))
            )
        )


class PhysicalBaseline(StrEnum):
    FIXED = "fixed"
    CONSTANT = "constant"
    LINEAR = "linear"


@dataclass(frozen=True, slots=True)
class PhysicalFitConfig:
    limb: QuadraticLimbDarkening
    dilution: float
    baseline: PhysicalBaseline = PhysicalBaseline.LINEAR
    exposure_seconds: float | None = None
    samples: int = 7
    max_evaluations: int = 100
    profile: bool = True

    def __post_init__(self) -> None:
        if not (
            isinstance(self.limb, QuadraticLimbDarkening)
            and 0 <= self.dilution < 1
            and isinstance(self.baseline, PhysicalBaseline)
            and (
                self.exposure_seconds is None
                or 0 < self.exposure_seconds < float("inf")
            )
            and type(self.samples) is int
            and 1 <= self.samples <= 63
            and type(self.max_evaluations) is int
            and 1 <= self.max_evaluations <= 1000
        ):
            raise InvalidInput("Invalid physical transit settings")


class PhysicalUncertainty(StrEnum):
    UNAVAILABLE = "unavailable"
    UNCALIBRATED = "uncalibrated"
    UNRELIABLE = "unreliable"


@dataclass(frozen=True, slots=True)
class RadiusProfile:
    radius_ratio: float
    delta_chi_square: float | None


@dataclass(frozen=True, slots=True)
class PhysicalSolution:
    orbit: CircularTransit
    # Cycle number, level at predicted center and slope per day.
    baselines: tuple[tuple[int, float, float], ...]
    rms_ppm: float
    box_rms_ppm: float
    reduced_chi_square: float
    lag_one: float
    integration_error_ppm: float
    condition: float
    # Order follows CircularTransit, including epoch in days at the input cycle.
    covariance: tuple[tuple[float, ...], ...]
    profile: tuple[RadiusProfile, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PhysicalFit:
    candidate: TransitCandidate
    duration_hours: float
    config: PhysicalFitConfig
    backend: str
    status: FitStatus
    events: int
    samples: int
    start_chi_squares: tuple[float | None, ...] = ()
    solution: PhysicalSolution | None = None

    @property
    def uncertainty(self) -> PhysicalUncertainty:
        if not self.solution or not self.solution.covariance:
            return PhysicalUncertainty.UNAVAILABLE
        if self.solution.warnings:
            return PhysicalUncertainty.UNRELIABLE
        return PhysicalUncertainty.UNCALIBRATED


@dataclass(frozen=True, slots=True)
class PhysicalModelingResult:
    vetting: VettingResult
    fits: tuple[PhysicalFit, ...]
