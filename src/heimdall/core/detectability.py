"""Offline injection evidence. Never used to rank blind detections."""

from dataclasses import dataclass
from math import ceil
from statistics import NormalDist

from .exceptions import InvalidInput


@dataclass(frozen=True, slots=True)
class PopulationGoal:
    """Approximate independent hosts needed for a two-sided 95% precision goal."""

    proportion: float
    half_width: float
    recovery: float = 1.0
    availability: float = 1.0
    split_fraction: float = 1.0

    def __post_init__(self) -> None:
        if not (
            0 < self.proportion < 1
            and 0 < self.half_width < 1
            and all(
                0 < x <= 1
                for x in (self.recovery, self.availability, self.split_fraction)
            )
        ):
            raise InvalidInput("Invalid population planning probability")

    @property
    def eligible(self) -> int:
        p = self.proportion
        return ceil(NormalDist().inv_cdf(0.975) ** 2 * p * (1 - p) / self.half_width**2)

    @property
    def required(self) -> int:
        return ceil(
            self.eligible / (self.recovery * self.availability * self.split_fraction)
        )


@dataclass(frozen=True, slots=True)
class Detectability:
    nominal_ppm: float
    instantaneous_ppm: float
    integrated_ppm: float
    samples: int
    effective_samples: float
    white_snr: float
    correlated_snr: float
    transmission: float | None

    @property
    def band(self) -> str:
        if self.correlated_snr >= 12:
            return "high"
        return "moderate" if self.correlated_snr >= 7 else "low"
