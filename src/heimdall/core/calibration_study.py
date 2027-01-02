"""Offline interval diagnostics. Never change a scientific measurement in place."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .exceptions import InvalidInput


class StudySplit(StrEnum):
    DEVELOPMENT = "development"
    CALIBRATION = "calibration"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


@dataclass(frozen=True, slots=True)
class IntervalObservation:
    host: str
    split: StudySplit
    mission: str
    snr: float
    parameter: str
    method: str
    level: float
    center: float
    low: float
    high: float
    truth: float

    def __post_init__(self) -> None:
        if not (
            self.host
            and self.mission
            and self.method
            and self.parameter
            and isinstance(self.split, StudySplit)
            and 0 < self.level < 1
            and self.low < self.center < self.high
            and all(map(isfinite, (self.snr, self.low, self.high, self.truth)))
        ):
            raise InvalidInput("Invalid interval observation")

    @property
    def score(self) -> float:
        """Interval width plus a nominal-level dependent miss penalty."""
        return (
            self.high
            - self.low
            + 2
            * max(self.low - self.truth, self.truth - self.high, 0)
            / (1 - self.level)
        )

    @property
    def ratio(self) -> float:
        width = (
            self.high - self.center
            if self.truth >= self.center
            else self.center - self.low
        )
        return abs(self.truth - self.center) / width
