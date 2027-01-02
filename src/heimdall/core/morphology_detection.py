"""Frozen blind-search evidence. Template scores do not imply planet status."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

from .detection import Periodogram, TransitCandidate
from .exceptions import InvalidInput
from .system_recovery import SystemRecoveryResult


class TransitShape(StrEnum):
    BOX = "box"
    TRIANGLE = "triangle"
    TRAPEZOID = "trapezoid"
    ROUNDED = "rounded"
    PHYSICAL = "uniform_disk"


@dataclass(frozen=True, slots=True)
class MorphologySearchConfig:
    period_min: float = 0.7
    period_max: float = 15
    grid_size: int = 2400
    peaks: int = 10
    durations: tuple[float, ...] = (0.6, 1.0, 1.6, 2.5, 4.0)
    shapes: tuple[TransitShape, ...] = tuple(TransitShape)
    minimum_events: int = 3
    minimum_score: float = 7.0
    alpha: float = 0.01

    def __post_init__(self) -> None:
        if not (
            0 < self.period_min < self.period_max < float("inf")
            and type(self.grid_size) is int
            and 16 <= self.grid_size <= 50000
            and type(self.peaks) is int
            and 1 <= self.peaks <= 50
            and type(self.minimum_events) is int
            and self.minimum_events >= 3
            and 0 < self.alpha < 1
            and 0 < self.minimum_score < float("inf")
            and isinstance(self.durations, tuple)
            and self.durations
            and all(0 < h < self.period_min * 12 for h in self.durations)
            and isinstance(self.shapes, tuple)
            and self.shapes
            and all(isinstance(s, TransitShape) for s in self.shapes)
        ):
            raise InvalidInput("Invalid morphology grid or thresholds")


@dataclass(frozen=True, slots=True)
class MorphologyPeak:
    candidate: TransitCandidate
    duration_hours: float
    shape: TransitShape
    score: float
    events: int
    positive: int
    dominance: float
    beta: float
    grid_index: int


@dataclass(frozen=True, slots=True)
class MorphologySearch:
    settings: MorphologySearchConfig
    periodogram: Periodogram = field(repr=False)
    peaks: tuple[MorphologyPeak, ...]
    residual: bool = False


@dataclass(frozen=True, slots=True)
class CombinedCalibration:
    settings: MorphologySearchConfig
    maxima: tuple[float, ...]

    def __post_init__(self) -> None:
        if not (
            isinstance(self.maxima, tuple)
            and self.maxima
            and all(isfinite(v) and v >= 0 for v in self.maxima)
        ):
            raise InvalidInput("Expected independent finite search maxima")

    def tail(self, score: float) -> float:
        return (1 + sum(x >= score for x in self.maxima)) / (len(self.maxima) + 1)


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    candidate: TransitCandidate
    duration_hours: float
    sources: tuple[str, ...]
    score: float
    tail: float | None
    retained: bool
    reason: str


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    source: SystemRecoveryResult = field(repr=False)
    searches: tuple[MorphologySearch, ...]
    groups: tuple[FusedCandidate, ...]
    maximum: float
    calibration: CombinedCalibration | None
    version: str = "15.2"

    @property
    def candidates(self) -> tuple[TransitCandidate, ...]:
        return tuple(g.candidate for g in self.groups if g.retained)
