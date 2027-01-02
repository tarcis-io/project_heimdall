"""Immutable evidence from the optional weak-signal experiment."""

from dataclasses import dataclass
from math import isfinite

from .detection import TransitCandidate
from .exceptions import InvalidInput


@dataclass(frozen=True, slots=True)
class WeakSearchConfig:
    periods: int = 1600
    peaks: int = 6
    rounds: int = 4
    whiten: bool = True
    alpha: float = 0.01
    strong_score: float = 10.0

    def __post_init__(self) -> None:
        if not (
            all(type(i) is int for i in (self.periods, self.peaks, self.rounds))
            and 100 <= self.periods <= 20000
            and 1 <= self.peaks <= 20
            and 1 <= self.rounds <= 5
            and type(self.whiten) is bool
            and 0 < self.alpha <= 0.05
            and 9 <= self.strong_score < float("inf")
        ):
            raise InvalidInput("Invalid weak-search settings")


@dataclass(frozen=True, slots=True)
class WeakCalibration:
    settings: WeakSearchConfig
    maxima: tuple[float, ...]
    residual: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not (
            isinstance(self.maxima, tuple)
            and isinstance(self.residual, tuple)
            and self.maxima
            and all(isfinite(x) and x >= 0 for x in (*self.maxima, *self.residual))
        ):
            raise InvalidInput("Expected finite null maxima")

    def tail(self, score: float, residual: bool = False) -> float:
        def empirical(values: tuple[float, ...]) -> float:
            return (1 + sum(x >= score for x in values)) / (len(values) + 1)

        base = empirical(self.maxima)
        return max(base, empirical(self.residual)) if residual else base


@dataclass(frozen=True, slots=True)
class LocalDepth:
    depth: float
    error: float
    interval: tuple[float, float]
    score: float
    correlation: float
    events: int
    positive: int
    distinct: int
    dominance: float
    leave_one_out: float
    half_scores: tuple[float, float]
    scatter: float


@dataclass(frozen=True, slots=True)
class WeakPeak:
    candidate: TransitCandidate
    hours: float
    fit: LocalDepth
    iteration: int
    branch: str
    reason: str
    tail: float | None = None


@dataclass(frozen=True, slots=True)
class WeakSearch:
    settings: WeakSearchConfig
    peaks: tuple[WeakPeak, ...]
    # Scratch models never authorize changes to a caller's observations.
    models: tuple[WeakPeak, ...]

    @property
    def maximum(self) -> float:
        return max((p.fit.score for p in self.peaks), default=0.0)

    @property
    def review(self) -> tuple[WeakPeak, ...]:
        return tuple(p for p in self.peaks if p.reason == "review")
