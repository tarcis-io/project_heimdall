"""Immutable diagnostics for comparisons between blind searches."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .detection import DetectionPeak, DetectionResult
from .exceptions import InvalidInput
from .noise import NoiseReliability


class Statistic(StrEnum):
    RAW = "raw"
    BETA = "beta"
    DURATION = "duration"
    LOCAL = "local"
    EVENT = "event"


@dataclass(frozen=True, slots=True)
class RankingConfig:
    statistic: Statistic = Statistic.RAW
    local_radius: int = 100
    refine: int = 0
    consensus_bonus: float = 0.0
    event_weight: float = 0.0
    duration_ratio: float = 2.0
    harmonic_tolerance: float = 0.005

    def __post_init__(self) -> None:
        object.__setattr__(self, "statistic", Statistic(self.statistic))
        if (
            type(self.local_radius) is not int
            or self.local_radius < 2
            or type(self.refine) is not int
            or self.refine < 0
            or not 0 <= self.consensus_bonus <= 1
            or not 0 <= self.event_weight <= 1
            or not 1 <= self.duration_ratio < float("inf")
            or not 0 <= self.harmonic_tolerance < 0.1
        ):
            raise InvalidInput("Invalid ranking configuration")


@dataclass(frozen=True, slots=True)
class Event:
    cycle: int
    samples: int
    coverage: float
    depth: float
    error: float
    snr: float
    without_snr: float


@dataclass(frozen=True, slots=True)
class Evidence:
    events: tuple[Event, ...]
    support: float
    dominance: float
    effective_events: float
    dispersion: float
    snr: float


@dataclass(frozen=True, slots=True)
class PeakScore:
    scale: int
    window_days: float
    original: DetectionPeak
    peak: DetectionPeak
    evidence: Evidence
    noise_hours: float
    reliability: NoiseReliability
    beta_snr: float | None
    duration_snr: float | None
    sde: float | None
    local_sde: float | None


@dataclass(frozen=True, slots=True)
class Association:
    members: tuple[PeakScore, ...]
    score: float | None
    harmonic_of_primary: str | None = None


@dataclass(frozen=True, slots=True)
class RankedSearch:
    settings: RankingConfig
    searches: tuple[DetectionResult, ...]
    groups: tuple[Association, ...]

    @property
    def maximum(self) -> float:
        return max(
            (group.score for group in self.groups if group.score is not None),
            default=0.0,
        )


@dataclass(frozen=True, slots=True)
class EmpiricalNull:
    """One maximum per independent full-search control. Ties count against discovery."""

    maxima: tuple[float, ...]

    def __post_init__(self) -> None:
        values = tuple(self.maxima)
        if not values or not all(map(isfinite, values)):
            raise InvalidInput("Expected finite control maxima")
        object.__setattr__(self, "maxima", values)

    def probability(self, observed: float) -> float:
        if not isfinite(observed):
            raise InvalidInput("Expected a finite search statistic")
        return (1 + sum(value >= observed for value in self.maxima)) / (
            1 + len(self.maxima)
        )


@dataclass(frozen=True, slots=True)
class CandidateBudget:
    """Bound ranked groups and the subset passed on for diagnostic inspection."""

    retained: int = 15
    selected: int = 5

    def __post_init__(self) -> None:
        if (
            type(self.retained) is not int
            or type(self.selected) is not int
            or not 1 <= self.selected <= self.retained
        ):
            raise InvalidInput("Expected positive selected <= retained budgets")


@dataclass(frozen=True, slots=True)
class CandidateHandoff:
    """References the full blind searches. Selection does not confer acceptance."""

    search: RankedSearch
    budget: CandidateBudget = CandidateBudget()

    @property
    def retained(self) -> tuple[Association, ...]:
        return tuple(g for g in self.search.groups if g.score is not None)[
            : self.budget.retained
        ]

    @property
    def selected(self) -> tuple[Association, ...]:
        return self.retained[: self.budget.selected]
