"""Independent detrending runs grouped by intended transit duration."""

from dataclasses import dataclass, replace
from math import isfinite

from heimdall.core import InvalidInput

from .arrays import NumericalCurve
from .detrending import Detrender


@dataclass(frozen=True, slots=True)
class DurationFamily:
    min_hours: float
    max_hours: float
    widths_days: tuple[float, ...]

    def __post_init__(self) -> None:
        widths = tuple(self.widths_days)
        if (
            not 0 < self.min_hours < self.max_hours < float("inf")
            or not widths
            or len(set(widths)) != len(widths)
            or any(not isfinite(w) or w <= 0 for w in widths)
        ):
            raise InvalidInput("Invalid duration family")
        object.__setattr__(self, "widths_days", widths)


DEFAULT_FAMILIES = (
    DurationFamily(0.5, 1, (0.3, 0.5)),
    DurationFamily(1, 3, (0.5, 1)),
    DurationFamily(3, 6, (1, 1.5, 2)),
    DurationFamily(6, 12, (2, 3, 4)),
)


@dataclass(frozen=True, slots=True)
class ScaleResult:
    window_days: float
    families: tuple[DurationFamily, ...]
    curve: NumericalCurve


@dataclass(frozen=True, slots=True)
class MultiScaleResult:
    original: NumericalCurve
    scales: tuple[ScaleResult, ...]


def detrend_scales(
    curve: NumericalCurve,
    stage: Detrender,
    families: tuple[DurationFamily, ...] = DEFAULT_FAMILIES,
) -> MultiScaleResult:
    """Evaluate shared widths once, without feeding one result into another."""
    if not families:
        raise InvalidInput("At least one duration family is required")
    widths = dict.fromkeys(w for family in families for w in family.widths_days)
    return MultiScaleResult(
        curve,
        tuple(
            ScaleResult(
                w,
                tuple(f for f in families if w in f.widths_days),
                replace(stage, window_days=w)(curve),
            )
            for w in widths
        ),
    )
