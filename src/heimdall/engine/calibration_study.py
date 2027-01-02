"""Fit diagnostic scale factors on independent calibration hosts only."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from math import ceil, sqrt

from heimdall.core import (
    IntervalObservation,
    InvalidInput,
    StudySplit,
    canonical,
    digest,
)

type Scope = Callable[[IntervalObservation], str]


def _band(x: IntervalObservation) -> str:
    return "weak" if x.snr < 10 else "strong"


SCOPES: dict[str, Scope] = {
    "global": lambda _: "*",
    "mission": lambda x: x.mission,
    "snr": _band,
    "conditional": lambda x: f"{x.mission}/{_band(x)}",
}


@dataclass(frozen=True)
class IntervalScale:
    strategy: str
    group: str
    version: str
    training_hash: str
    hosts: tuple[str, ...]
    factor: float | None
    scope: Scope

    def apply(self, x: IntervalObservation) -> IntervalObservation | None:
        if x.host in self.hosts or x.split not in (
            StudySplit.VALIDATION,
            StudySplit.HOLDOUT,
        ):
            raise InvalidInput("Calibration leakage")
        if self.factor is None or _group(x, self.scope) != self.group:
            return None
        return replace(
            x,
            low=x.center - (x.center - x.low) * self.factor,
            high=x.center + (x.high - x.center) * self.factor,
        )


def _group(x: IntervalObservation, scope: Scope) -> str:
    return canonical([x.parameter, x.method, x.level, scope(x)])


def fit_scales(
    rows: list[IntervalObservation],
    strategy: str,
    *,
    minimum: int = 30,
    scopes: dict[str, Scope] = SCOPES,
) -> list[IntervalScale]:
    """Use the worst miss per star. Conformal ranks never extrapolate."""
    if minimum < 2 or any(x.split != StudySplit.CALIBRATION for x in rows):
        raise InvalidInput("Expected only calibration data and at least two hosts")
    scope = scopes["global" if strategy in ("empirical", "conformal") else strategy]
    groups: dict[str, dict[str, float]] = {}
    hosts = tuple(sorted({x.host for x in rows}))
    identity = digest(canonical(sorted(canonical(asdict(x)) for x in rows)))
    levels = {}
    for x in rows:
        key = _group(x, scope)
        levels[key] = x.level
        scores = groups.setdefault(key, {})
        scores[x.host] = max(scores.get(x.host, 0), x.ratio)
    result = []
    for key, scores in sorted(groups.items()):
        values = sorted(scores.values())
        n = len(values)
        factor = None
        if n >= minimum:
            if strategy in ("empirical", "conformal"):
                rank = ceil((n + int(strategy == "conformal")) * levels[key])
                if rank <= n:
                    factor = max(1.0, values[rank - 1])
            else:
                factor = max(1.0, sqrt(sum(v * v for v in values) / n))
        result.append(
            IntervalScale(strategy, key, "16.1", identity, hosts, factor, scope)
        )
    return result
