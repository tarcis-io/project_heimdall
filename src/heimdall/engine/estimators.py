"""Window estimators operate on normalized flux only, without event times."""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from heimdall.core import AnalysisConfig, InvalidInput

type Vector = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class WindowFit:
    location: float
    effective_support: float
    iterations: int = 1
    converged: bool = True
    excluded: tuple[int, ...] = ()
    downweighted: tuple[int, ...] = ()
    degree: int = 0
    condition: float | None = None
    fallbacks: tuple[str, ...] = ()


class TrendEstimator(Protocol):
    @property
    def config(self) -> AnalysisConfig: ...

    def fit(self, values: Vector, min_samples: int) -> WindowFit: ...


class TransitProtectionStrategy(Protocol):
    @property
    def config(self) -> AnalysisConfig: ...

    def weights(self, residuals: Vector) -> Vector:
        """Return factors in [0,1] for residuals expressed in robust sigma units."""
        ...


@dataclass(frozen=True, slots=True)
class AsymmetricWeighting:
    threshold: float = 2.0

    def __post_init__(self) -> None:
        _validate_threshold(self.threshold)

    @property
    def config(self) -> AnalysisConfig:
        return AnalysisConfig(
            "asymmetric", "1.0.0", parameters=(("threshold", str(self.threshold)),)
        )

    def weights(self, residuals: Vector) -> Vector:
        excess = np.maximum(0.0, -residuals - self.threshold)
        return 1 / (1 + excess**2)


@dataclass(frozen=True, slots=True)
class ProvisionalMask:
    threshold: float = 2.5

    def __post_init__(self) -> None:
        _validate_threshold(self.threshold)

    @property
    def config(self) -> AnalysisConfig:
        return AnalysisConfig(
            "provisional-mask",
            "1.0.0",
            parameters=(("threshold", str(self.threshold)),),
        )

    def weights(self, residuals: Vector) -> Vector:
        return (residuals >= -self.threshold).astype(float)


def _validate_threshold(value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise InvalidInput("Expected a positive finite protection threshold")


@dataclass(frozen=True, slots=True)
class MedianEstimator:
    config = AnalysisConfig("rolling-median", "1.0.0")

    def fit(self, values: Vector, min_samples: int) -> WindowFit:
        return WindowFit(float(np.median(values)), float(values.size))


def _effective(weights: Vector) -> float:
    """Kish effective sample size for the final local weights."""
    return float(weights.sum() ** 2 / np.dot(weights, weights))


@dataclass(frozen=True, slots=True)
class BiweightEstimator:
    config = AnalysisConfig("rolling-biweight", "1.0.0")

    def fit(self, values: Vector, min_samples: int) -> WindowFit:
        center = float(np.median(values))
        delta = values - center
        mad = float(np.median(np.abs(delta)))
        if mad == 0:
            return WindowFit(center, float(np.count_nonzero(delta == 0)))
        inliers = delta[np.abs(delta) < 6.0 * mad]
        weights = (1.0 - (inliers / (6.0 * mad)) ** 2) ** 2
        return WindowFit(
            center + float(np.dot(inliers, weights) / weights.sum()),
            _effective(weights),
        )


@dataclass(frozen=True, slots=True)
class IterativeBiweight:
    """Iteratively reweight around the previous location with a fixed initial MAD."""

    max_iterations: int = 5
    tolerance: float = 1e-6
    tuning: float = 6.0
    protection: TransitProtectionStrategy | None = None
    max_fraction: float = 0.2

    def __post_init__(self) -> None:
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise InvalidInput("Expected a positive iteration limit")
        if not isfinite(self.tolerance) or self.tolerance <= 0:
            raise InvalidInput("Expected a positive finite tolerance")
        if not isfinite(self.tuning) or self.tuning <= 1:
            raise InvalidInput("Expected a finite tuning constant above one")
        if not 0 <= self.max_fraction < 1:
            raise InvalidInput("Protection fraction must be in [0,1)")

    @property
    def config(self) -> AnalysisConfig:
        return AnalysisConfig(
            "iterative-biweight",
            "1.0.0",
            parameters=(
                ("max_iterations", str(self.max_iterations)),
                ("tolerance", str(self.tolerance)),
                ("tuning", str(self.tuning)),
                ("max_fraction", str(self.max_fraction)),
                (
                    "protection",
                    json.dumps(
                        asdict(self.protection.config) if self.protection else None,
                        sort_keys=True,
                    ),
                ),
            ),
        )

    def weights(
        self, delta: Vector, mad: float, min_samples: int
    ) -> tuple[Vector, Vector]:
        """Shared Tukey weights and optional one-sided protection factors."""
        u = np.clip(delta / (self.tuning * mad), -1, 1)
        weights = (1 - u**2) ** 2
        factors = np.ones_like(delta)
        if self.protection is not None:
            proposed = self.protection.weights(delta / (1.4826 * mad))
            if proposed.shape != delta.shape or not np.all(
                (proposed >= 0) & (proposed <= 1)
            ):
                raise InvalidInput("Invalid protection weights")
            # Prefer deepest dips, retaining at least min_samples positive weights.
            limit = min(
                int(self.max_fraction * len(delta)),
                max(0, int(np.count_nonzero(weights)) - min_samples),
            )
            candidates = np.flatnonzero((delta < 0) & (proposed < 1) & (weights > 0))
            chosen = candidates[np.argsort(delta[candidates], kind="stable")[:limit]]
            factors[chosen] = proposed[chosen]
            weights *= factors
        return weights, factors

    def fit(self, values: Vector, min_samples: int) -> WindowFit:
        center = float(np.median(values))
        mad = float(np.median(abs(values - center)))
        if mad == 0:
            return WindowFit(center, float(np.count_nonzero(values == center)))
        step = 0
        while step < self.max_iterations:
            step += 1
            delta = values - center
            weights, factors = self.weights(delta, mad, min_samples)
            change = float(np.dot(delta, weights) / weights.sum())
            center += change
            if abs(change) <= self.tolerance:
                break
        return WindowFit(
            center,
            _effective(weights),
            step,
            abs(change) <= self.tolerance,
            tuple(map(int, np.flatnonzero(factors == 0))),
            tuple(map(int, np.flatnonzero((factors > 0) & (factors < 1)))),
        )
