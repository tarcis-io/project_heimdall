"""Time-aware local baseline fitting on irregularly sampled photometry."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Protocol, runtime_checkable

import numpy as np

from heimdall.core import AnalysisConfig, InvalidInput

from .estimators import (
    BiweightEstimator,
    IterativeBiweight,
    Vector,
    WindowFit,
    _effective,
)


@dataclass(frozen=True, slots=True, eq=False)
class FitWindow:
    """Aligned fit samples. The evaluation time may itself be masked."""

    times: Vector
    fluxes: Vector
    uncertainties: Vector | None
    center_time: float
    min_samples: int

    def __post_init__(self) -> None:
        if (
            self.times.ndim != 1
            or self.times.size < self.min_samples
            or self.min_samples < 3
            or not isfinite(self.center_time)
        ):
            raise InvalidInput("Invalid fit window")
        for name, values in (
            ("times", self.times),
            ("fluxes", self.fluxes),
            ("uncertainties", self.uncertainties),
        ):
            if values is not None:
                column = np.asarray(values, dtype=np.float64)
                if column.shape != self.times.shape or not np.isfinite(column).all():
                    raise InvalidInput("Expected finite aligned window columns")
                object.__setattr__(
                    self, name, np.frombuffer(column.tobytes(), dtype=np.float64)
                )
        if np.any(np.diff(self.times) <= 0) or (
            self.uncertainties is not None and np.any(self.uncertainties <= 0)
        ):
            raise InvalidInput("Expected increasing times and positive uncertainties")


@runtime_checkable
class TimeAwareTrendEstimator(Protocol):
    @property
    def config(self) -> AnalysisConfig: ...

    def fit_window(self, window: FitWindow) -> WindowFit: ...


@dataclass(frozen=True, slots=True)
class RobustLocalRegression:
    """Fit degree one or two with Tukey iteratively reweighted least squares."""

    degree: int = 1
    robust: IterativeBiweight = IterativeBiweight()
    max_condition: float = 1e6

    def __post_init__(self) -> None:
        if type(self.degree) is not int or self.degree not in (1, 2):
            raise InvalidInput("Choose linear or quadratic regression")
        if not isfinite(self.max_condition) or self.max_condition <= 1:
            raise InvalidInput("Expected a finite condition limit above one")

    @property
    def config(self) -> AnalysisConfig:
        settings = self.robust.config
        return AnalysisConfig(
            "robust-local-regression",
            "1.0.0",
            parameters=settings.parameters
            + (
                ("degree", str(self.degree)),
                ("max_condition", str(self.max_condition)),
                ("weighting", settings.algorithm + "@" + settings.version),
            ),
        )

    def fit_window(self, window: FitWindow) -> WindowFit:
        # Subtract the BJD origin before constructing powers. The intercept
        # is the fitted value at the requested time even on asymmetric edges.
        delta = window.times - window.center_time
        x = delta / np.max(np.abs(delta))
        reasons = []
        for degree in range(self.degree, 0, -1):
            minimum = max(window.min_samples, 2 * degree + 5)
            if len(x) < minimum:
                reasons.append(f"degree {degree}: insufficient samples")
                continue
            fit = self._solve(x, window.fluxes, degree, minimum)
            if isinstance(fit, WindowFit):
                return replace(fit, fallbacks=tuple(reasons))
            reasons.append(f"degree {degree}: {fit}")
        constant = BiweightEstimator().fit(window.fluxes, window.min_samples)
        return replace(constant, fallbacks=tuple(reasons))

    def _solve(
        self, x: Vector, y: Vector, degree: int, minimum: int
    ) -> WindowFit | str:
        design = np.vander(x, N=degree + 1, increasing=True)
        weights = np.ones_like(y)
        factors = weights
        previous = np.zeros(degree + 1)
        # Roundoff on an exact polynomial must not suppress valid samples.
        floor = 32 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(y))))
        step = 0
        while True:
            root = np.sqrt(weights)
            try:
                beta, _, rank, singular = np.linalg.lstsq(
                    design * root[:, None], y * root, rcond=None
                )
            except np.linalg.LinAlgError:
                return "solver failure"
            if rank < degree + 1 or singular[0] > self.max_condition * singular[-1]:
                return "ill-conditioned"
            if not np.isfinite(beta).all() or beta[0] <= 0:
                return "invalid baseline"
            converged = bool(np.max(np.abs(previous - beta)) <= self.robust.tolerance)
            if step and (converged or step == self.robust.max_iterations):
                return WindowFit(
                    float(beta[0]),
                    _effective(weights),
                    step,
                    converged,
                    tuple(map(int, np.flatnonzero(factors == 0))),
                    tuple(map(int, np.flatnonzero((factors > 0) & (factors < 1)))),
                    degree,
                    float(singular[0] / singular[-1]),
                )
            residual = y - design @ beta
            residual -= np.median(residual)
            mad = max(float(floor), float(np.median(np.abs(residual))))
            weights, factors = self.robust.weights(residual, mad, minimum)
            if np.count_nonzero(weights) < minimum:
                return "insufficient weighted support"
            previous = beta
            step += 1
