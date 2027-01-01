"""Alternate coordinates and deterministic exploration of competing geometries."""

from math import sqrt
from typing import Any

import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]

from .fitting import _Problem
from .transit import Vector


def encode(x: Vector) -> Vector:
    v = x.copy()
    v[[2, 4]] = np.log(x[[2, 4]])
    v[3] = x[3] ** 2
    return v


def decode(v: Vector) -> Vector:
    x = v.copy()
    x[[2, 4]] = np.exp(v[[2, 4]])
    x[3] = sqrt(v[3])
    return x


def optimize(
    p: _Problem,
    x: Vector,
    *,
    transformed: bool = False,
    axis: tuple[float, float] | None = None,
) -> Any:
    def residual(v: Vector) -> Vector:
        z = decode(v) if transformed else v
        r = p.objective(z)
        if axis is not None:
            return np.append(r, (p.coordinates(z)[4] - axis[0]) / axis[1])
        return r

    transform = encode if transformed else np.copy
    result = least_squares(
        residual,
        transform(x),
        bounds=(transform(p.lower), transform(p.upper)),
        max_nfev=p.fit.config.max_evaluations,
    )
    result.strategy = "log_squared" if transformed else "duration"
    if transformed:
        result.x = decode(result.x)
        _, _, k, f, w = result.x
        # Put both Jacobians in the same coordinates for uncertainty propagation.
        result.jac *= np.array([1.0, 1.0, 1 / k, 2 * f, 1 / w])
    return result


def explore(p: _Problem) -> list[Any]:
    cfg = p.fit.config
    k = float(
        np.clip(
            sqrt(p.fit.candidate.fractional_depth / (1 - cfg.dilution)), 0.0002, 0.49
        )
    )
    seeds = [np.array([0.0, 0.0, k, f, 1.0]) for f in (0.15, 0.65, 0.92)]
    starts = [optimize(p, x) for x in seeds]
    good = [s for s in starts if s.success]
    best = min(good, key=lambda s: s.cost, default=None)
    if (
        best is None
        or best.x[3] > 0.8
        or best.x[3] < 0.1
        or any(s.cost - best.cost < 1 and abs(s.x[3] - best.x[3]) > 0.05 for s in good)
    ):
        # Screen the coarse grid before paying for additional nonlinear solves.
        for fractions in ((0.01, 0.45), (0.88, 0.95, 0.985)):
            grid = [
                np.array([0.0, 0.0, min(0.49, k * scale), f, width])
                for scale in (0.8, 1.5, 3.0)
                for f in fractions
                for width in (0.85, 1.0, min(1.15, p.upper[4]))
            ]
            start = min(grid, key=lambda x: np.linalg.norm(p.objective(x)))
            starts.append(optimize(p, start, transformed=True))
    return starts
