"""Adaptive scans in physical units with nuisance parameters reoptimized."""

from typing import Any

import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

from heimdall.core import ParameterInterval

from .fitting import _Problem
from .transit import Vector

LEVELS = ((0.68, 0.99445788), (0.90, 1.64485363), (0.95, 1.95996398))
type Scan = tuple[tuple[float, float | None], ...]


def scan(
    p: _Problem, best: Any, j: int, step: float, steps: int
) -> tuple[Scan, Vector]:
    center = float(p.coordinates(best.x)[j])
    offset = p.fit.candidate.epoch_bjd_tdb if j == 1 else 0.0
    points: dict[float, float | None] = {center + offset: 0.0}
    minimum = best.x
    lowest = 0.0

    def cost(x: Vector) -> float:
        r = p.objective(x)
        return float(r @ r - 2 * best.cost)

    def value(x: Vector) -> float:
        return float((p.coordinates(x)[j] - center) / step)

    # Scale the constraint to a typical local error, avoiding BJD subtraction.
    for sign in (-1, 1):
        x = best.x
        distance = 0.65
        for _ in range(steps):
            target = sign * distance
            trial = minimize(
                cost,
                x,
                method="SLSQP",
                bounds=list(zip(p.lower, p.upper, strict=True)),
                constraints={"type": "eq", "fun": lambda z, t=target: value(z) - t},
                options={"maxiter": p.fit.config.max_evaluations, "ftol": 1e-5},
            )
            key = center + offset + target * step
            if not trial.success or abs(value(trial.x) - target) > 0.001:
                points[key] = None
                break
            x = trial.x
            delta = float(trial.fun)
            points[key] = delta
            if delta < lowest - 0.001:
                minimum = x
                lowest = delta
            # Continue beyond the first crossing to look for disconnected support.
            distance += float(
                np.clip(0.65 / np.sqrt(max(0.05, delta)) * distance, 0.35, 2.5)
            )
    return tuple(sorted(points.items())), minimum


def regions(
    points: Scan, threshold: float
) -> tuple[tuple[float | None, float | None], ...]:
    """Interpolate crossings only between adjacent successful samples."""
    result = []
    left: float | None = None
    previous: float | None = None
    last = 0.0
    for value, delta in (*points, (0.0, None)):
        was = previous is not None and previous <= threshold
        inside = delta is not None and delta <= threshold
        if inside != was:
            edge = None
            if previous is not None and delta is not None:
                edge = last + (value - last) * (threshold - previous) / (
                    delta - previous
                )
            if inside:
                left = edge
            else:
                result.append((left, edge))
        previous, last = delta, value
    return tuple(result)


def intervals(
    center: float,
    domain: tuple[float, float],
    estimates: dict[str, float],
    points: Scan,
) -> tuple[ParameterInterval, ...]:
    low, high = domain
    output = []
    for level, z in LEVELS:
        ranges = {
            name: ((center - z * s, center + z * s),) for name, s in estimates.items()
        }
        methods: dict[str, tuple[tuple[float | None, float | None], ...]] = dict(ranges)
        if points:
            methods["profile"] = regions(points, z * z)
        for method, parts in methods.items():
            a, b = parts[0]
            useful = (
                len(parts) == 1
                and a is not None
                and b is not None
                and low < a < b < high
                and b - a < (high - low) / 2
            )
            output.append(ParameterInterval(method, level, parts, useful))
    return tuple(output)
