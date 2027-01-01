"""Influence-based covariance and deterministic, within-event resampling."""

from typing import Any

import numpy as np

from heimdall.core import AssessmentConfig

from .fitting import _Problem
from .transit import Vector


def errors(
    p: _Problem, best: Any, settings: AssessmentConfig, cov: Vector
) -> dict[str, Vector]:
    """Return marginal standard errors in physical units for each estimator."""
    x = best.x
    derivative = np.column_stack(
        [(p.coordinates(x + h) - p.coordinates(x - h)) / 2e-6 for h in np.eye(5) * 1e-6]
    )
    influence = derivative @ np.linalg.pinv(best.jac)
    r = best.fun
    scores = influence * r
    variance = np.sum(scores**2, axis=1)
    n = settings.block_size
    # Bartlett HAC. Never correlate rows across a gap between transit windows.
    for lag in range(1, min(n, len(r))):
        same = p.group[lag:] == p.group[:-lag]
        variance += (
            2
            * (1 - lag / n)
            * np.sum(scores[:, lag:][:, same] * scores[:, :-lag][:, same], axis=1)
        )
    base = np.sqrt(np.diag(cov))
    result = {"covariance": base, "hac": np.sqrt(np.maximum(variance, 0))}
    draws = settings.bootstrap_draws
    if draws:
        rng = np.random.default_rng(settings.seed)
        blocks = np.zeros((draws, 5))
        events = []
        for i in range(len(p.cycles)):
            rows = np.flatnonzero(p.group == i)
            events.append(scores[:, rows].sum(axis=1))
            length = len(rows)
            size = min(n, max(1, length // 2))
            starts = rng.integers(length, size=(draws, (length + size - 1) // size, 1))
            indices = (starts + np.arange(size)).reshape(draws, -1)[:, :length] % length
            centered = r[rows] - np.mean(r[rows])
            blocks += centered[indices] @ influence[:, rows].T
        result["moving_block"] = blocks.std(axis=0)
        if len(events) >= 5:
            resampled = rng.integers(len(events), size=(draws, len(events)))
            result["event"] = np.asarray(events)[resampled].sum(axis=1).std(axis=0)
    # A conservative comparison estimate, still uncalibrated.
    result["envelope"] = np.maximum.reduce(list(result.values()))
    return result
