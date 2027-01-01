"""Robust, cycle-centered ephemerides and observed-minus-calculated diagnostics."""

from math import isfinite
from typing import Protocol

import numpy as np

from heimdall.core import (
    EventTiming,
    InvalidInput,
    LinearEphemeris,
    TimingDiagnostics,
    TimingResidual,
)

from ..modeling.transit import Vector


class EphemerisEstimator(Protocol):
    def __call__(
        self, events: tuple[EventTiming, ...]
    ) -> tuple[LinearEphemeris, TimingDiagnostics]: ...


def _fit(x: Vector, y: Vector, sigma: Vector) -> tuple[Vector, Vector, Vector]:
    design = np.column_stack((np.ones(len(x)), x))
    updated = np.ones(len(x))
    # Huber reweighting retains each event and its influence for audit.
    for _ in range(12):
        fractions = updated
        weighted = design.T * (fractions / sigma**2)
        cov = np.linalg.inv(weighted @ design)
        beta = cov @ weighted @ y
        z = abs(y - design @ beta) / sigma
        updated = 1.5 / np.maximum(z, 1.5)
        if np.max(abs(updated - fractions)) < 1e-7:
            break
    return beta, cov, fractions


def fit_ephemeris(
    events: tuple[EventTiming, ...],
) -> tuple[LinearEphemeris, TimingDiagnostics]:
    """Use accepted events only. All supplied cycle numbers must be unique and ordered."""
    if len(events) < 3 or any(
        type(e.cycle) is not int
        or e.reason is not None
        or e.observed is None
        or not isfinite(e.observed)
        or not isfinite(e.predicted)
        or e.sigma_seconds is None
        or not 0 < e.sigma_seconds < float("inf")
        or not 0 <= (e.bootstrap_seconds or 0) < float("inf")
        for e in events
    ):
        raise InvalidInput("Need three valid measured centers and errors")
    n = np.array([e.cycle for e in events], float)
    t = np.array([e.observed for e in events], float)
    prior = np.array([e.predicted for e in events], float)
    if (
        np.any(np.diff(n) <= 0)
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(prior) <= 0)
    ):
        raise InvalidInput("Nonmonotone or duplicate timing sequence")
    sigma = np.array(
        [max(float(e.sigma_seconds or 0), e.bootstrap_seconds or 0) for e in events]
    )
    pivot = round(float(np.average(n, weights=1 / sigma**2)))
    x = n - pivot
    # Fit O-C in seconds to avoid loss of precision at large absolute BJD.
    period = float((prior[-1] - prior[0]) / (n[-1] - n[0]))
    reference = float(prior[0] - period * x[0])
    if (
        np.max(abs(prior - (reference + period * x))) > 1e-7
        or np.max(abs(t - prior)) >= period / 2
    ):
        raise InvalidInput("Inconsistent reference ephemeris or cycle assignment")
    y = (t - prior) * 86400
    beta, cov, weights = _fit(x, y, sigma)
    residual = y - beta[0] - x * beta[1]
    chi = float(np.sum((residual / sigma) ** 2) / (len(x) - 2))
    cov *= max(1.0, chi)
    fit = LinearEphemeris(
        pivot,
        reference + float(beta[0]) / 86400,
        period + float(beta[1]) / 86400,
        (float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])),
    )
    details = []
    outliers = []
    for j, e in enumerate(events):
        hold = z = None
        if len(x) > 3:
            mask = np.arange(len(x)) != j
            b, c, _ = _fit(x[mask], y[mask], sigma[mask])
            row = np.array([1, x[j]])
            hold = float(y[j] - row @ b)
            z = float(hold / np.sqrt(sigma[j] ** 2 + row @ c @ row))
        if abs(residual[j] / sigma[j]) > 3 or abs(z or 0) > 3:
            outliers.append(e.cycle)
        details.append(
            TimingResidual(e.cycle, float(residual[j]), float(weights[j]), hold, z)
        )
    return fit, TimingDiagnostics(
        tuple(details),
        float(np.sqrt(np.mean(residual**2))),
        chi,
        float(beta[1]),
        tuple(outliers),
    )
