"""Paired injection measurements. The blind detector never receives this module's truth."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from heimdall.engine import NumericalCurve

from .detection import Truth
from .noise_aware import Vector


@dataclass(frozen=True)
class Observability:
    samples: int
    events: int
    effective_events: float
    white_snr: float | None
    duration_snr: float | None


def observability(
    control: NumericalCurve,
    loss: Vector,
    truth: Truth,
    cadence_seconds: float,
    precision_ppm: float | None,
    excluded: tuple[int, ...] = (),
) -> Observability:
    """Count partial events by sampled box area. Use only control uncertainties."""
    keep = np.ones(len(control.times), dtype=bool)
    keep[list(excluded)] = False
    inside = keep & (loss > 0)
    cycle = np.rint((control.times[inside] - truth.midpoint_jd) / truth.period_days)
    numbers, index = np.unique(cycle, return_inverse=True)
    depth = truth.depth_percent / 100
    exposure = np.bincount(index, weights=loss[inside] / depth)
    effective = float(
        np.minimum(
            1.0, exposure * cadence_seconds / (truth.duration_hours * 3600)
        ).sum()
    )
    errors = control.uncertainties
    white = None
    if errors is not None and keep.any():
        # Project out an unknown constant baseline.
        w = 1 / errors[keep] ** 2
        centered = loss[keep] - np.average(loss[keep], weights=w)
        white = sqrt(float(w @ (centered**2)))
    duration = depth * 1e6 * sqrt(effective) / precision_ppm if precision_ppm else None
    return Observability(int(inside.sum()), len(numbers), effective, white, duration)


def retention(
    before: NumericalCurve,
    after: NumericalCurve,
    loss: Vector,
    excluded: tuple[int, ...] = (),
) -> float | None:
    if not np.array_equal(before.times, after.times):
        raise ValueError("Injection changed sample alignment")
    inside = loss > 0
    inside[list(excluded)] = False
    if not inside.any():
        return None
    return float(
        (1 - after.fluxes[inside] / before.fluxes[inside]).sum() / loss[inside].sum()
    )
