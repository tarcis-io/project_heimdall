"""Exact timestamp box diagnostics and optional local grid refinement."""

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

from heimdall.core import (
    BLSConfig,
    DetectionPeak,
    DetectionResult,
    Event,
    Evidence,
    TransitCandidate,
)

from ..arrays import NumericalCurve
from .bls import Vector


@dataclass(frozen=True)
class Samples:
    times: Vector
    flux: Vector
    weights: Vector
    cadence: float


def samples(curve: NumericalCurve, result: DetectionResult) -> Samples:
    keep = np.ones(len(curve.times), bool)
    keep[list(result.excluded_indices)] = False
    t = curve.times[keep] - result.reference_bjd
    errors = curve.uncertainties
    dy = errors[keep] if errors is not None else np.full_like(t, result.empirical_sigma)
    return Samples(t, curve.fluxes[keep], 1 / dy**2, float(np.median(np.diff(t))))


def evidence(data: Samples, peak: DetectionPeak, origin: float) -> Evidence:
    """Fit each event against a shared weighted out-of-box baseline."""
    t, y, w = data.times, data.flux, data.weights
    period = peak.candidate.period_days
    dt = t - (peak.candidate.epoch_bjd_tdb - origin)
    cycle = np.rint(dt / period)
    inside = abs(dt - period * cycle) < peak.duration_hours / 48
    outside = ~inside
    baseline = np.average(y[outside], weights=w[outside])
    variance = 1 / w[outside].sum()
    numbers, index, counts = np.unique(
        cycle[inside], return_inverse=True, return_counts=True
    )
    weight = np.bincount(index, weights=w[inside])
    signal = np.bincount(index, weights=w[inside] * (baseline - y[inside]))
    depth = signal / weight
    error = np.sqrt(variance + 1 / weight)
    total = weight.sum()
    # Keep the out-of-transit reference fixed when leaving one event out.
    # Sum both sides separately to avoid cancellation for a dominant event.
    remaining = (
        np.r_[0.0, np.cumsum(weight[:-1])] + np.r_[np.cumsum(weight[:0:-1])[::-1], 0.0]
    )
    without = (signal.sum() - signal) / np.sqrt(remaining * (1 + variance * remaining))
    events = tuple(
        Event(
            int(n),
            int(counts[i]),
            min(1.0, float(counts[i] * data.cadence * 24 / peak.duration_hours)),
            float(depth[i]),
            float(error[i]),
            float(depth[i] / error[i]),
            float(without[i]),
        )
        for i, n in enumerate(numbers)
    )
    contributions = np.maximum(signal, 0.0)
    positive = float(contributions.sum())
    return Evidence(
        events,
        float(np.mean(depth > 0)),
        float(contributions.max() / positive) if positive else 0.0,
        float(positive**2 / (contributions @ contributions)) if positive else 0.0,
        float(depth.std()),
        float(signal.sum() / sqrt(total * (1 + variance * total))),
    )


def refine(
    data: Samples, result: DetectionResult, peak: DetectionPeak, settings: BLSConfig
) -> DetectionPeak:
    """Compare the original and neighboring boxes under one exact weighted objective."""
    t, y, w = data.times, data.flux, data.weights
    p = peak.candidate.period_days
    epoch = peak.candidate.epoch_bjd_tdb - result.reference_bjd
    grid = result.periodogram.periods_days
    lo, hi = grid[max(0, peak.index - 1)], grid[min(len(grid) - 1, peak.index + 1)]
    best = peak
    best_score = evidence(data, peak, result.reference_bjd).snr
    center = epoch + round((t[-1] / 2 - epoch) / p) * p
    for period in np.unique(np.r_[np.linspace(lo, p, 3), np.linspace(p, hi, 3)]):
        for shift in (-0.2, -0.1, 0.0, 0.1, 0.2):
            start = (
                result.reference_bjd
                + ((center + shift * peak.duration_hours / 24) % period)
            ) - result.reference_bjd
            cycles = np.rint((t - start) / period)
            residual = abs(t - start - period * cycles)
            for hours in (
                peak.duration_hours * 0.8,
                peak.duration_hours,
                peak.duration_hours * 1.2,
            ):
                if not result.durations_hours[0] <= hours <= min(
                    result.durations_hours[-1], period * 24 * settings.max_duty_cycle
                ) or (
                    result.duration_ranges
                    and not any(a <= hours <= b for a, b in result.duration_ranges)
                ):
                    continue
                inside = residual < hours / 48
                count = len(np.unique(cycles[inside]))
                if count < settings.min_events or inside.all():
                    continue
                wi, wo = w[inside], w[~inside]
                depth = float(
                    np.average(y[~inside], weights=wo)
                    - np.average(y[inside], weights=wi)
                )
                error = sqrt(1 / wi.sum() + 1 / wo.sum())
                if 0 < depth <= 1 and depth / error > best_score + 1e-9:
                    best_score = depth / error
                    candidate = TransitCandidate(
                        float(period), result.reference_bjd + float(start), depth
                    )
                    best = replace(
                        peak,
                        candidate=candidate,
                        duration_hours=hours,
                        depth_error=error,
                        snr=best_score,
                        event_count=count,
                        in_transit_samples=int(inside.sum()),
                        harmonic_of_primary=None,
                    )
    return best
