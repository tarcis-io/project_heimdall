"""Local weighted boxes with independent in-event and sideband diagnostics."""

from math import sqrt

import numpy as np

from heimdall.core import LocalNoise, RefinedBox, RefinementConfig, TransitCandidate

from ..arrays import NumericalCurve
from .baseline import LocalSeries, Vector


def box_weights(data: LocalSeries) -> Vector:
    flux = data.flux
    if data.errors is None:
        side_flux = flux[~data.masked]
        sigma = float(np.std(side_flux)) or max(
            float(np.std(flux)), np.finfo(float).eps
        )
        return np.full_like(flux, 1 / sigma**2)
    else:
        return 1 / data.errors**2


def fit_box(
    curve: NumericalCurve,
    data: LocalSeries,
    current: TransitCandidate,
    hours: float,
    step: int,
    settings: RefinementConfig,
) -> RefinedBox | None:
    """Shrink a symmetric timing grid around the current mid-observation event."""
    t = curve.times[data.indices]
    flux = data.flux
    p = current.period_days
    duration = hours / 24
    pivot = round(((t[0] + t[-1]) / 2 - current.epoch_bjd_tdb) / p)
    span = max(1, int(data.cycles[-1] - data.cycles[0]))
    weights = box_weights(data)
    best = None
    best_score = 0.0
    scale = duration * (0.2 / 2**step)
    # Prefer the current parameters on exact ties. Drift is bounded across
    # the complete span, including gaps, instead of accumulating per event.
    for drift in (0.0, -scale, scale):
        period = p + drift / span
        for shift in (0.0, -scale / 2, scale / 2):
            epoch = float(current.epoch_bjd_tdb + shift - pivot * drift / span)
            distance = abs(t - (epoch + period * data.cycles))
            for width in (duration, duration - scale, duration + scale):
                inside = distance <= width / 2
                outside = ~(inside | data.masked)
                if (
                    width >= period
                    or not outside.any()
                    or len(np.unique(data.cycles[inside])) < settings.min_events
                ):
                    continue
                wi, wo = weights[inside], weights[outside]
                reference = float(np.average(flux[outside], weights=wo))
                depth = reference - float(np.average(flux[inside], weights=wi))
                error = sqrt(1 / wi.sum() + 1 / wo.sum())
                if 32 * np.finfo(float).eps < depth <= 1 and depth / error > best_score:
                    best_score = depth / error
                    best = (
                        TransitCandidate(period, epoch, depth),
                        width,
                        error,
                        inside,
                        outside,
                        reference,
                    )
    if best is None:
        return None
    candidate, width, error, inside, outside, reference = best
    _, index = np.unique(data.cycles[inside], return_inverse=True)
    event_depths = reference - np.bincount(
        index, weights=weights[inside] * flux[inside]
    ) / np.bincount(index, weights=weights[inside])
    # Bin sideband residuals separately for each event and side. Work inward
    # from the outer edge and discard bins below 80% cadence support.
    offset = t[outside] - (
        candidate.epoch_bjd_tdb + candidate.period_days * data.cycles[outside]
    )
    _, side = np.unique(2 * data.cycles[outside] + (offset > 0), return_inverse=True)
    edges = np.zeros(side.max() + 1)
    np.maximum.at(edges, side, abs(offset))
    bins = np.floor((edges[side] - abs(offset)) / width).astype(np.int64)
    _, keys = np.unique(side * (bins.max() + 1) + bins, return_inverse=True)
    counts = np.bincount(keys)
    means = np.bincount(keys, weights=flux[outside]) / counts
    cadence = float(np.median(np.diff(t)))
    supported = means[counts * cadence >= 0.8 * width]
    noise = LocalNoise(
        int(inside.sum()),
        int(outside.sum()),
        float(flux[inside].std() * 1e6),
        float(flux[outside].std() * 1e6),
        tuple(map(float, event_depths)),
        float(event_depths.std() * 1e6),
        len(supported),
        float(supported.std(ddof=1) * 1e6) if len(supported) >= 5 else None,
    )
    return RefinedBox(candidate, width * 24, error, best_score, noise)
