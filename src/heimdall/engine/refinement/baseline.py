"""Reconstruct supported events directly from the original normalized samples."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    AnalysisConfig,
    Baseline,
    InvalidInput,
    RefinementPath,
    TransitWindow,
    TrendEstimate,
)

from ..arrays import NumericalCurve

type Vector = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LocalSeries:
    windows: tuple[TransitWindow, ...]
    indices: NDArray[np.int64]
    flux: Vector
    errors: Vector | None
    masked: NDArray[np.bool_]
    cycles: NDArray[np.int64]


def reconstruct(
    curve: NumericalCurve, windows: tuple[TransitWindow, ...], method: Baseline
) -> LocalSeries:
    """Use a pooled median or the line through the two sideband medians."""
    t, y, dy = curve.times, curve.fluxes, curve.uncertainties
    trend = np.ones_like(y)
    keep = np.zeros(len(t), bool)
    mask = np.zeros(len(t), bool)
    cycles = np.zeros(len(t), dtype=np.int64)
    fitted = []
    for w in windows:
        if w.reason:
            fitted.append(w)
            continue
        left = slice(w.start, w.mask_start)
        right = slice(w.mask_stop, w.stop)
        region = slice(w.start, w.stop)
        if method == Baseline.LINEAR:
            x0, x1 = np.median(t[left]), np.median(t[right])
            y0, y1 = np.median(y[left]), np.median(y[right])
            slope = float((y1 - y0) / (x1 - x0))
            level = float(y0 + slope * (w.center_bjd - x0))
        else:
            slope = 0.0
            level = float(np.median(np.r_[y[left], y[right]]))
        trend[region] = level + slope * (t[region] - w.center_bjd)
        if not np.all(np.isfinite(trend[region]) & (trend[region] > 0)):
            fitted.append(replace(w, reason="invalid_baseline"))
            continue
        mask[w.mask_start : w.mask_stop] = True
        keep[region] = True
        cycles[region] = w.cycle
        fitted.append(replace(w, intercept=level, slope_per_day=slope))
    return LocalSeries(
        tuple(fitted),
        np.flatnonzero(keep),
        y[keep] / trend[keep],
        None if dy is None else dy[keep] / trend[keep],
        mask[keep],
        cycles[keep],
    )


def reconstructed_curve(
    original: NumericalCurve, path: RefinementPath
) -> NumericalCurve:
    """Replay the final iteration's local trends without rerunning any estimator."""
    if original.detrending:
        raise InvalidInput("Replay requires the original normalized curve")
    step = path.steps[-1]
    t = original.times
    trend = np.ones_like(t)
    support = np.zeros(len(t), int)
    masked = np.zeros(len(t), bool)
    edges = {0}
    for w in step.windows:
        if w.intercept is None or w.slope_per_day is None:
            continue
        region = slice(w.start, w.stop)
        trend[region] = w.intercept + w.slope_per_day * (t[region] - w.center_bjd)
        support[region] = w.stop - w.start - (w.mask_stop - w.mask_start)
        masked[w.mask_start : w.mask_stop] = True
        edges.update((w.start, w.stop))
    config = AnalysisConfig(
        "candidate-local-baseline",
        "1.0.0",
        parameters=(
            ("baseline", path.baseline.value),
            ("mask", str(path.mask)),
            ("period_days", str(step.prediction.period_days)),
            ("epoch_bjd_tdb", str(step.prediction.epoch_bjd_tdb)),
            ("duration_hours", str(step.duration_hours)),
        ),
    )
    return original.remove_trend(
        TrendEstimate(
            config,
            tuple(map(float, trend)),
            tuple(map(int, support)),
            tuple(map(int, np.flatnonzero(masked))),
            tuple(map(int, np.flatnonzero(support == 0))),
            segment_starts=tuple(sorted(edges - {len(t)})),
        )
    )
