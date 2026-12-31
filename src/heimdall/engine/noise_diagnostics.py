"""Describe alignment sensitivity and physical-time correlations."""

from bisect import bisect_right
from statistics import median, pstdev

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    AlignmentDiagnostics,
    DurationNoise,
    LagCorrelation,
    NoiseReliability,
)

type Vector = NDArray[np.float64]


def alignment(
    fractions: tuple[float, ...], values: tuple[DurationNoise, ...]
) -> AlignmentDiagnostics:
    precision = [d.precision_ppm for d in values if d.precision_ppm is not None]
    robust = [d.robust_ppm for d in values if d.robust_ppm is not None]
    # The weakest phase limits confidence even when the median is available.
    support = min(d.bins for d in values)
    warnings = []
    if len(precision) < len(values):
        warnings.append("missing_offsets")
        support = 0
    reliability = tuple(NoiseReliability)[bisect_right((5, 10, 20, 50), support)]
    if support < 20:
        warnings.append("limited_support")
    center = median(precision) if precision else None
    spread = pstdev(precision) if len(precision) > 1 else None
    if center is not None and spread is not None and spread > 0.2 * center:
        warnings.append("alignment_sensitive")
    return AlignmentDiagnostics(
        fractions,
        values,
        center,
        median(robust) if robust else None,
        min(precision, default=None),
        max(precision, default=None),
        spread,
        support,
        reliability,
        tuple(warnings),
    )


def correlation(
    seconds: Vector, flux: Vector, hours: float, tolerance: float
) -> LagCorrelation:
    """At most one nearest later partner per origin, preferring earlier ties."""
    lag = hours * 3600
    desired = seconds + lag
    right = seconds.searchsorted(desired)
    upper = np.minimum(right, len(seconds) - 1)
    lower = np.maximum(right - 1, 0)
    partner = np.where(
        abs(seconds[lower] - desired) <= abs(seconds[upper] - desired), lower, upper
    )
    keep = (partner > np.arange(len(seconds))) & (
        abs(seconds[partner] - desired) <= lag * tolerance + 1e-4
    )
    x, y = flux[keep], flux[partner[keep]]
    coefficient = None
    if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        coefficient = float(np.corrcoef(x, y)[0, 1])
    return LagCorrelation(hours, len(x), coefficient)
