"""Learn conditional interval widths from an external, disjoint training sample."""

from math import ceil, isfinite, sqrt
from statistics import NormalDist

from heimdall.core import (
    CalibrationState,
    DepthCalibration,
    IntervalCoverage,
    InvalidInput,
)


def calibrate_depth(domain: str, residuals: tuple[float, ...]) -> DepthCalibration:
    """Input is signed depth error divided by the combined error, per injection."""
    if not domain or not all(map(isfinite, residuals)):
        raise InvalidInput("Expected a calibration domain and finite residuals")
    n = len(residuals)
    if n < 30:
        return DepthCalibration(domain, n, CalibrationState.INSUFFICIENT, ())
    ordered = sorted(map(abs, residuals))
    factors = tuple(ordered[ceil((n + 1) * level) - 1] for level in (0.68, 0.90, 0.95))
    return DepthCalibration(domain, n, CalibrationState.EXPERIMENTAL, factors)


def interval_coverage(hits: int, total: int) -> IntervalCoverage:
    """Two-sided 95% Wilson interval for a binomial proportion."""
    if not 0 <= hits <= total or total == 0:
        raise InvalidInput("Expected a nonempty binomial sample")
    z = NormalDist().inv_cdf(0.975)
    p = hits / total
    center = p + z * z / (2 * total)
    radius = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    scale = 1 + z * z / total
    return IntervalCoverage(
        hits,
        total,
        max(0.0, (center - radius) / scale),
        min(1.0, (center + radius) / scale),
    )
