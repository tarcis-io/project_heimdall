"""Development-only multiplicative corrections, never automatic release authority."""

from collections.abc import Mapping
from math import isfinite
from statistics import NormalDist, median
from typing import Protocol

from heimdall.core import InvalidInput, TimingCalibration


class EphemerisCalibrator(Protocol):
    def __call__(
        self, horizon: str, standardized: Mapping[str, float]
    ) -> TimingCalibration: ...


def fit_timing_scale(
    horizon: str, standardized: Mapping[str, float]
) -> TimingCalibration:
    """One signed error/sigma per independent development series and horizon."""
    if (
        not horizon
        or len(standardized) < 50
        or not all(isfinite(z) for z in standardized.values())
    ):
        raise InvalidInput("Need at least 50 independent finite development errors")
    # Only widen analytical uncertainties. Preserve bias in the evaluation scores.
    scale = max(
        1.0, median(map(abs, standardized.values())) / NormalDist().inv_cdf(0.75)
    )
    return TimingCalibration(horizon, frozenset(standardized), scale)


def timing_width(
    calibration: TimingCalibration,
    series: str,
    horizon: str,
    sigma_seconds: float,
    level: float,
) -> float:
    """Experimental two-sided half width in seconds for a disjoint evaluation series."""
    if (
        series in calibration.development_ids
        or calibration.horizon != horizon
        or not 0 < sigma_seconds < float("inf")
        or not 1 <= calibration.scale < float("inf")
        or level not in (0.68, 0.90, 0.95)
    ):
        raise InvalidInput("Invalid interval or development/evaluation overlap")
    return sigma_seconds * calibration.scale * NormalDist().inv_cdf((1 + level) / 2)
