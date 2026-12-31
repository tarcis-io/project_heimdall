"""Period grids constrained by observed baseline and trial durations."""

from math import ceil, isfinite, log

import numpy as np
from numpy.typing import NDArray

from heimdall.core import BLSConfig, GridSpacing, InvalidInput


def period_grid(
    settings: BLSConfig, baseline_days: float, minimum_hours: float | None = None
) -> NDArray[np.float64]:
    """Bound the accumulated timing drift at the shortest searched duration."""
    if not isfinite(baseline_days) or baseline_days <= 0:
        raise InvalidInput("Expected a positive finite baseline")
    duration = (
        settings.durations_hours[0] if minimum_hours is None else minimum_hours
    ) / 24
    if not isfinite(duration) or duration <= 0:
        raise InvalidInput("Invalid minimum duration")
    lower = max(settings.min_period_days, duration / settings.max_duty_cycle)
    upper = min(settings.max_period_days, baseline_days / (settings.min_events - 1))
    if lower >= upper:
        raise InvalidInput("Insufficient baseline for the requested period range")
    # The fast backend allocates phase bins at the shortest duration / oversample.
    if upper * settings.phase_oversample / duration > 1_000_000:
        raise InvalidInput("Phase grid too large")
    count = settings.grid_size
    if count is None:
        extent = (
            log(upper / lower)
            if settings.spacing == GridSpacing.LOG_PERIOD
            else upper / lower - 1
        )
        intervals = extent * baseline_days * settings.frequency_oversample / duration
        if intervals >= 1_000_000:
            raise InvalidInput("Period grid too large")
        count = max(3, ceil(intervals) + 1)
    if count > 1_000_000:
        raise InvalidInput("Period grid too large")
    if settings.spacing == GridSpacing.FREQUENCY:
        return np.asarray(1 / np.linspace(1 / lower, 1 / upper, count), dtype=float)
    if settings.spacing == GridSpacing.PERIOD:
        return np.linspace(lower, upper, count)
    return np.geomspace(lower, upper, count)
