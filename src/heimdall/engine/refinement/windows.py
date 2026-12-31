"""Predict complete and missing events, preserving segment boundaries."""

from math import ceil, floor

import numpy as np

from heimdall.core import (
    InvalidInput,
    RefinementConfig,
    TransitCandidate,
    TransitWindow,
)

from ..arrays import NumericalCurve


def predict_windows(
    curve: NumericalCurve,
    candidate: TransitCandidate,
    duration_hours: float,
    mask: float,
    settings: RefinementConfig,
) -> tuple[TransitWindow, ...]:
    t = curve.times
    d = duration_hours / 24
    p = candidate.period_days
    epoch = candidate.epoch_bjd_tdb
    if not 0 < d < p or mask not in settings.masks or len(t) < 2:
        raise InvalidInput("Invalid transit duration, mask or time span")
    first = ceil((float(t[0]) - epoch - d / 2) / p)
    last = floor((float(t[-1]) - epoch + d / 2) / p)
    if last - first + 1 > settings.max_windows:
        raise OverflowError("Transit window budget exceeded")
    cadence = float(np.median(np.diff(t)))
    gap = settings.max_gap_days or 5 * cadence
    edges = np.unique(
        [
            0,
            len(t),
            *(s.start for s in curve.segments),
            *(np.flatnonzero(np.diff(t) > gap) + 1),
        ]
    )
    cadences = {
        s.start: s.report.observation.cadence_seconds / 86400 for s in curve.segments
    }
    radius = min(p / 2, d * settings.radius_durations)
    windows = []
    for cycle in range(first, last + 1):
        center = epoch + cycle * p
        pos = int(t.searchsorted(center))
        k = int(edges.searchsorted(pos, side="right")) - 1
        k = min(k, len(edges) - 2)
        left, right = int(edges[k]), int(edges[k + 1])
        start = max(left, int(t.searchsorted(center - radius)))
        stop = min(right, int(t.searchsorted(center + radius)))
        # Limit the local region to this cycle even if masks would overlap.
        a = max(start, int(t.searchsorted(center - mask * d / 2)))
        b = min(stop, int(t.searchsorted(center + mask * d / 2, side="right")))
        n = int(np.count_nonzero(abs(t[start:stop] - center) <= d / 2))
        coverage = min(1.0, n * cadences.get(left, cadence) / d)
        reason = None
        if not n or center < t[left] or center > t[right - 1]:
            reason = "gap_or_edge"
        elif coverage < settings.min_coverage:
            reason = "partial"
        elif min(a - start, stop - b) < settings.min_side:
            reason = "side_support"
        windows.append(
            TransitWindow(cycle, center, start, stop, a, b, coverage, reason)
        )
    return tuple(windows)
