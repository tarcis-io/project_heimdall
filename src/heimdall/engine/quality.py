"""Mission-specific cadence selection without interpolation or flux scaling."""

from itertools import pairwise
from math import isfinite
from statistics import median

from heimdall.core import (
    Cadence,
    InvalidInput,
    Mission,
    ObservationSegment,
    QualityReport,
    RawObservation,
    Rejection,
)

# Lightkurve default bit selections, frozen for benchmark v1.
_MASKS = {Mission.TESS: 17087, Mission.KEPLER: 1130799}
_SECONDS_PER_DAY = 86400


def _reject(row: Cadence, mask: int) -> Rejection | None:
    if not isfinite(row.time_bjd_tdb):
        return Rejection.TIME
    if not isfinite(row.flux):
        return Rejection.FLUX
    if row.error is not None and (not isfinite(row.error) or row.error <= 0):
        return Rejection.ERROR
    if row.quality < 0 or row.quality & mask:
        return Rejection.QUALITY
    return None


def preprocess(
    observation: RawObservation,
    *,
    quality_mask: int | None = None,
    gap_factor: float = 5.0,
) -> QualityReport:
    """Keep the first usable row per timestamp. Split at gaps over the threshold."""
    mask = _MASKS[observation.target.mission] if quality_mask is None else quality_mask
    if type(mask) is not int or not 0 <= mask < 2**64:
        raise InvalidInput("Expected an unsigned 64-bit quality mask")
    if not isfinite(gap_factor) or gap_factor <= 1:
        raise InvalidInput("Gap factor must be finite and greater than one")
    reasons = []
    by_time: dict[float, int] = {}
    for i, row in enumerate(observation.rows):
        reason = _reject(row, mask)
        if reason is None:
            if row.time_bjd_tdb in by_time:
                reason = Rejection.DUPLICATE
            else:
                by_time[row.time_bjd_tdb] = i
        reasons.append(reason)

    times = sorted(by_time)
    cadence = observation.cadence_seconds / _SECONDS_PER_DAY
    groups: list[list[int]] = []
    gaps = []
    for i, time in enumerate(times):
        if i == 0:
            groups.append([])
        elif time - times[i - 1] > gap_factor * cadence:
            gaps.append(time - times[i - 1])
            groups.append([])
        groups[-1].append(by_time[time])

    # Union of nominal cadence windows, including the final sample.
    intervals = [b - a for a, b in pairwise(times)]
    return QualityReport(
        observation=observation,
        quality_mask=mask,
        gap_factor=gap_factor,
        rejections=tuple(reasons),
        segments=tuple(ObservationSegment(tuple(indices)) for indices in groups),
        gaps_days=tuple(gaps),
        baseline_days=times[-1] - times[0] if times else 0.0,
        coverage_days=cadence + sum(min(dt, cadence) for dt in intervals)
        if times
        else 0.0,
        median_cadence_seconds=median(intervals) * _SECONDS_PER_DAY
        if intervals
        else None,
    )
