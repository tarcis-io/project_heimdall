"""Optional exposure-aware, local timing experiments. Never replace a detection."""

from dataclasses import dataclass, replace
from math import isfinite, remainder
from typing import ClassVar, Protocol

import numpy as np

from heimdall.core import (
    Alignment,
    EventTiming,
    InvalidInput,
    RecoveryConfig,
    RecoveryState,
    ReviewedCandidate,
    TimingAlternative,
    TimingRecovery,
    TimingReference,
    TransitCandidate,
)

from .arrays import NumericalCurve
from .ephemeris import fit_ephemeris
from .modeling.transit import Vector


def timing_alignment(
    candidate: TransitCandidate,
    reference: TimingReference,
    cycles: tuple[int, ...],
    *,
    future_cycles: int = 10,
) -> Alignment:
    """Use actual covered reference cycles. Signed shifts are in true durations."""
    if (
        not cycles
        or any(type(n) is not int for n in cycles)
        or tuple(sorted(set(cycles))) != cycles
        or type(future_cycles) is not int
        or future_cycles < 1
    ):
        raise InvalidInput("Expected increasing covered cycles and a positive horizon")
    p = reference.period_days
    d = reference.duration_hours / 24
    delta = candidate.period_days - p
    offset = remainder(candidate.epoch_bjd_tdb - reference.epoch_bjd_tdb, p)
    # Use the predicted transit nearest the middle observed event as the pivot.
    # Keep the cycle assignment fixed across the span to expose accumulated drift.
    pivot = round((cycles[0] + cycles[-1]) / 2)
    t = reference.epoch_bjd_tdb + pivot * p
    shift = remainder(candidate.epoch_bjd_tdb - t, candidate.period_days)
    residuals = (shift + (np.asarray(cycles, float) - pivot) * delta) / d
    ratio = candidate.period_days / p
    harmonic = next(
        (
            name
            for r, name in ((0.5, "half"), (2.0, "double"))
            if abs(ratio / r - 1) <= 0.01
        ),
        None,
    )
    return Alignment(
        delta * 86400,
        offset / d,
        shift / d,
        delta * (cycles[-1] - cycles[0]) / d,
        float(np.sqrt(np.mean(residuals**2))),
        float(np.max(abs(residuals))),
        (shift + (cycles[-1] + future_cycles - pivot) * delta) / d,
        harmonic,
        len(cycles),
    )


class TimingRecoveryStrategy(Protocol):
    @property
    def name(self) -> str: ...
    def fit(
        self,
        curve: NumericalCurve,
        source: ReviewedCandidate,
        ratio: float,
        settings: RecoveryConfig,
    ) -> TimingAlternative: ...


def _integral(x: Vector) -> Vector:
    """Primitive of a symmetric unit-height triangle supported on [-0.5, 0.5]."""
    y = np.clip(x, -0.5, 0.5)
    return np.asarray(y - y * abs(y))


def _center(
    cycle: int,
    t0: float,
    width: float,
    x: Vector,
    y: Vector,
    sigma: Vector,
    exposure: Vector,
    threshold: float,
) -> EventTiming:
    """Profile a free amplitude over trial shifts with fixed bilateral shoulders."""
    left, right = x < -1.6, x > 1.6
    near = abs(x) < 1.5
    event = EventTiming(
        cycle, t0, int(near.sum()), int(left.sum()), int(right.sum()), None
    )
    if (
        min(event.before, event.after, event.in_transit) < 2
        or np.any(exposure <= 0)
        or np.any(sigma <= 0)
    ):
        return replace(event, reason="incomplete_window")
    baseline = np.interp(
        x[near],
        [np.median(x[left]), np.median(x[right])],
        [np.median(y[left]), np.median(y[right])],
    )
    loss = (baseline - y[near]) / sigma[near]
    shifts = np.linspace(-1.0, 1.0, 81)
    h = exposure[near] / (2 * width * 86400)
    z = x[near] - shifts[:, None]
    templates = (_integral(z + h) - _integral(z - h)) / (2 * h * sigma[near])
    norms = np.linalg.norm(templates, axis=1)
    scores = templates @ loss / np.maximum(norms, 1e-12)
    j = int(np.argmax(scores))
    snr = float(scores[j])
    if not isfinite(snr) or snr < threshold or j in (0, len(scores) - 1):
        return replace(event, reason="weak_or_boundary")
    offset = float(shifts[j]) * width
    # Limited by grid resolution and formal template S/N. No calibration claim.
    error = width * 86400 * max(0.025, 1 / snr)
    return replace(event, observed=t0 + offset, sigma_seconds=error, snr=snr)


@dataclass(frozen=True, slots=True)
class LocalTimingFit:
    name: ClassVar[str] = "integrated_triangle_huber_v1"

    def fit(
        self,
        curve: NumericalCurve,
        source: ReviewedCandidate,
        ratio: float,
        settings: RecoveryConfig,
    ) -> TimingAlternative:
        e = source.original.evidence
        peak = e.group.members[0].peak
        box = peak.candidate
        period = box.period_days * ratio
        width = peak.duration_hours / 24
        t, y, errors = curve.times, curve.fluxes, curve.uncertainties
        start = round((float(t[0]) - box.epoch_bjd_tdb) / period)
        stop = round((float(t[-1]) - box.epoch_bjd_tdb) / period)
        if (
            errors is None
            or 6 * width >= period
            or stop - start + 1 > settings.max_cycles
        ):
            return TimingAlternative(ratio, RecoveryState.UNSUPPORTED, ())
        override = (
            e.profile.source.source.fit.config.exposure_seconds if e.profile else None
        )
        exposure = np.full(len(t), override or 0.0, dtype=float)
        segments = np.zeros(len(t), int)
        for i, seg in enumerate(curve.segments):
            exposure[seg.start : seg.stop] = (
                override or seg.report.observation.exposure_seconds
            )
            segments[seg.start : seg.stop] = i
        records = []
        for n in range(start, stop + 1):
            center = box.epoch_bjd_tdb + n * period
            lo, hi = np.searchsorted(t, [center - 3 * width, center + 3 * width])
            if hi > lo and segments[lo] != segments[hi - 1]:
                records.append(EventTiming(n, center, 0, 0, 0, "segment_boundary"))
                continue
            sl = slice(lo, hi)
            records.append(
                _center(
                    n,
                    center,
                    width,
                    (t[sl] - center) / width,
                    y[sl],
                    errors[sl],
                    exposure[sl],
                    settings.minimum_snr,
                )
            )
        valid = tuple(r for r in records if r.reason is None)
        if len(valid) < max(settings.minimum_events, (len(records) + 1) // 2):
            return TimingAlternative(ratio, RecoveryState.UNSUPPORTED, tuple(records))
        # Fit epoch and slope together at a weighted central pivot. The covariance
        # and leave-one-out residuals belong to this alternative only.
        ep, diag = fit_ephemeris(valid)
        epoch, _ = ep.predict(0)
        if (
            abs(ep.period_days / period - 1) > settings.max_period_fraction
            or abs(epoch - box.epoch_bjd_tdb) > width
            or diag.rms_seconds > settings.max_rms_durations * width * 86400
        ):
            return TimingAlternative(
                ratio, RecoveryState.UNSTABLE, tuple(records), ep, diag
            )
        improved = replace(box, epoch_bjd_tdb=epoch, period_days=ep.period_days)
        return TimingAlternative(
            ratio, RecoveryState.CONVERGED, tuple(records), ep, diag, improved
        )


_FIT = LocalTimingFit()
_SETTINGS = RecoveryConfig()


def recover_timing(
    curve: NumericalCurve,
    source: ReviewedCandidate,
    settings: RecoveryConfig = _SETTINGS,
    *,
    strategy: TimingRecoveryStrategy = _FIT,
) -> TimingRecovery:
    """Return separate fundamental, half and double period experiments."""
    if curve.detrending:
        raise InvalidInput("Expected original normalized photometry")
    return TimingRecovery(
        source,
        settings,
        strategy.name,
        strategy.fit(curve, source, 1.0, settings),
        tuple(strategy.fit(curve, source, r, settings) for r in (0.5, 2.0)),
    )
