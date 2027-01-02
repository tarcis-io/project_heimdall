"""Bounded blind proposals with independent re-scoring on the original curve."""

from dataclasses import replace
from math import remainder

import numpy as np
from astropy.timeseries import BoxLeastSquares  # type: ignore[import-untyped]

from heimdall.core import (
    InvalidInput,
    TransitCandidate,
    WeakCalibration,
    WeakPeak,
    WeakSearch,
    WeakSearchConfig,
)

from .arrays import NumericalCurve
from .detection.templates import Vector
from .weak_depth import Innovations, innovations, local_depth


def _same(left: WeakPeak, right: WeakPeak) -> bool:
    a, b = left.candidate, right.candidate
    p = min(a.period_days, b.period_days)
    ratio = max(a.period_days, b.period_days) / p
    # Alternating events from a doubled period can mimic two planets
    # half a cycle apart. Reserve these for ephemeris review.
    phase_period = p / 2 if ratio < 1.01 else p
    return (
        abs(ratio - round(ratio)) < 0.01 * round(ratio)
        and abs(remainder(a.epoch_bjd_tdb - b.epoch_bjd_tdb, phase_period)) * 24
        < (left.hours + right.hours) / 2
    )


def _scan(
    x: Innovations, models: list[WeakPeak], cfg: WeakSearchConfig, mask: bool
) -> list[WeakPeak]:
    peers = tuple((m.candidate, m.hours) for m in models)
    residual = x.deficit.copy()
    keep = np.ones(len(x.time), dtype=bool)
    for peer in peers:
        profile = x.profile(peer)
        residual -= profile * peer[0].fractional_depth
        if mask:
            # Include ingress, egress and timing uncertainty outside the
            # fitted trapezoid. Score on independent retained cadences.
            keep &= x.profile((peer[0], 1.7 * peer[1])) == 0
    if keep.sum() < 12:
        return []
    t = x.time[keep]
    clean = replace(x, time=t, scale=x.scale[keep], deficit=x.deficit[keep])
    bls = BoxLeastSquares(t - t[0], -residual[keep], dy=x.scale[keep])
    periods = np.geomspace(1.0, 10.0, cfg.periods)
    widths = np.array([1.25, 2.0, 2.75, 3.75]) / 24
    grid = bls.power(periods, widths, objective="snr", oversample=5)
    ranks = np.argsort(-grid.power, kind="stable")
    seeds: list[float] = []
    out = []
    for i in ranks:
        p = periods[i]
        if any(abs(p / q - 1) * (t[-1] - t[0]) < 0.06 for q in seeds):
            continue
        seeds.append(p)
        # Refine every retained period, including the lower-ranked epoch aliases.
        step = periods[1] - 1.0
        fine = p * (1 + step * np.linspace(-1, 1, 9))
        fine = fine[(fine >= 1) & (fine <= 10)]
        fit = bls.power(fine, widths, objective="snr", oversample=12)
        j = int(np.argmax(fit.power))
        c = TransitCandidate(float(fine[j]), float(t[0] + fit.transit_time[j]), 0.001)
        h = float(fit.duration[j] * 24)
        result = local_depth(clean, (c, h)) if mask else local_depth(x, (c, h), peers)
        if result and 0 < result.depth < 0.2:
            candidate = replace(c, fractional_depth=result.depth)
            consistent = (
                result.distinct >= 3
                and result.positive * 3 >= 2 * result.events
                and result.dominance <= 0.55
                and result.leave_one_out >= 3
                and min(result.half_scores) > 0
                and result.scatter <= 2 * result.depth
            )
            out.append(
                WeakPeak(
                    candidate,
                    h,
                    result,
                    len(peers),
                    "mask" if mask else "model" if peers else "original",
                    "supported" if consistent else "support",
                )
            )
        if len(seeds) >= cfg.peaks:
            break
    return out


def screen_weak(search: WeakSearch, calibration: WeakCalibration) -> WeakSearch:
    """Calibrate the whole trajectory once. No production promotion path."""
    cfg = search.settings
    if cfg != calibration.settings:
        raise InvalidInput("Mismatched null search")
    selected: list[WeakPeak] = []
    rows = []
    for peak in sorted(search.peaks, key=lambda p: -p.fit.score):
        tail = calibration.tail(peak.fit.score, peak.iteration > 0)
        reason = (
            peak.reason if peak.reason in ("support", "competing") else "provisional"
        )
        if reason == "provisional" and tail <= cfg.alpha and peak.fit.score >= 5:
            if any(_same(peak, other) for other in selected):
                reason = "alias"
            elif len(selected) < cfg.rounds:
                selected.append(peak)
                reason = "review"
        rows.append(replace(peak, tail=tail, reason=reason))
    return replace(search, peaks=tuple(rows))


_DEFAULT = WeakSearchConfig()


def search_weak(
    curve: NumericalCurve,
    seconds: float,
    settings: WeakSearchConfig = _DEFAULT,
    calibration: WeakCalibration | None = None,
) -> WeakSearch:
    """Search one cadence family. Residuals exist only in scratch arrays."""
    x = innovations(curve, seconds, settings.whiten)
    peaks: list[WeakPeak] = []
    models: list[WeakPeak] = []
    while True:
        proposals = _scan(x, models, settings, False)
        if models:
            proposals += _scan(x, models, settings, True)
        # A new signal must have its own ephemeris before entering the
        # conditional null distribution. This veto never sees reference labels.
        proposals = [p for p in proposals if not any(_same(p, m) for m in models)]
        peaks.extend(proposals)
        strong = [
            p
            for p in proposals
            if p.reason == "supported" and p.fit.score >= settings.strong_score
        ]
        if not strong or len(models) + 1 == settings.rounds:
            break
        # A projected model can be unstable on the full series. Roll it back
        # unless it improves the original weighted residual sum of squares.
        before = x.deficit.copy()
        for m in models:
            before -= x.profile((m.candidate, m.hours)) * m.fit.depth

        # Compare competing harmonics on the same complete cadence set.
        # An alternating subset can have high local SNR but explain less flux.
        def residual(peak: WeakPeak, initial: Vector = before) -> Vector:
            return initial - x.profile((peak.candidate, peak.hours)) * peak.fit.depth

        best = min(strong, key=lambda peak: np.linalg.norm(residual(peak) / x.scale))
        after = residual(best)
        if np.linalg.norm(after / x.scale) >= np.linalg.norm(before / x.scale):
            break
        models.append(best)
    # A lower-ranked proposal in a strong round must recur after conditioning
    # on its winner. Preserve it as a diagnostic even when it does not recur.
    peaks = [
        replace(p, reason="competing")
        if p.iteration < len(models)
        and p != models[p.iteration]
        and p.reason == "supported"
        else p
        for p in peaks
    ]
    search = WeakSearch(settings, tuple(peaks), tuple(models))
    return screen_weak(search, calibration) if calibration else search
