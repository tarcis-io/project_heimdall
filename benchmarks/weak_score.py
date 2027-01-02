"""Injection scoring and on/off attribution outside the blind search boundary."""

from dataclasses import replace

import numpy as np

from heimdall.core import TransitCandidate, WeakCalibration, WeakSearch
from heimdall.engine import fit_transit, innovations, local_depth, search_weak

from .multisignal_data import Job
from .multisignal_trials import match
from .physical import CONFIG
from .physical_injections import Vector, strip_flux
from .posterior import Row
from .weak_data import REPLAY, Sample


def transfer(s: Sample, result: WeakSearch, cal: WeakCalibration) -> Row:
    assert s.profile is not None and s.original is not None
    ref = s.refs[-1]
    box = TransitCandidate(ref.period_days, ref.epoch_bjd_tdb, 0.001)
    dt = s.curve.times - ref.epoch_bjd_tdb
    distance = (
        abs(dt - ref.period_days * np.rint(dt / ref.period_days))
        * 24
        / ref.duration_hours
    )
    center = distance <= 0.25
    shoulder = (distance >= 0.8) & (distance <= 1.6)

    def depth(y: Vector) -> float:
        return float(1 - y[center].mean() / np.median(y[shoulder]))

    raw = s.original
    off = raw / s.profile
    control = s.curve.with_fluxes(tuple(off / np.median(off)))
    other = search_weak(control, s.seconds, calibration=cal)
    on_x = innovations(s.curve, s.seconds)
    off_x = innovations(control, s.seconds)
    on = 1 - on_x.deficit
    baseline = 1 - off_x.deficit
    target = depth(s.profile)
    out: Row = dict(
        target=target,
        raw=(depth(raw) - depth(off)) / target,
        normalization=(depth(s.curve.fluxes) - depth(control.fluxes)) / target,
        detrending=(depth(on) - depth(baseline)) / target,
        original=depth(on) / target,
        control_reviews=len(other.review),
    )

    # First removal only. A missed primary is an unavailable comparison.
    def primary(r: WeakSearch) -> bool:
        return bool(r.models and match([r.models[0].candidate], s.refs[:1]))

    out["on_primary"] = primary(result)
    out["off_primary"] = primary(other)
    if not primary(result):
        return out
    m = result.models[0]
    peer = (m.candidate, m.hours)
    col = on_x.profile(peer)
    correction = m.fit.depth * col
    residual = on + correction
    before = depth(on) - depth(baseline)
    masked = on_x.profile((peer[0], peer[1] * 1.7)) > 0
    out.update(total=depth(residual) / target, lost=float(masked[center].mean()))
    retained = center & ~masked
    sides = shoulder & ~masked
    if retained.any() and sides.any():
        remaining = float(1 - on[retained].mean() / np.median(on[sides]))
        out["masked"] = remaining / float(1 - s.profile[retained].mean())
    # Hold the on-curve continuum and decision fixed in the paired control.
    fixed_baseline = on / s.profile
    out["fixed_trend"] = (depth(on) - depth(fixed_baseline)) / target
    if before > 0:
        out["fixed"] = (depth(residual) - depth(baseline + correction)) / before
        if primary(other):
            m0 = other.models[0]
            refitted = baseline + m0.fit.depth * off_x.profile((m0.candidate, m0.hours))
            out["blind"] = (depth(residual) - depth(refitted)) / before
    fit = local_depth(on_x, (box, ref.duration_hours), (peer,), bootstrap=512)
    if fit:
        # Compare both estimators to the same central depth on this cadence grid.
        response = on_x.profile((box, ref.duration_hours))[center].mean()
        out.update(
            joint=float(response * fit.depth / target),
            covered=bool(
                fit.interval[0] * response <= target <= fit.interval[1] * response
            ),
            bias_ppm=float((response * fit.depth - target) * 1e6),
        )
    recovered = match([p.candidate for p in result.review], s.refs)
    for j, k in recovered.items():
        if k == 1:
            p = result.review[j]
            # The matched candidate initializes the physical fit. Reference
            # timing is used only to compare integrated depths on identical rows.
            fit_curve = s.curve.with_fluxes(tuple(s.curve.fluxes + correction))
            physical = fit_transit(
                fit_curve,
                p.candidate,
                p.hours,
                replace(CONFIG, exposure_seconds=s.seconds, profile=False),
            )
            out["physical_status"] = physical.status
            if physical.solution:
                orbit = physical.solution.orbit
                predicted = strip_flux(
                    orbit,
                    s.curve.times - orbit.epoch_bjd_tdb,
                    s.seconds,
                    CONFIG.limb,
                    0,
                )
                out["physical"] = depth(predicted) / target
            out["blind_depth"] = float(
                p.fit.depth
                * on_x.profile((p.candidate, p.hours))[center].mean()
                / target
            )
    return out


def evaluate(
    job: Job, s: Sample, result: WeakSearch, cal: WeakCalibration | None
) -> Row:
    assert cal is not None
    kind, i = job
    paired = match([p.candidate for p in result.review], s.refs)
    hits = sorted(paired.values())
    row: Row = dict(
        truth=len(s.refs),
        hits=hits,
        reviews=len(result.review),
        branches=[p.branch for p in result.review],
        unsupported=sum(
            p.fit.distinct < 3
            or p.reason != "supported"
            or p.fit.score < result.settings.strong_score
            for p in result.models
        ),
    )
    if kind == "transfer":
        row["transfer"] = transfer(s, result, cal)
    if kind == "replay":
        row["baseline"] = REPLAY[i]["after"]
        row["cohort"] = REPLAY[i]["kind"]
        row["shallow"] = "shallow" in REPLAY[i]["tags"]
    if kind in ("single", "secondary", "tertiary", "transfer", "injection"):
        ref = s.refs[-1]
        assert s.profile is not None
        row.update(
            depth_ppm=float(1 - s.profile.min()) * 1e6,
            duration=ref.duration_hours,
            events=int(
                np.rint((s.curve.times[-1] - s.curve.times[0]) / ref.period_days)
            ),
            snr=float(
                np.linalg.norm(1 - s.profile)
                / max(1e-12, np.median(abs(np.diff(s.curve.fluxes))) * 1.0484)
            ),
        )
    return row
