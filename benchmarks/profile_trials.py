"""Offline event-balanced depth recovery and paired evidence checks."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import fmean
from time import perf_counter

import numpy as np

from heimdall.core import (
    CircularTransit,
    FoldedTransit,
    ProfileState,
    StrategyConfig,
    UmbrellaConfig,
)
from heimdall.engine import (
    NumericalCurve,
    assess_transit,
    characterize_transit,
    infer_strategy,
    profile_transit,
    refine_ephemeris,
)

from .physical_injections import inputs, strip_flux
from .posterior import FAST, Row
from .recovery import ROOT
from .strategy_trials import STANDARD
from .umbrella_validation import SCREEN, injection, observation

PIN = ROOT / "v13"
PLAN = json.loads((PIN / "plan.json").read_text())
JOBS = [
    (key, i) for key in ("synthetic", "archive", "injections") for i in range(PLAN[key])
] + [("posterior", i) for i in PLAN["posterior_cases"]]


def truth_depth(
    curve: NumericalCurve, truth: CircularTransit, exposure: float, dilution: float
) -> float | None:
    from .physical import CONFIG

    t = curve.times - truth.epoch_bjd_tdb
    c = np.rint(t / truth.period_days)
    use = abs(t - c * truth.period_days) <= truth.duration_hours / 96
    if not use.any():
        return None
    flux = strip_flux(truth, t[use], exposure, CONFIG.limb, dilution)
    cycles = c[use]
    return 1e6 * fmean(float((1 - flux[cycles == k]).mean()) for k in np.unique(cycles))


def measure(p: FoldedTransit) -> Row:
    return dict(
        origin=p.origin,
        depth=p.depth.deficit_ppm,
        sem=p.depth.standard_error_ppm,
        state=p.depth.state,
        alignment=p.alignment_state,
        events=p.depth.events,
        excluded=dict(Counter(e.exclusion for e in p.events if e.exclusion)),
        supported_bins=sum(b.estimate.deficit_ppm is not None for b in p.bins),
        withheld=all(
            v.state != ProfileState.CALIBRATED
            and (v.deficit_ppm is not None or v.standard_error_ppm is None)
            for v in (p.depth, *(b.estimate for b in p.bins))
        ),
    )


def trial(job: tuple[str, int]) -> Row:
    kind, i = job
    truth: CircularTransit | None
    if kind == "synthetic":
        curve, box, truth, cfg = inputs(24000 + i)
        a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
        name = "TESS-like" if i % 2 else "Kepler-like"
        group = ("shallow", "resolved", "grazing")[(i // 8) % 3]
    elif kind == "injections":
        name, curve, a, truth = injection(976 + i)
        group = "raw_injection"
    else:
        index = i if kind == "posterior" else 756 + i
        name, group, curve, a, truth, model = observation(
            index, STANDARD if index in (7, 306) else SCREEN
        )
        if kind == "archive":
            group = {
                5: "binary",
                9: "binary",
                17: "unmodified",
                18: "known_signal",
            }.get(i, group)
    plain = characterize_transit(a, (0, 10))
    base = profile_transit(curve, plain)
    inference = None
    if kind == "posterior":
        inference = infer_strategy(
            curve,
            a,
            StrategyConfig(
                windows=UmbrellaConfig(model, centers=(0.2, 1.1, 5.0), bandwidth=1.1)
            ),
        )
    source = characterize_transit(a, (0, 10), inference=inference)
    timing = refine_ephemeris(curve, source)
    start = perf_counter()
    profile = profile_transit(curve, source, timing=timing)
    elapsed = perf_counter() - start
    reference = None
    if truth and kind != "posterior":
        exposure = (
            a.fit.config.exposure_seconds
            or curve.segments[0].report.observation.exposure_seconds
        )
        reference = truth_depth(curve, truth, exposure, a.fit.config.dilution)
    return dict(
        kind=kind,
        index=i,
        name=name,
        group=group,
        sparse=kind == "synthetic" and bool(i & 4),
        red=kind == "synthetic" and bool(i & 2),
        reference=reference,
        fit=a.fit.status,
        geometry=a.geometry.state if a.geometry else None,
        timing=timing.state,
        posterior=source.posterior_state,
        primary=measure(profile.primary),
        refined=measure(profile.refined) if profile.refined else None,
        invariant=profile.primary == base.primary,
        retained=profile.timing is timing
        and profile.source.inference is inference
        and profile.source.source is a,
        comparisons=len(profile.comparisons),
        seconds=round(elapsed, 7),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(trial, JOBS):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
