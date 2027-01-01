"""Paired adaptive and Phase 13 folds. Keep simulated truth outside the estimators."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np

from heimdall.core import (
    AdaptiveProfileConfig,
    CircularTransit,
    EventWeighting,
    ExposureMode,
    FitStatus,
    LightCurve,
    PhysicalFit,
    ProfileBaseline,
    ProfileWindow,
    StrategyConfig,
    TransitAssessment,
    TransitCandidate,
    UmbrellaConfig,
)
from heimdall.engine import (
    NumericalCurve,
    adaptive_profile,
    assess_transit,
    characterize_transit,
    infer_strategy,
    profile_transit,
    refine_ephemeris,
)

from .physical import CONFIG
from .physical_injections import inputs, strip_flux
from .posterior import FAST, Row
from .profile_trials import truth_depth
from .recovery import ROOT
from .strategy_trials import STANDARD
from .umbrella_validation import SCREEN, injection, observation

PIN = ROOT / "v13_1"
PLAN = json.loads((PIN / "plan.json").read_text())
JOBS = [
    (kind, i)
    for kind in ("replay", "archive", "injections", "development", "evaluation", "null")
    for i in range(PLAN[kind])
] + [("posterior", i) for i in PLAN["posterior_cases"]]


def controlled(
    kind: str, i: int
) -> tuple[NumericalCurve, TransitAssessment, CircularTransit]:
    # A balanced 3 x 2 x 2 x 2 factorial design. Keep cadence and exposure separate.
    seed = {"development": 1310000, "evaluation": 1320000, "null": 1330000}[kind] + i
    rng = np.random.default_rng(seed)
    cadence = (120.0, 1800.0)[i // 3 % 2]
    exposure = (30.0, 110.0)[i // 6 % 2]
    k, b = ((0.08, 0.45), (0.02, 0.25), (0.08, 1.01))[i % 3]
    truth = CircularTransit(
        3.071, 2457001.0 + rng.random() * cadence / 86400, k, b, 9.0
    )
    cfg = replace(CONFIG, exposure_seconds=exposure, samples=3, profile=False)
    t = np.arange(2457000.0, 2457018.0, cadence / 86400)
    noise = rng.normal(0, 0.0002, len(t))
    if i // 12 % 2:
        noise = np.convolve(noise, [0.5] * 4, mode="same")
    flux = 1.0 + noise + 0.0001 * np.sin((t - 2457000.0) * 2)
    if kind != "null":
        flux *= strip_flux(truth, t - truth.epoch_bjd_tdb, exposure, cfg.limb, 0)
    curve = NumericalCurve(LightCurve(tuple(t), tuple(flux), (0.0002,) * len(t)))
    box = TransitCandidate(3.0712, truth.epoch_bjd_tdb - 0.002, k * k)
    if kind == "null":
        a = TransitAssessment(
            PhysicalFit(
                box, truth.duration_hours, cfg, "fixed-null", FitStatus.NO_DIP, 0, 0
            ),
            FAST,
            (),
        )
    else:
        a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    return curve, a, truth


def overlap_truth(
    curve: NumericalCurve, orbit: CircularTransit, seconds: float, dilution: float
) -> float | None:
    """Independent noiseless target for the overlap-weighted central deficit."""
    t = curve.times - orbit.epoch_bjd_tdb
    cycles = np.rint(t / orbit.period_days)
    distance = abs(t - cycles * orbit.period_days)
    radius = orbit.duration_hours / 96
    half = seconds / 172800
    # Two intervals intersect by the lesser of the shorter interval length
    # and the sum of their radii minus the distance between their centers.
    span = np.minimum(2 * min(radius, half), radius + half - distance)
    keep = span > 0
    if not keep.any():
        return None
    loss = 1 - strip_flux(orbit, t[keep], seconds, CONFIG.limb, dilution)
    _, groups = np.unique(cycles[keep], return_inverse=True)
    sums = np.bincount(groups, weights=loss * span[keep])
    return float(1e6 * np.mean(sums / np.bincount(groups, weights=span[keep])))


def trial(job: tuple[str, int]) -> Row:
    kind, i = job
    truth: CircularTransit | None
    posterior = None
    if kind == "replay":
        curve, box, truth, cfg = inputs(24000 + i)
        a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
        group = ("shallow", "resolved", "grazing")[(i // 8) % 3]
        long, red = not i % 2, bool(i & 2)
    elif kind in ("development", "evaluation", "null"):
        curve, a, truth = controlled(kind, i)
        group = ("resolved", "shallow", "grazing")[i % 3]
        long, red = bool(i // 3 % 2), bool(i // 12 % 2)
    else:
        if kind == "injections":
            group, curve, a, truth = injection(976 + i)
        else:
            index = i if kind == "posterior" else 756 + i
            group, _, curve, a, truth, model = observation(
                index, STANDARD if index in (7, 306) else SCREEN
            )
            if kind == "posterior":
                posterior = infer_strategy(
                    curve,
                    a,
                    StrategyConfig(
                        windows=UmbrellaConfig(
                            model, centers=(0.2, 1.1, 5.0), bandwidth=1.1
                        )
                    ),
                )
        long, red = False, False
    source = characterize_transit(a, (0, 10), inference=posterior)
    timing = refine_ephemeris(curve, source)
    p = profile_transit(curve, source, timing=timing)
    cfg13 = AdaptiveProfileConfig(draws=128, seed=13100 + i)
    start = perf_counter()
    q = adaptive_profile(curve, p, cfg13)
    elapsed = perf_counter() - start
    depth = matched = None
    if truth and kind not in ("null", "posterior"):
        exposure = (
            a.fit.config.exposure_seconds
            or curve.segments[0].report.observation.exposure_seconds
        )
        depth = truth_depth(curve, truth, exposure, a.fit.config.dilution)
        matched = overlap_truth(curve, truth, exposure, a.fit.config.dilution)
    center_only = None
    if kind == "injections":
        center_only = adaptive_profile(
            curve, p, replace(cfg13, exposure=ExposureMode.CENTER)
        )
    variants = {}
    if kind == "development":
        for key, option in {
            "cadence3": replace(cfg13, window=ProfileWindow.CADENCE, shoulder_target=3),
            "count5": replace(cfg13, shoulder_target=5),
            "fixed": replace(cfg13, window=ProfileWindow.FIXED),
            "linear": replace(cfg13, baseline=ProfileBaseline.LINEAR),
            "constant": replace(cfg13, baseline=ProfileBaseline.CONSTANT),
            "center": replace(cfg13, exposure=ExposureMode.CENTER),
            **{
                mode.value: replace(cfg13, aggregation=mode)
                for mode in EventWeighting
                if mode != EventWeighting.MEAN
            },
        }.items():
            variants[key] = adaptive_profile(curve, p, option).depth_ppm
    independent = True
    if posterior:
        plain = adaptive_profile(
            curve, profile_transit(curve, characterize_transit(a)), cfg13
        )
        independent = (
            plain.events == q.events
            and plain.intervals == q.intervals
            and plain.depth_ppm == q.depth_ppm
        )
    return dict(
        kind=kind,
        index=i,
        group=group,
        long=long,
        red=red,
        truth=depth,
        overlap_truth=matched,
        center_only=center_only.depth_ppm if center_only else None,
        center_sem=center_only.sem_ppm if center_only else None,
        reference=p.primary.depth.deficit_ppm,
        reference_sem=p.primary.depth.standard_error_ppm,
        measured=q.depth_ppm,
        refined=q.refined_depth_ppm,
        sem=q.sem_ppm,
        intervals={
            f"{v.method}_{v.level}": [v.low_ppm, v.high_ppm] for v in q.intervals
        },
        flags=q.flags,
        state=q.state,
        events=sum(e.exclusion is None for e in q.events),
        posterior=source.posterior_state,
        retained=q.reference is p and p.timing is timing and independent,
        seconds=round(elapsed, 6),
        variants=variants,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(trial, JOBS):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
