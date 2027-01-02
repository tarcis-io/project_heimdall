"""Paired blind, legacy and reliability-aware ranking on the same search groups."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import remainder

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    CandidateProfiles,
    CircularTransit,
    LightCurve,
    RefinementConfig,
    ReviewRoute,
    Severity,
)
from heimdall.engine import (
    BLSDetector,
    BoxRefiner,
    Detrender,
    DurationFamily,
    NumericalCurve,
    RefinementContext,
    adaptive_profile,
    assess_candidates,
    characterize_candidates,
    evaluate_detrending,
    profile_candidates,
    rank_scales,
    refine_candidates,
    refine_ephemeris,
    review_candidates,
    vet_candidates,
)

from .calibration import RANKING
from .detection import SETTINGS, WINDOWS
from .geometry_archive import product
from .noise_aware import normalized
from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import FAST, Row
from .priority_trials import batch
from .recovery import ROOT

PIN = ROOT / "v14_1"
PLAN = json.loads((PIN / "plan.json").read_text())
type Job = tuple[str, str, int]
type Truth = tuple[float, float, float]
JOBS = tuple(
    (split, kind, i)
    for split in ("development", "evaluation")
    for kind, count in PLAN[split].items()
    for i in range(count)
)


def population(
    kind: str, i: int
) -> tuple[str, NumericalCurve, CandidateProfiles, Truth | None]:
    if kind == "binary":
        name = ("TIC 309658221", "EBLM J0247–51")[i]
        curve = normalized(product("v9_1", name))
        cfg = CONFIG
        truth = None
    else:
        seed = PLAN["seed"] + 1000 * list(PLAN["evaluation"]).index(kind) + i
        rng = np.random.default_rng(seed)
        period = rng.uniform(2.5, 3.5)
        radius, impact = {"shallow": (0.02, 0.25), "grazing": (0.08, 1.01)}.get(
            kind, (0.08, 0.5)
        )
        if kind == "injection":
            name = ("16 Cyg A", "pi Men")[i % 2]
            raw = product("v1", name)
            curve = normalized(raw)
            seconds = raw.exposure_seconds
            cfg = CONFIG
            if i % 4 >= 2:
                impact = 1.01
        else:
            name = kind
            cadence = 600 if i % 2 else 1800
            seconds = 0.9 * cadence
            cfg = replace(CONFIG, exposure_seconds=seconds, samples=3, profile=False)
            t = np.arange(0, 2 * period if kind == "sparse" else 18, cadence / 86400)
            if i & 4:
                t = t[abs(t - 0.85 * period) > 0.15]
            noise = rng.normal(0, 0.0002, len(t))
            if i % 4 >= 2:
                noise = np.convolve(noise, [0.5] * 4, mode="same")
            flux = 1 + noise + 0.0001 * np.sin(2 * t)
            curve = NumericalCurve(
                LightCurve(tuple(t + 2457000), tuple(flux), (0.0002,) * len(t))
            )
        epoch = float(curve.times[0] + rng.uniform(0.25, 0.65) * period)
        orbit = CircularTransit(period, epoch, radius, impact, 9)
        truth = None
        if kind != "null":
            factor = strip_flux(orbit, curve.times - epoch, seconds, cfg.limb, 0)
            curve = curve.with_fluxes(tuple(curve.fluxes * factor))
            truth = (period, epoch, orbit.duration_hours)
    evaluation = evaluate_detrending(
        curve, (Detrender(2.0),), families=(DurationFamily(1, 12, WINDOWS),)
    )
    search = rank_scales(
        evaluation,
        BLSDetector(replace(SETTINGS, max_peaks=10, grid_size=2001)),
        RANKING,
    )
    ctx = RefinementContext(curve, CandidateHandoff(search))
    boxes = refine_candidates(ctx, BoxRefiner(RefinementConfig(max_candidates=3)))
    model = assess_candidates(curve, vet_candidates(curve, boxes), cfg, FAST)
    chars = characterize_candidates(model)
    timing = tuple(refine_ephemeris(curve, c) for c in chars.candidates)
    return name, curve, profile_candidates(curve, chars, timing=timing), truth


def trial(job: Job) -> Row:
    split, kind, i = job
    name, curve, source, truth = (
        batch(kind, i)
        if split == "development" and kind != "binary"
        else population(kind, i)
    )
    extra = tuple(adaptive_profile(curve, p) for p in source.candidates)
    review = review_candidates(source, adaptive=extra)
    groups = source.source.source.vetting.refinement.handoff.search.groups
    matches = set()
    if truth:
        period, epoch, hours = truth
        for rank, g in enumerate(groups, 1):
            x = g.members[0].peak.candidate
            if (
                abs(x.period_days / period - 1) <= PLAN["period_tolerance"]
                and abs(remainder(x.epoch_bjd_tdb - epoch, period)) * 24 < hours / 2
            ):
                matches.add(rank)
    legacy = [
        r.evidence.rank for r in review.baseline.candidates if r.score is not None
    ]
    scored = [
        r.original.evidence.rank
        for r in review.candidates
        if r.decision.score is not None
    ]
    follow = [
        r.original.evidence.rank
        for r in review.candidates
        if r.decision.route == ReviewRoute.FOLLOW_UP
    ]
    sparse = [
        r.original.evidence.rank
        for r in review.candidates
        if r.decision.route == ReviewRoute.SPARSE
    ]
    alias = [
        r.original.evidence.rank
        for r in review.candidates
        if r.decision.route == ReviewRoute.ALIAS
    ]
    ranks = [r.original.evidence.rank for r in review.candidates]
    first = next((r for r in review.candidates if r.original.evidence.rank == 1), None)
    return dict(
        split=split,
        kind=kind,
        index=i,
        name=name,
        groups=len(groups),
        retained=sorted(ranks) == list(range(1, len(groups) + 1))
        and all(
            groups[r.original.evidence.rank - 1] is r.original.evidence.group
            for r in review.candidates
        ),
        matches=sorted(matches),
        legacy=legacy,
        scored=scored,
        follow=follow,
        sparse=sparse,
        alias=alias,
        legacy_routes=[
            r.evidence.rank
            for r in review.baseline.candidates
            if r.queue.value == "follow_up"
        ],
        alias_reason=review.candidates[0].decision.reason
        if scored and scored[0] in alias
        else None,
        lead_score=review.candidates[0].decision.score if scored else None,
        blind_route=first.decision.route if first else None,
        blind_reason=first.decision.reason if first else None,
        blind_risks=sorted(
            {
                f.dimension
                for f in first.evidence.flags
                if f.severity in (Severity.BLOCK, Severity.MAJOR)
            }
        )
        if first
        else [],
        alternatives=list(first.evidence.alternatives) if first else [],
        legacy_follow=any(
            r.queue.value == "follow_up" for r in review.baseline.candidates
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        for row in pool.map(trial, JOBS):
            print(json.dumps(row, allow_nan=False), flush=True)
