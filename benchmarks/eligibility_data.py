"""Independent populations and checksum-pinned observation replays for Phase 14.2."""

import json
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    CircularTransit,
    RefinementConfig,
    ScientificReview,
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
from heimdall.worker import read_fits

from .calibration import RANKING
from .detection import SETTINGS, WINDOWS
from .noise_aware import normalized
from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import FAST
from .recovery import ROOT
from .review_trials import Truth, population

PIN = ROOT / "v14_2"
PLAN = json.loads((PIN / "plan.json").read_text())
PRODUCTS = json.loads((PIN / "products.json").read_text())
type Job = tuple[str, int]
type Sample = tuple[str, NumericalCurve, ScientificReview, Truth | None]
JOBS = tuple((kind, i) for kind, count in PLAN["counts"].items() for i in range(count))


@lru_cache(maxsize=3)
def observation(index: int) -> tuple[str, NumericalCurve, float]:
    item = PRODUCTS[index]
    path = ROOT.parent / item["path"]
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Observation digest mismatch")
    raw = read_fits(path)
    if (raw.target.catalog_id, raw.target.mission) != (item["id"], item["mission"]):
        raise ValueError("Unexpected target")
    return item["name"], normalized(raw), raw.exposure_seconds


def sample(job: Job) -> Sample:
    kind, i = job
    if kind in ("binary", "injection", "control"):
        name, curve, exposure = observation(20 + i if kind == "binary" else i % 20)
        truth = None
        if kind == "injection":
            rng = np.random.default_rng(PLAN["seed"] + i)
            period = rng.uniform(2.5, 3.5)
            epoch = float(curve.times[0] + period * rng.uniform(0.25, 0.65))
            orbit = CircularTransit(
                period, epoch, 0.08, 1.01 if i // 20 % 2 else 0.5, 9.0
            )
            factor = strip_flux(orbit, curve.times - epoch, exposure, CONFIG.limb, 0)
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
        refined = refine_candidates(ctx, BoxRefiner(RefinementConfig(max_candidates=3)))
        model = assess_candidates(curve, vet_candidates(curve, refined), CONFIG, FAST)
        chars = characterize_candidates(model)
        timing = tuple(refine_ephemeris(curve, c) for c in chars.candidates)
        source = profile_candidates(curve, chars, timing=timing)
    elif kind == "replay":
        name, curve, source, truth = population("injection", i)
    else:
        name, curve, source, truth = population(kind, PLAN["synthetic_offset"] + i)
    extra = tuple(adaptive_profile(curve, p) for p in source.candidates)
    return name, curve, review_candidates(source, adaptive=extra), truth
