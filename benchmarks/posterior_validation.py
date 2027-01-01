"""Independent prior-predictive calibration, real FITS and blind injections."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, replace

import numpy as np

from heimdall.core import (
    CircularTransit,
    InferenceConfig,
    LightCurve,
    LikelihoodConfig,
    PhysicalPrior,
    SamplerConfig,
    TransitCandidate,
)
from heimdall.engine import (
    AnnularTransit,
    NumericalCurve,
    assess_transit,
    infer_candidates,
    infer_transit,
)

from .geometry_archive import archive_input, blind_input
from .noise_aware import normalized
from .physical import CONFIG
from .posterior import FAST, SCREEN, Row, evaluate, measure


def archive(i: int, budget: SamplerConfig = SCREEN) -> Row:
    config = InferenceConfig(replace(budget, seed=110000 + i))
    if i < 10:
        name, raw, box, hours = archive_input(i)
        return evaluate(name, normalized(raw), box, hours, CONFIG, config, None)
    name, curve, source, truth = blind_input(i - 10)
    result = infer_candidates(curve, source, config)
    row = measure(f"blind-{i}-{name}", result.results[0], truth if i < 16 else None)
    row["preserved"] = result.source is source and all(
        a.source is b for a, b in zip(result.results, source.assessments, strict=True)
    )
    return row


SBC = SamplerConfig(warmup=1200, draws=8000)


def calibration(i: int, budget: SamplerConfig = SBC) -> Row:
    # Fixed local windows, independent of the draw, with rectangular priors
    # strictly inside all transit support constraints for this experiment.
    seed = 112000 + i
    rng = np.random.default_rng(seed)
    box = TransitCandidate(2.0, 2457001.0, 0.0064)
    priors = (
        PhysicalPrior("period_days", 1.999, 2.001),
        PhysicalPrior("epoch_bjd_tdb", 2457000.996, 2457001.004),
        PhysicalPrior("radius_ratio", 0.065, 0.095),
        PhysicalPrior("impact", 0.35, 0.65),
        PhysicalPrior("scaled_axis", 6.0, 8.0),
    )
    truth = CircularTransit(*(rng.uniform(v.lower, v.upper) for v in priors))
    settings = InferenceConfig(
        replace(budget, seed=seed + 5000), LikelihoodConfig(unit_baseline=True), priors
    )
    cfg = replace(CONFIG, exposure_seconds=540.0, samples=5)
    t = 2457000 + np.arange(8 * 144) / 144
    model = AnnularTransit().evaluate(
        truth,
        t - truth.epoch_bjd_tdb,
        np.full_like(t, 540.0),
        cfg.limb,
        cfg.dilution,
        cfg.samples,
    )
    curve = NumericalCurve(
        LightCurve(
            tuple(t), tuple(model + rng.normal(0, 0.0002, len(t))), (0.0002,) * len(t)
        )
    )
    a = assess_transit(curve, box, 2.4, cfg, FAST)
    result = infer_transit(curve, a, settings)
    row = measure(f"sbc-{seed}", result, truth)
    if result.posterior:
        # Use one draw per independent chain to avoid counting serially
        # correlated draws as independent when testing rank uniformity.
        final = np.array(result.posterior.chains)[:, -1, :5]
        row["rank"] = (final < np.array(astuple(truth))).sum(axis=0).tolist()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(
            archive if args.archive else calibration, range(18 if args.archive else 24)
        ):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
