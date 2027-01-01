"""Fixed-seed, prior-predictive and archive experiments with identical reporting."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, replace
from typing import Any

import numpy as np

from heimdall.core import (
    AssessmentConfig,
    CircularTransit,
    InferenceConfig,
    InferenceResult,
    LikelihoodConfig,
    NoiseLaw,
    PhysicalFitConfig,
    SamplerConfig,
    TransitCandidate,
)
from heimdall.engine import NumericalCurve, assess_transit, infer_transit

from .geometry_population import population_input
from .physical_injections import inputs

type Row = dict[str, Any]
FAST = AssessmentConfig(profile_steps=0, bootstrap_draws=0)
SCREEN = SamplerConfig(chains=4, warmup=128, draws=384, predictive_draws=12)
LONG = SamplerConfig(chains=4, warmup=2000, draws=12000)
SUBSET = (
    970,
    1005,
    1046,
    1092,
    1129,
    1178,
    1216,
    1309,
    1322,
    1355,
    1420,
    1440,
    1501,
    1546,
    1613,
    1680,
    1774,
    1809,
    1842,
    1896,
    1937,
    2002,
    2064,
    2117,
)
CONTROLS = (8, 12, 32, 36, 56, 60, 80, 84)


def measure(name: str, r: InferenceResult, truth: CircularTransit | None) -> Row:
    post = r.posterior
    config = r.config.sampler
    row: Row = dict(
        name=name,
        seed=config.seed,
        status=r.status,
        sampler=r.sampler,
        reason=r.reason,
        likelihood=r.config.likelihood.law,
        chains=config.chains,
        draws=config.draws,
        warmup=config.warmup,
        geometry=r.source.geometry.state.value
        if r.source.geometry
        else r.geometry_status,
        deterministic=r.source.fit.status,
        retried=r.recovery is not None,
        truth=astuple(truth) if truth else None,
    )
    if post:
        row.update(
            grazing=post.grazing_probability,
            prior_grazing=post.prior_grazing_probability,
            disagreement=post.mode_disagreement,
            acceptance=post.acceptance,
            max_rhat=max(s.diagnostics.rhat for s in post.summaries),
            min_bulk=min(s.diagnostics.bulk_ess for s in post.summaries),
            min_tail=min(s.diagnostics.tail_ess for s in post.summaries),
            rms_ppm=post.predictive.residual_rms_ppm,
            replicated=post.predictive.replicated_rms_probability,
            median=[s.median for s in post.summaries[:5]],
            limits=[
                [[*interval.equal_tail, interval.eligible] for interval in s.intervals]
                for s in post.summaries[:5]
            ],
        )
        if truth:
            draws = np.array(post.chains)[:, :, :5]
            row["rank_fraction"] = (
                (draws < np.array(astuple(truth))).mean(axis=(0, 1)).tolist()
            )
    return row


def evaluate(
    name: str,
    curve: NumericalCurve,
    box: TransitCandidate,
    hours: float,
    cfg: PhysicalFitConfig,
    settings: InferenceConfig,
    truth: CircularTransit | None,
) -> Row:
    assessment = assess_transit(curve, box, hours, cfg, FAST)
    return measure(name, infer_transit(curve, assessment, settings), truth)


def run(task: tuple[str, int]) -> Row:
    kind, i = task
    law = NoiseLaw.GAUSSIAN
    if kind == "population":
        curve, box, hours, cfg, truth, meta = population_input(i)
        if meta["red"]:
            law = NoiseLaw.AR1
        elif i % 13 == 0:
            law = NoiseLaw.STUDENT
        seed = meta["seed"]
    else:
        curve, box, truth, cfg = inputs(i)
        seed = 10000000 + i
        hours = 0.94 * truth.duration_hours
        if kind == "mismatch":
            cfg = replace(cfg, limb=replace(cfg.limb, u1=0.5), dilution=0.25)
            law = NoiseLaw.JITTER
    sampler = replace(LONG if kind == "long" else SCREEN, seed=seed)
    settings = InferenceConfig(
        sampler, LikelihoodConfig(law, correlation=0.75, unit_baseline=True)
    )
    return evaluate(f"{kind}-{seed}", curve, box, hours, cfg, settings, truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    tasks = [
        (kind, i)
        for kind, indices in (
            ("replay", range(96)),
            ("population", SUBSET),
            ("mismatch", range(8, 16)),
            ("long", CONTROLS),
        )
        for i in indices
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(run, tasks):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
