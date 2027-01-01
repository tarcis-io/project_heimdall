"""Phase 11.1 offline experiments. All selections fixed before sampling."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple, replace

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    CircularTransit,
    InferenceConfig,
    LightCurve,
    LikelihoodConfig,
    PhysicalBaseline,
    PhysicalPrior,
    PopulationConfig,
    SamplerConfig,
    TransitCandidate,
)
from heimdall.engine import (
    AnnularTransit,
    NumericalCurve,
    assess_transit,
    robust_infer_candidates,
    robust_infer_transit,
)

from .geometry_archive import archive_input, blind_input, product
from .geometry_population import population_input
from .handoff import catalog_search
from .noise_aware import normalized
from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import FAST, Row

DIFFICULT = (1420, 1518, 1197, 1193, 1182, 1162)
SHORT = SamplerConfig(chains=2, warmup=48, draws=96, predictive_draws=8)
LONG = SamplerConfig(chains=3, warmup=800, draws=4000, predictive_draws=64)
SELECTED = (*range(55, 71), *range(305, 325), 455, 555, 655, 656)
LEVELS = (0.5, 0.68, 0.9, 0.95, 0.99)


def simulated(
    i: int, budget: SamplerConfig
) -> tuple[
    NumericalCurve, TransitCandidate, float, CircularTransit, PopulationConfig, str
]:
    rng = np.random.default_rng(1110000 + i)
    cfg = replace(CONFIG, exposure_seconds=540.0, samples=3)
    t = 2457000 + np.arange(8 * 144) / 144
    box = TransitCandidate(2.0, 2457001.0, 0.0064)
    inf = InferenceConfig(budget)
    settings = PopulationConfig(inf, walkers=4, evaluations=30)
    sigma = 0.00025
    if i < 250:
        priors = (
            PhysicalPrior("period_days", 1.999, 2.001),
            PhysicalPrior("epoch_bjd_tdb", 2457000.996, 2457001.004),
            PhysicalPrior("radius_ratio", 0.065, 0.095),
            PhysicalPrior("impact", 0.35, 0.65),
            PhysicalPrior("scaled_axis", 6.0, 8.0),
        )
        truth = CircularTransit(*(rng.uniform(p.lower, p.upper) for p in priors))
        model = AnnularTransit().evaluate(
            truth,
            t - truth.epoch_bjd_tdb,
            np.full_like(t, 540.0),
            cfg.limb,
            cfg.dilution,
            cfg.samples,
        )
        settings = replace(
            settings,
            inference=InferenceConfig(
                budget, LikelihoodConfig(unit_baseline=True), priors
            ),
            baseline=PhysicalBaseline.FIXED,
        )
        hours = 2.4
        group = "sbc"
    else:
        k = (0.04, 0.08, 0.13)[(i // 5) % 3]
        b = (0.25, 0.75, 1 - k + (-1) ** (i // 5) * 0.004, 1 - 0.5 * k, 1 + 0.25 * k)[
            i % 5
        ]
        group = ("resolved", "high", "boundary", "grazing", "grazing")[i % 5]
        truth = CircularTransit(2.0, 2457001.0, k, b, 7.0)
        hours = round(truth.duration_hours, 1)
        model = strip_flux(
            truth, t - truth.epoch_bjd_tdb, 540.0, cfg.limb, cfg.dilution
        )
        box = replace(box, fractional_depth=float(1 - model.min()))
        if i >= 650:
            variants = (
                (PhysicalPrior("u1", 0.1, 0.55), PhysicalPrior("u2", 0.05, 0.3)),
                (PhysicalPrior("dilution", 0, 0.3),),
                (),
                (PhysicalPrior("radius_ratio", 0.001, 0.3, (0.1, 0.05)),),
                (PhysicalPrior("impact", 0, 1.5, (0.5, 0.3)),),
            )
            j = (i // 5) % 5
            settings = replace(
                settings,
                alternatives=(
                    replace(
                        inf,
                        priors=variants[j],
                        density=(1200.0, 300.0) if j == 2 else None,
                    ),
                ),
            )
    noise = rng.normal(0, sigma, len(t))
    if 450 <= i < 650:
        noise = np.convolve(noise, [0.5] * 4, mode="same")
        settings = replace(settings, moving_average=i >= 550)
    return (
        NumericalCurve(LightCurve(tuple(t), tuple(model + noise), (sigma,) * len(t))),
        box,
        hours,
        truth,
        settings,
        group,
    )


def trial(i: int, budget: SamplerConfig = SHORT) -> Row:
    budget = replace(budget, seed=1120000 + i)
    settings = PopulationConfig(InferenceConfig(budget), walkers=4)
    truth: CircularTransit | None = None
    name = str(i)
    if i < 750:
        curve, box, hours, truth, settings, group = simulated(i, budget)
        cfg = replace(CONFIG, exposure_seconds=540.0, samples=3)
    elif i < 756:
        curve, box, hours, cfg, truth, meta = population_input(DIFFICULT[i - 750])
        group = "difficult"
        name = str(meta["seed"])
        settings = replace(
            settings, moving_average=meta["red"], temperatures=(1.0, 4.0)
        )
    elif i < 767 or i == 775:
        group = "archive"
        if i in (766, 775):
            name = "Kepler-76" if i == 766 else "TOI-564"
            raw = product("v11_1", name)
            peak = CandidateHandoff(catalog_search(raw)).selected[0].members[0].peak
            box, hours = peak.candidate, peak.duration_hours
        else:
            name, raw, box, hours = archive_input(i - 756)
        curve = normalized(raw)
        cfg = CONFIG
    if i < 767 or i == 775:
        source = assess_transit(curve, box, hours, cfg, FAST)
        result = robust_infer_transit(curve, source, settings)
    else:
        group = "blind" if i < 773 else "control"
        name, curve, upstream, injection = blind_input(i - 767)
        source = upstream.assessments[0]
        truth = injection if i < 773 else None
        result = robust_infer_candidates(curve, upstream, settings)[0]
    row: Row = dict(
        index=i,
        name=name,
        group=group,
        split="development" if i < 750 and (i // 5) % 5 == 0 else "validation",
        seed=budget.seed,
        preserved=result.source is source,
        reason=result.reason,
        quality=asdict(result.quality),
        mixing=asdict(result.mixing) if result.mixing else None,
        shifts=result.shifts,
        checks=dict(result.checks),
        starts=[a.optimized for a in result.starts],
        draws=budget.draws,
    )
    post = result.posterior
    if post:
        samples = np.array(post.chains)[:, :, :5]
        ess = min(v.diagnostics.bulk_ess for v in post.summaries)
        row.update(
            median=np.median(samples, axis=(0, 1)).tolist(),
            ess=ess,
            proposals_per_ess=budget.chains
            * settings.walkers
            * len(settings.temperatures)
            * (budget.draws + budget.warmup)
            / ess,
            eligible=any(b.eligible for s in post.summaries for b in s.intervals),
        )
        if truth:
            actual = np.array(astuple(truth))
            row.update(
                truth=actual.tolist(),
                rank=(samples[:, -1] < actual).sum(axis=0).tolist(),
                bias=(np.median(samples, axis=(0, 1)) - actual).tolist(),
                relative_k=abs(float(np.median(samples[:, :, 2]) / actual[2] - 1)),
            )
            row["intervals"] = []
            for level in LEVELS:
                lo, hi = np.quantile(
                    samples, [(1 - level) / 2, (1 + level) / 2], axis=(0, 1)
                )
                row["intervals"].append(
                    [((lo <= actual) & (actual <= hi)).tolist(), (hi - lo).tolist()]
                )
            row["informative"] = [
                s.intervals[2].informative for s in post.summaries[:5]
            ]
    return row


# Prespecified subset of long runs for a larger ESS budget.
EXTENDED = (*range(55, 67), *range(305, 310))


def extended(i: int) -> Row:
    return trial(i, replace(LONG, draws=16000))


def selected(i: int) -> Row:
    return trial(i, LONG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(
            extended if args.extended else selected if args.long else trial,
            EXTENDED if args.extended else SELECTED if args.long else range(776),
        ):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
