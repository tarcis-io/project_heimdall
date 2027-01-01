"""Phase 11.2 matched simulations, original fixtures and raw-flux injections."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple, replace

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    CircularTransit,
    GeometryChart,
    InferenceConfig,
    LightCurve,
    PopulationConfig,
    RefinementConfig,
    SamplerConfig,
    TransitAssessment,
    TransitCandidate,
    UmbrellaConfig,
)
from heimdall.engine import (
    BoxRefiner,
    NumericalCurve,
    RefinementContext,
    assess_candidates,
    assess_transit,
    infer_umbrella,
    refine_candidates,
    vet_candidates,
)

from .geometry_archive import archive_input, blind_input, product
from .geometry_population import population_input
from .handoff import catalog_search
from .noise_aware import normalized
from .physical import CONFIG
from .physical_injections import strip_flux
from .population_validation import DIFFICULT, simulated
from .posterior import FAST, Row
from .umbrella_reference import CASES

SCREEN = SamplerConfig(chains=2, warmup=16, draws=32, predictive_draws=4)
LONG = SamplerConfig(chains=2, warmup=640, draws=4096, predictive_draws=48)
SELECT = (*CASES, 318, 319, 322, 323, 324, 655, 656, 657, 658, 659)
# Additional held-out cases balance the geometry cohorts for rate gates.
BALANCED = tuple(i for i in range(330, 450) if (i // 5) % 5 != 0 and i % 5 != 2)
RESOLVED = tuple(i for i in range(450, 650, 5) if (i // 5) % 5 != 0)
REAL = (762, 775)
FOLLOWUP = (*REAL, 776, 777, 780, 781)


def injection(i: int) -> tuple[str, NumericalCurve, TransitAssessment, CircularTransit]:
    name = ("16 Cyg A", "pi Men")[i % 2]
    raw = product("v1", name)
    rng = np.random.default_rng(1129000 + i)
    orbit = CircularTransit(
        rng.uniform(2.6, 4.1),
        float(normalized(raw).times[1000]) + rng.uniform(0.01, 0.3),
        (0.05, 0.09)[(i // 2) % 2],
        (0.3, 0.85, 0.94, 1.0)[(i // 4) % 4],
        9.0,
    )
    t = np.array([r.time_bjd_tdb for r in raw.rows]) - orbit.epoch_bjd_tdb
    factor = strip_flux(orbit, t, raw.exposure_seconds, CONFIG.limb, CONFIG.dilution)
    raw = replace(
        raw,
        rows=tuple(
            replace(r, flux=r.flux * float(v))
            for r, v in zip(raw.rows, factor, strict=True)
        ),
    )
    curve = normalized(raw)
    context = RefinementContext(curve, CandidateHandoff(catalog_search(raw)))
    vetted = vet_candidates(
        curve,
        refine_candidates(context, BoxRefiner(RefinementConfig(max_candidates=1))),
    )
    return (
        name,
        curve,
        assess_candidates(curve, vetted, CONFIG, FAST).assessments[0],
        orbit,
    )


def observation(
    i: int, budget: SamplerConfig
) -> tuple[
    str,
    str,
    NumericalCurve,
    TransitAssessment,
    CircularTransit | None,
    PopulationConfig,
]:
    """Shared data builder. No sampler sees group labels or injection truth."""
    budget = replace(budget, seed=1120000 + i)
    model = PopulationConfig(InferenceConfig(budget))
    truth: CircularTransit | None = None
    name = str(i)
    if i >= 876:
        group = "boundary"
        rng = np.random.default_rng(1130000 + i)
        k = rng.uniform(0.035, 0.15)
        truth = CircularTransit(
            2.0, 2457001.0, k, 1 - k + (-1) ** i * rng.uniform(0.0001, 0.009), 7.0
        )
        t = 2457000 + np.arange(8 * 144) / 144
        cfg = replace(CONFIG, exposure_seconds=540.0, samples=3)
        flux = strip_flux(truth, t - truth.epoch_bjd_tdb, 540.0, cfg.limb, cfg.dilution)
        curve = NumericalCurve(
            LightCurve(
                tuple(t),
                tuple(flux + rng.normal(0, 0.00025, len(t))),
                (0.00025,) * len(t),
            )
        )
        box = TransitCandidate(2.0, 2457001.0, float(1 - flux.min()))
        source = assess_transit(curve, box, round(truth.duration_hours, 1), cfg, FAST)
    elif i < 750:
        curve, box, hours, truth, model, group = simulated(i, budget)
        source = assess_transit(
            curve, box, hours, replace(CONFIG, exposure_seconds=540.0, samples=3), FAST
        )
    elif i < 756:
        curve, box, hours, cfg, truth, meta = population_input(DIFFICULT[i - 750])
        model = replace(model, moving_average=meta["red"])
        name, group = str(meta["seed"]), "difficult"
        source = assess_transit(curve, box, hours, cfg, FAST)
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
        source = assess_transit(curve, box, hours, CONFIG, FAST)
    elif i < 775:
        name, curve, upstream, signal = blind_input(i - 767)
        group = "blind" if i < 773 else "control"
        source = upstream.assessments[0]
        truth = signal if i < 773 else None
    else:
        name, curve, source, truth = injection(i)
        group = "injection"
    return name, group, curve, source, truth, model


def trial(
    i: int,
    budget: SamplerConfig = SCREEN,
    stages: tuple[int, ...] = (),
    chart: GeometryChart = GeometryChart.GAMMA,
) -> Row:
    name, group, curve, source, truth, model = observation(i, budget)
    budget = model.inference.sampler
    cfg112 = UmbrellaConfig(
        replace(model, alternatives=()),
        chart,
        centers=(0.2, 1.1, 5.0),
        bandwidth=1.1,
        stages=stages,
        refits=model.alternatives,
    )
    result = infer_umbrella(curve, source, cfg112)
    stats = [v for a in result.windows for v in a.diagnostics]
    calls = (
        (budget.warmup + max(result.budgets, default=0))
        * len(result.windows)
        * budget.chains
    )
    row: Row = dict(
        index=i,
        name=name,
        group=group,
        seed=budget.seed,
        chart=chart.value,
        status=result.outcome.value,
        reason=result.reason,
        stages=result.budgets,
        proposals=calls,
        ess=min((v.bulk_ess for v in stats), default=0),
        rhat=max((v.rhat for v in stats), default=None),
        mass=result.grazing_mass,
        normalization=asdict(result.reconstruction) if result.reconstruction else None,
        preserved=result.source is source,
        stable=result.prior_stable,
        refits=[asdict(v) for v in result.comparisons],
        eligible=any(s.eligible for s in result.estimates),
    )
    if truth:
        row["truth"] = astuple(truth)
        row["period_match"] = (
            abs(source.fit.candidate.period_days / truth.period_days - 1) < 0.005
        )
    if result.estimates:
        row.update(
            estimates=[asdict(v) for v in result.estimates[:5]],
            corr=result.correlations,
            checks=result.checks,
        )
        if truth:
            row["rank"] = (
                (np.array(result.rank_draws)[:, :5] < np.array(astuple(truth)))
                .sum(axis=0)
                .tolist()
            )
    return row


def longer(i: int) -> Row:
    return trial(i, LONG, (12288,))


def followup(i: int) -> Row:
    return trial(i, replace(LONG, draws=2048))


def archive(i: int) -> Row:
    return trial(i, replace(LONG, warmup=128, draws=512), (1024,))


MATCHED = (55, 56, 57, 308, 309, 312, 318, 319, 323, 324)


def matched(index: int) -> Row:
    i, j = divmod(index, len(GeometryChart))
    return trial(
        MATCHED[i], replace(LONG, warmup=256, draws=1024), chart=list(GeometryChart)[j]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", default="screen")
    args = parser.parse_args()
    func, cases = {
        "screen": (trial, range(776)),
        "long": (longer, SELECT),
        "balanced": (longer, BALANCED),
        "resolved": (longer, RESOLVED),
        "archive": (archive, REAL),
        "followup": (followup, FOLLOWUP),
        "injections": (trial, range(776, 876)),
        "matched": (matched, range(len(MATCHED) * len(GeometryChart))),
        "boundary": (trial, range(876, 926)),
        "full": (longer, range(750)),
    }[args.stage]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(func, cases):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
