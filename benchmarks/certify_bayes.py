"""Independent, matched computational budgets for conditional inference and SBC."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple, replace
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import numpy as np

from heimdall.core import (
    CircularTransit,
    InferenceStrategy,
    LightCurve,
    PopulationConfig,
    SamplerConfig,
    StrategyConfig,
    TransitAssessment,
    TransitCandidate,
    UmbrellaConfig,
    canonical,
    digest,
)
from heimdall.engine import NumericalCurve, assess_transit, infer_strategy
from heimdall.engine.science import environment
from heimdall.worker import checkpoint

from .physical import CONFIG
from .physical_injections import strip_flux
from .population_validation import simulated
from .posterior import FAST, Row
from .recovery import ROOT
from .strategy_nested import dynamic_backend

PIN = ROOT / "v16_2"
PLAN = json.loads((PIN / "protocol.json").read_text())
GROUPS = ("sbc", "central", "grazing", "shallow", "sparse")


def scenario(
    i: int,
) -> tuple[NumericalCurve, TransitAssessment, CircularTransit, PopulationConfig]:
    """The matched-prior simulator is separate from the strip model stress tests."""
    budget = SamplerConfig(seed=PLAN["seed"] + i)
    group = GROUPS[i % 5]
    cfg = replace(CONFIG, exposure_seconds=540.0, samples=3)
    if group == "sbc":
        curve, box, hours, x, model, _ = simulated(-20000 - i, budget)
    else:
        rng = np.random.default_rng(PLAN["seed"] + 100000 + i)
        period = 4.0 if group == "sparse" else 2.0
        radius = 0.019 if group == "shallow" else 0.08
        impact = 1.01 if group == "grazing" else 0.35
        x = CircularTransit(
            period, 2457001.0, radius, impact, 7.0 * (period / 2) ** (2 / 3)
        )
        t = 2457000 + np.arange(8 * 144) / 144
        flux = strip_flux(x, t - x.epoch_bjd_tdb, 540.0, cfg.limb, 0.0)
        curve = NumericalCurve(
            LightCurve(
                tuple(t),
                tuple(flux + rng.normal(0, 0.00025, len(t))),
                (0.00025,) * len(t),
            )
        )
        box = TransitCandidate(period, x.epoch_bjd_tdb, float(1 - flux.min()))
        hours = round(x.duration_hours, 1)
        model = PopulationConfig(replace(PopulationConfig().inference, sampler=budget))
    return curve, assess_transit(curve, box, hours, cfg, FAST), x, model


def comparison(task: tuple[int, InferenceStrategy, str, Path, str]) -> Row:
    i, method, tier, directory, root = task
    key = digest(canonical([root, i, method]))
    if saved := checkpoint(directory, key):
        return dict(json.loads(saved))
    curve, source, truth, model = scenario(i)
    row: Row = dict(
        case=i,
        group=GROUPS[i % 5],
        method=method,
        key=key,
        truth=astuple(truth),
        attempts=[],
        converged=False,
    )
    if method == InferenceStrategy.NESTED and find_spec("dynesty") is None:
        return dict(row, unavailable=True)
    for draws in PLAN["budgets"][tier]:
        sampler = replace(
            model.inference.sampler,
            chains=2,
            draws=draws,
            warmup=min(1200, draws // 3),
            predictive_draws=32,
        )
        inf = replace(model.inference, sampler=sampler)
        settings = UmbrellaConfig(
            replace(model, inference=inf),
            centers=(0.2, 1.1, 5.0),
            bandwidth=1.1,
            refits=() if i % 5 == 0 else (replace(inf, density=(1200.0, 300.0)),),
        )
        start = perf_counter()
        result = infer_strategy(
            curve, source, StrategyConfig(method, settings), nested=dynamic_backend
        )
        elapsed = perf_counter() - start
        a = result.attempts[-1]
        stats = [p.statistics for w in a.windows for p in w.parameters]
        bulk = [p.bulk_ess for p in stats] + [r.effective_size for r in a.nested]
        calls = (
            a.setup_calls
            + sum(c.calls for w in a.windows for c in w.chains)
            + sum(r.calls for r in a.nested)
        )
        attempt: Row = dict(
            draws=None if a.nested else draws,
            route=a.strategy,
            seconds=elapsed,
            failures=a.failures,
            calls=calls,
            ess_per_second=min(bulk) / elapsed if bulk else None,
            diagnostics=[asdict(p) for p in stats],
            nested=[asdict(r) for r in a.nested],
            predictive=a.predictive,
            refits=[alt.failures for alt in result.alternatives],
        )
        row["attempts"].append(attempt)
        if not a.failures and result.parameters:
            row["converged"] = True
            row["parameters"] = [asdict(p) for p in result.parameters[:5]]
            if a.rank_draws and i % 5 == 0:
                ranks = np.asarray(a.rank_draws)[:, :5]
                row.update(
                    ranks=(ranks < np.asarray(astuple(truth))).sum(axis=0).tolist(),
                    rank_size=len(ranks),
                )
            break
        if method == InferenceStrategy.NESTED:
            break
    checkpoint(directory, key, canonical(row))
    return row


def run(directory: Path, tier: str, workers: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        tier=tier,
        plan=PLAN,
        source=digest(Path(__file__).read_text()),
        environment=json.loads(environment()),
        nested=version("dynesty") if find_spec("dynesty") else None,
        baseline=digest((PIN / "baseline.sha256").read_text()),
    )
    root = digest(canonical(metadata))
    (directory / "bayes.json").write_text(canonical(metadata) + "\n")
    tasks = [
        (i, m, tier, directory / "posterior", root)
        for i in range(PLAN["tiers"][tier]["bayes"])
        for m in InferenceStrategy
    ]
    with (
        ProcessPoolExecutor(workers) as pool,
        (directory / "bayes.jsonl").open("w") as f,
    ):
        for row in pool.map(comparison, tasks):
            print(canonical(row), file=f, flush=True)
            print(row["group"], row["method"], row["converged"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tier", choices=PLAN["tiers"], default="pilot")
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
