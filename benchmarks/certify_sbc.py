"""Additional matched-prior draws and post hoc development-star checks for the pilot."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

from heimdall.core import (
    InferenceStrategy,
    SamplerConfig,
    StrategyConfig,
    StudySplit,
    canonical,
    digest,
)
from heimdall.engine import SciencePipeline, infer_strategy, science_pass
from heimdall.engine.science import environment

from .certify_bayes import PIN, PLAN, comparison
from .certify_inputs import design, population
from .multisignal_trials import match
from .posterior import Row
from .recovery import ROOT
from .study_trials import observe

METHODS = (InferenceStrategy.AUTOMATIC, InferenceStrategy.DIFFERENTIAL)


def archive() -> list[Row]:
    # These are follow-up experiments selected after the initial pilot.
    # Only development stars are eligible. Keep the first blind rank even
    # when it misses the injection, and exclude such fits from coverage.
    rows = []
    for recipe in design("pilot", PIN / "products.json"):
        job = recipe.job
        if (
            job.kind != "real"
            or job.split != StudySplit.DEVELOPMENT
            or job.index != (0 if job.host.startswith("Kepler:") else 4)
        ):
            continue
        _, case = population(recipe)
        pipe = SciencePipeline()
        prepared = pipe.prepare(case.products[0])
        with ExitStack() as stack:
            outputs = observe(stack, science_pass, "assess_candidates")
            pipe.run(prepared)
        record: Row = dict(host=job.host, index=job.index, attempts=[])
        rows.append(record)
        if not outputs or not outputs[0].assessments:
            continue
        source = outputs[0].assessments[0]
        record["matched"] = bool(match([source.fit.candidate], case.refs))
        for method in METHODS:
            for budget in PLAN["budgets"]["pilot"]:
                sampler = SamplerConfig(
                    chains=2,
                    draws=budget,
                    warmup=min(1200, budget // 3),
                    predictive_draws=32,
                    seed=16209000 + job.index,
                )
                strategy = StrategyConfig(strategy=method)
                model = strategy.windows.model
                config = replace(
                    strategy,
                    windows=replace(
                        strategy.windows,
                        model=replace(
                            model, inference=replace(model.inference, sampler=sampler)
                        ),
                    ),
                )
                result = infer_strategy(prepared.curve, source, config)
                last = result.attempts[-1]
                record["attempts"].append(
                    dict(
                        method=method,
                        route=last.strategy,
                        draws=budget,
                        failures=last.failures,
                        predictive=last.predictive,
                        parameters=[asdict(p) for p in result.parameters],
                    )
                )
                if not last.failures and result.parameters:
                    break
    return rows


def run(directory: Path, workers: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    meta = dict(
        environment=environment(),
        source=[
            digest((ROOT / name).read_text())
            for name in ("certify_sbc.py", "certify_bayes.py")
        ],
        protocol=PLAN,
    )
    root = digest(canonical(meta))
    tasks = [
        (10000 + 5 * i, m, "pilot", directory / "posterior", root)
        for i in range(20)
        for m in METHODS
    ]
    with ProcessPoolExecutor(workers) as pool:
        draws = list(pool.map(comparison, tasks))
    summary: Row = {}
    for method in METHODS:
        selected = [r for r in draws if r["method"] == method]
        ranks = [
            [v / r["rank_size"] for v in r["ranks"]] for r in selected if "ranks" in r
        ]
        hist = [dict(Counter(min(int(5 * r[j]), 4) for r in ranks)) for j in range(5)]
        summary[method] = dict(
            trials=len(selected),
            converged=sum(r["converged"] for r in selected),
            ranked=len(ranks),
            histograms=hist,
        )
    (directory / "sbc.json").write_text(
        canonical(
            dict(metadata=meta, summary=summary, draws=draws, development=archive())
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
