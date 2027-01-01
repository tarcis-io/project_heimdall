"""Matched, held-out and real-observation experiments under identical physical assumptions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple, replace

import numpy as np

from heimdall.core import InferenceStrategy as Method
from heimdall.core import SamplerConfig, StrategyAttempt, StrategyConfig, UmbrellaConfig
from heimdall.engine import infer_strategy

from .posterior import Row
from .umbrella_validation import observation

STANDARD = SamplerConfig(chains=2, warmup=640, draws=5000, predictive_draws=48)
REAL = replace(STANDARD, warmup=192, draws=640, predictive_draws=12)
MATCH = (*range(50, 70), *range(300, 340), *range(450, 460), *range(550, 560))


def profile(a: StrategyAttempt) -> Row:
    profiles = [p for w in a.windows for p in w.chains]
    return dict(
        strategy=a.strategy,
        reason=a.reason,
        failures=a.failures,
        seconds=round(a.elapsed_seconds, 5),
        initialization=a.setup_calls,
        calls=a.setup_calls + sum(p.calls for p in profiles),
        mass=a.grazing_mass,
        windows=[
            dict(
                center=w.center,
                mass=w.mass,
                chains=[
                    dict(
                        acceptance=p.acceptance,
                        calls=p.calls,
                        rejections=dict(p.rejected),
                        condition=p.covariance_condition,
                        swaps=p.swaps,
                        seconds=round(p.elapsed_seconds, 5),
                        warmup=p.warmup,
                    )
                    for p in w.chains
                ],
                diagnostics={
                    v.name: [*astuple(v.statistics), v.failures] for v in w.parameters
                },
            )
            for w in a.windows
        ],
        eigenvalues=a.eigenvalues,
        normalization=asdict(a.reconstruction) if a.reconstruction else None,
    )


def trial(
    i: int,
    budget: SamplerConfig = STANDARD,
    methods: tuple[Method, ...] = (Method.AUTOMATIC,),
) -> Row:
    name, group, curve, source, truth, model = observation(i, budget)
    settings = UmbrellaConfig(
        replace(model, alternatives=()),
        centers=(0.2, 1.1, 5.0),
        bandwidth=1.1,
        refits=model.alternatives,
    )
    rows = []
    for method in methods:
        # Matched experiments spend the same number of proposals per independent replicate.
        count = {Method.TEMPERED: 2, Method.UMBRELLA: 3}.get(method, 1)
        config = settings
        if len(methods) > 1:
            sm = model.inference.sampler
            inf = replace(
                model.inference,
                sampler=replace(sm, warmup=sm.warmup // count, draws=sm.draws // count),
            )
            config = replace(settings, model=replace(settings.model, inference=inf))
        result = infer_strategy(curve, source, StrategyConfig(method, config))
        a = result.attempts[-1]
        row = profile(a)
        row.update(
            preserved=result.source is source,
            refits=[profile(v) for v in result.alternatives],
            state={v.name: v.state for v in result.parameters},
            eligible=any(v.estimate and v.estimate.eligible for v in result.parameters),
        )
        if not a.failures:
            row.update(
                estimates=[
                    asdict(p.estimate) for p in result.parameters[:5] if p.estimate
                ],
                sensitivity=[(p.prior_shift, p.width_ratio) for p in result.parameters],
                predictive=a.predictive,
            )
            if truth:
                row["rank"] = (
                    (np.array(a.rank_draws)[:, :5] < np.array(astuple(truth)))
                    .sum(axis=0)
                    .tolist()
                )
        rows.append(row)
    return dict(
        index=i,
        name=name,
        group=group,
        seed=model.inference.sampler.seed,
        truth=astuple(truth) if truth else None,
        period=source.fit.candidate.period_days,
        results=rows,
    )


def matched(i: int) -> Row:
    return trial(
        i,
        replace(STANDARD, warmup=384, draws=1536),
        (Method.METROPOLIS, Method.DIFFERENTIAL, Method.TEMPERED, Method.UMBRELLA),
    )


DEEP = (55, 56, 57, 305, 306, 307, 308, 309, 312, 318, 319, 323, 324)


def deep(i: int) -> Row:
    return trial(
        i,
        replace(STANDARD, warmup=1152, draws=12288),
        (Method.METROPOLIS, Method.DIFFERENTIAL, Method.TEMPERED, Method.UMBRELLA),
    )


def real(i: int) -> Row:
    return trial(i, REAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", default="validation")
    args = parser.parse_args()
    func, indices = {
        "validation": (trial, range(750)),
        "matched": (matched, MATCH),
        "deep": (deep, DEEP),
        "real": (real, range(750, 876)),
    }[args.stage]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(func, indices):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
