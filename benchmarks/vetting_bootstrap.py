"""Block-length and Monte Carlo sensitivity on prior held-out matched injections."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from typing import Any

import numpy as np

from heimdall.core import CandidateHandoff
from heimdall.engine import (
    BoxRefiner,
    NoiseCharacterizer,
    RefinementContext,
    rank_scales,
    reconstructed_curve,
    refine_candidates,
)

from .calibration import DETECTOR, RANKING, evaluate
from .depth_intervals import SETTINGS, bootstrap
from .detection_losses import simulation
from .recovery import ROOT

type Row = dict[str, Any]


def trial(row: Row) -> Row:
    m = row["mission"]
    seed = row["seed"]
    _, _, raw, truth, loss = simulation(m, seed - (1200000 if m == "TESS" else 2200000))
    evaluation = evaluate(raw, loss)
    curve = evaluation.original
    search = rank_scales(evaluation, DETECTOR, RANKING)
    ref = refine_candidates(
        RefinementContext(curve, CandidateHandoff(search)), BoxRefiner(SETTINGS)
    ).candidates[0]
    fit = ref.primary.final
    assert fit
    error = fit.candidate.fractional_depth * 1e6 - truth.depth_percent * 1e4
    if not np.isclose(error, row["error"], atol=1e-4):
        raise ValueError("Bootstrap source no longer reproduces")
    cadence = float(np.median(np.diff(curve.times)))
    length = max(1, round(fit.duration_hours / 24 / cadence))
    report = NoiseCharacterizer((fit.duration_hours,), offsets=(0.0,))(
        reconstructed_curve(curve, ref.primary)
    )
    lags = [s.lag_one for s in report.segments if s.lag_one is not None]
    rho = float(np.clip(np.median(lags), 0, 0.99)) if lags else 0.0
    correlation = min(2 * length, max(1, round((1 + rho) / (1 - rho))))
    output = []
    for label, size in (
        ("half", max(1, length // 2)),
        ("duration", length),
        ("correlation", correlation),
    ):
        draws: list[float | None] = []
        start = perf_counter()
        bootstrap(
            curve, ref, seed + 60000000, 512, block_samples=size, estimates_out=draws
        )
        seconds = perf_counter() - start
        for n in (128, 256, 512):
            values = [x for x in draws[:n] if x is not None]
            entry: Row = dict(
                model=label, size=size, draws=n, fits=len(values), seconds=seconds
            )
            if len(values) >= 0.8 * n:
                lo, hi = np.percentile(values, [2.5, 97.5])
                sigma = float(np.std(values, ddof=1))
                entry.update(
                    sigma=sigma,
                    within=abs(error) <= sigma,
                    percentile=bool(lo <= truth.depth_percent * 1e4 <= hi),
                    width=float(hi - lo),
                )
            output.append(entry)
    return dict(seed=seed, mission=m, noise=row["noise"], rho=rho, runs=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    source = json.loads((ROOT / "v9" / "intervals.json").read_text())["trials"]
    tasks = [r for r in source if r["split"] == "validation" and "error" in r]
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(trial, tasks):
            print(json.dumps(record, allow_nan=False), flush=True)
