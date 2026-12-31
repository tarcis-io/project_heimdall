"""Independent, replayable blind-search cohorts for Phase 9.1."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Any

from heimdall.core import CandidateHandoff
from heimdall.engine import (
    BoxRefiner,
    RefinementContext,
    rank_scales,
    refine_candidates,
)

from .calibration import DETECTOR, RANKING, evaluate, generate
from .depth_intervals import SETTINGS
from .detection import ephemeris
from .detection_losses import simulation

type Row = dict[str, Any]


def prepare(task: tuple[str, str, str, int]) -> Row:
    mission, kind, split, i = task
    if kind == "null":
        seed = (
            (6100000 if mission == "Kepler" else 7100000)
            + (10000 if split == "validation" else 0)
            + i
        )
        noise = "block" if i % 2 else "correlated"
        evaluation = evaluate(generate(mission, seed, noise))
        truth = None
    else:
        seed, noise, raw, truth, loss = simulation(
            mission, i + (6000 if split == "training" else 12000)
        )
        evaluation = evaluate(raw, loss)
    search = rank_scales(evaluation, DETECTOR, RANKING)
    result = refine_candidates(
        RefinementContext(evaluation.original, CandidateHandoff(search)),
        BoxRefiner(SETTINGS),
    )
    row: Row = dict(
        mission=mission, kind=kind, split=split, index=i, seed=seed, noise=noise
    )
    if not result.candidates:
        return row
    ref = result.candidates[0]
    q = ref.quality
    row.update(
        candidate=asdict(ref.preferred.candidate),
        hours=ref.preferred.duration_hours,
        rating=q.reliability,
        events=len(q.events),
    )
    if truth:
        c = ref.initial.candidate
        match = ephemeris(
            search.searches[ref.group.members[0].scale],
            truth,
            c.period_days,
            c.epoch_bjd_tdb,
        )
        if match["status"] == "recovered" and q.uncertainty and q.iterative:
            row.update(
                error=q.iterative.depth_ppm - truth.depth_percent * 1e4,
                sigma=q.uncertainty.combined_ppm,
            )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    if not 1 <= args.count <= 2000:
        parser.error("Expected 1 to 2000 validation draws")
    tasks = [
        (m, k, s, 2 * i + j if k == "null" and s == "training" else i)
        for i in range(args.count)
        for k in ("null", "depth")
        for s in ("training", "validation")
        for j in range(2 if k == "null" and s == "training" else 1)
        for m in ("Kepler", "TESS")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(prepare, tasks):
            print(json.dumps(row, allow_nan=False), flush=True)
