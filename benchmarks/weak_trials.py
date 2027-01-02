"""Run independent null searches before evaluating any science cohort."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from heimdall.core import WeakCalibration, WeakSearchConfig
from heimdall.engine import search_weak

from .multisignal_data import Job
from .posterior import Row
from .weak_data import JOBS, sample


def trial(job: Job, cal: WeakCalibration | None = None) -> Row:
    kind, i = job
    s = sample(job)
    result = search_weak(s.curve, s.seconds, calibration=cal)
    row: Row = dict(
        kind=kind,
        index=i,
        tags=list(s.tags),
        maximum=result.maximum,
        models=len(result.models),
    )
    if kind == "calibration":
        return row
    if kind == "peer_null":
        row["residual"] = max(
            (p.fit.score for p in result.peaks if p.iteration),
            default=0.0,
        )
        return row
    from .weak_score import evaluate

    row.update(evaluate(job, s, result, cal))
    row["reasons"] = dict(Counter(p.reason for p in result.peaks))
    return row


def run(directory: Path, workers: int) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    null = [j for j in JOBS if j[0] in ("calibration", "peer_null")]
    with (
        ProcessPoolExecutor(workers) as pool,
        (directory / "trials.jsonl").open("w") as out,
    ):
        rows = []
        for row in pool.map(trial, null, chunksize=5):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
        cal = WeakCalibration(
            WeakSearchConfig(),
            tuple(r["maximum"] for r in rows if r["kind"] == "calibration"),
            tuple(r["residual"] for r in rows if r["kind"] == "peer_null"),
        )
        for row in pool.map(partial(trial, cal=cal), JOBS[len(null) :], chunksize=3):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.directory, args.workers)
