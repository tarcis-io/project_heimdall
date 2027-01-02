"""Paired sensitivity to whitening with a separately calibrated diagonal model."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from heimdall.core import WeakCalibration, WeakSearchConfig
from heimdall.engine import search_weak

from .multisignal_data import Job
from .multisignal_trials import match
from .posterior import Row
from .weak_data import JOBS, sample

DIAGONAL = WeakSearchConfig(whiten=False)
NULL = [j for j in JOBS if j[0] in ("calibration", "peer_null")]
CASES = [j for j in JOBS if j[0] in ("noise", "single", "secondary", "tertiary")]


def maximum(job: Job) -> float:
    s = sample(job)
    search = search_weak(s.curve, s.seconds, DIAGONAL)
    if job[0] == "calibration":
        return search.maximum
    return max((p.fit.score for p in search.peaks if p.iteration), default=0.0)


def evaluate(job: Job, cal: WeakCalibration) -> Row:
    s = sample(job)
    search = search_weak(s.curve, s.seconds, DIAGONAL, cal)
    hits = match([p.candidate for p in search.review], s.refs)
    return dict(
        kind=job[0],
        index=job[1],
        hits=sorted(hits.values()),
        reviews=len(search.review),
    )


def run(directory: Path, workers: int) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        values = list(pool.map(maximum, NULL, chunksize=5))
        split = sum(k == "calibration" for k, _ in NULL)
        cal = WeakCalibration(DIAGONAL, tuple(values[:split]), tuple(values[split:]))
        rows = list(pool.map(partial(evaluate, cal=cal), CASES, chunksize=4))
    (directory / "diagonal.json").write_text(
        json.dumps(
            dict(maxima=values[:split], residual=values[split:], rows=rows),
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.directory, args.workers)
