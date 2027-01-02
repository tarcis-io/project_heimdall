"""Measure search CPU cost separately from fixture IO and scientific scoring."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from time import process_time

from heimdall.engine import search_system

from .multisignal_data import Job, prepare
from .posterior import Row


def measure(job: Job) -> Row:
    name, curve, config, baseline, _, _ = prepare(job)
    start = process_time()
    single = search_system(curve, replace(config, max_iterations=1))
    elapsed = process_time() - start
    start = process_time()
    system = search_system(curve, config)
    total = process_time() - start
    if (
        not single.iterations[0].assessment.source
        == baseline
        == system.iterations[0].assessment.source
    ):
        raise ValueError(f"First-pass mismatch for {job}")
    return dict(
        kind=job[0],
        index=job[1],
        target=name,
        samples=len(curve.times),
        iterations=len(system.iterations),
        single_seconds=elapsed,
        system_seconds=total,
        ratio=total / elapsed,
    )


if __name__ == "__main__":
    cases: tuple[Job, ...] = (
        ("null", 0),
        ("single", 100),
        ("double", 1),
        ("triple", 4),
        ("injection", 0),
        ("injection", 10),
        ("catalog", 0),
    )
    path = Path(sys.argv[1])
    path.mkdir(exist_ok=True, parents=True)
    (path / "cost.json").write_text(
        json.dumps([measure(j) for j in cases], indent=2) + "\n"
    )
