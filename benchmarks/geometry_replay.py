"""Paired Phase 10 seeds. Reprofile one full factorial replicate."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from typing import Any

from heimdall.core import AssessmentConfig
from heimdall.engine import assess_transit

from .geometry_population import measures
from .physical_injections import inputs


def replay(i: int) -> dict[str, Any]:
    curve, box, orbit, config = inputs(i)
    assessed = assess_transit(
        curve,
        box,
        0.94 * orbit.duration_hours,
        config,
        AssessmentConfig(profile_steps=5 if i < 24 else 0, seed=10000000 + i),
    )
    return dict(seed=10000000 + i, truth=astuple(orbit), **measures(assessed, orbit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(replay, range(96)):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
