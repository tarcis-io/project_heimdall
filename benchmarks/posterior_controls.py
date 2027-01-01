"""Long-budget controls, including the Phase 10.1 false-confidence case."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from heimdall.core import InferenceConfig, LikelihoodConfig, NoiseLaw

from .geometry_population import population_input
from .posterior import LONG, Row, evaluate
from .posterior_validation import archive

RESOLVED = (1165, 1481, 1485, 1773, 2126, 1134, 1162, 1146)
DIFFICULT = 1420
REAL = (6, 8)
GRAZING = (1177, 1181, 1182, 1193, 1197, 1502, 1514, 1518)


def control(index: int) -> Row:
    if index in REAL:
        return archive(index, LONG)
    curve, box, hours, cfg, truth, meta = population_input(index)
    law = NoiseLaw.AR1 if meta["red"] else NoiseLaw.GAUSSIAN
    settings = InferenceConfig(
        replace(LONG, seed=meta["seed"]),
        LikelihoodConfig(law, correlation=0.75, unit_baseline=True),
    )
    return evaluate(f"control-{index}", curve, box, hours, cfg, settings, truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--grazing", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(
            control, GRAZING if args.grazing else (*RESOLVED, DIFFICULT, *REAL)
        ):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
