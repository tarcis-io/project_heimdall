"""Recreate exact blind null snapshots and measure phase maxima, including failures."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from heimdall.core import (
    ErrorModel,
    ScanKind,
    SecondaryAssessment,
    TransitCandidate,
    VettingConfig,
)
from heimdall.engine import secondary_scan

from .calibration import generate
from .noise_aware import normalized

type Row = dict[str, Any]
CONFIG = VettingConfig()


def scores(data: SecondaryAssessment) -> Row:
    output: Row = dict(primary=data.primary_events, maxima={}, support={}, eligible={})
    for scan in data.scans:
        output["eligible"][scan.kind] = scan.eligible
        for model in ErrorModel:
            best = scan.best(model)
            key = f"{scan.kind}/{model}"
            output["maxima"][key] = best.statistic(model) if best else 0.0
            if scan.kind == ScanKind.FREE:
                output["support"][model] = best.signal.events if best else 0
    return output


def null(row: Row) -> Row:
    if "candidate" not in row:
        return dict(row, primary=0, maxima={}, eligible={}, support={})
    curve = normalized(generate(row["mission"], row["seed"], row["noise"]))
    return dict(
        row,
        **scores(
            secondary_scan(
                curve, TransitCandidate(**row["candidate"]), row["hours"], CONFIG
            )
        ),
    )


def injections(task: tuple[str, int]) -> list[Row]:
    """Paired, supplied-ephemeris experiments. No secondary is used to select a primary."""
    m, i = task
    seed = (8100000 if m == "Kepler" else 8200000) + i
    noise = "block" if i % 2 else "correlated"
    curve = normalized(generate(m, seed, noise))
    rng = np.random.default_rng(seed)
    period = float(rng.choice([1.8, 3.0, 5.7, 8.1, 11.4]))
    hours = float(rng.choice([2.0, 4.0, 6.0, 8.0]))
    epoch = float(curve.times[0] + rng.uniform(0, period))
    cycles = (curve.times - epoch) / period
    phase = float(rng.choice([0.35, 0.44, 0.5, 0.5, 0.62]))
    width = float(rng.choice([0.5, 0.75, 1.0]))
    grazing = bool(rng.integers(2))

    def profile(
        center: float, duration: float
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        d = cycles - center
        x = abs(d - np.rint(d)) * 48 * period / duration
        return np.asarray(
            np.clip((1 - x) * (1 if grazing else 8), 0.0, 1.0), dtype=np.float64
        )

    primary = profile(0, hours)
    secondary = profile(phase, hours * width)
    missing = i % 7 == 0
    if missing:
        primary[np.rint(cycles) == 1] = 0
    rows = []
    for label in ("binary", "planet"):
        if label == "binary":
            depth = float(rng.choice([0.003, 0.01, 0.03, 0.1]) * rng.choice([0.1, 1.0]))
            ratio = float(rng.choice([0.02, 0.1, 0.3, 0.6, 1.0]))
        else:
            depth = float(rng.choice([0.0002, 0.001, 0.005, 0.015]))
            ratio = float(rng.choice([0, 0, 0.005, 0.02]))
        injected = curve.with_fluxes(
            tuple(curve.fluxes * (1 - depth * (primary + ratio * secondary)))
        )
        for alias in (1.0, 0.5) if label == "binary" else (1.0,):
            data = secondary_scan(
                injected, TransitCandidate(period * alias, epoch, depth), hours, CONFIG
            )
            best = data.scan(ScanKind.FREE).best(ErrorModel.REGULARIZED)
            offset = abs(best.signal.phase - phase) if best else 1.0
            rows.append(
                dict(
                    mission=m,
                    seed=seed,
                    noise=noise,
                    kind=label if alias == 1 else "alias",
                    period=period,
                    hours=hours,
                    missing=missing,
                    grazing=grazing,
                    phase=phase,
                    depth=depth,
                    ratio=ratio,
                    width=width,
                    phase_match=alias == 1
                    and ratio > 0
                    and offset * period * 24 <= width * hours / 2,
                    **scores(data),
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--population", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.population:
            lines = args.population.read_text().splitlines()[args.start : args.stop]
            trials = [r for r in map(json.loads, lines) if r["kind"] == "null"]
            for row in pool.map(null, trials):
                print(json.dumps(row, allow_nan=False), flush=True)
        else:
            for group in pool.map(
                injections, [(m, i) for i in range(200) for m in ("Kepler", "TESS")]
            ):
                for row in group:
                    print(json.dumps(row, allow_nan=False), flush=True)
