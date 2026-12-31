"""Phase 7.2. One blind maximum per entire two-width control search."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from time import perf_counter

import numpy as np

from heimdall.core import RankedSearch, RawObservation, Statistic
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DetrendingEvaluation,
    DurationFamily,
    evaluate_detrending,
    rank_scales,
)

from .injections import control
from .noise_aware import Vector, normalized
from .ranking import GRID, METHODS, WIDTHS, fixture

DETECTOR = BLSDetector(replace(GRID, max_peaks=20))
RANKING = next(method for method in METHODS if method.statistic == Statistic.DURATION)
FAMILIES = (DurationFamily(1, 12, WIDTHS),)


def blocks(raw: RawObservation, seed: int, hours: float = 12.0) -> RawObservation:
    """Moving blocks within valid stretches, preserving timestamps and missing rows."""
    rng = np.random.default_rng(seed)
    rows = list(raw.rows)
    length = max(1, round(hours * 3600 / raw.cadence_seconds))
    valid = np.array(
        [
            np.isfinite(r.time_bjd_tdb)
            and np.isfinite(r.flux)
            and r.error is not None
            and np.isfinite(r.error)
            and r.error > 0
            and r.quality == 0
            for r in rows
        ]
    )
    t = np.array([r.time_bjd_tdb for r in rows])
    breaks = (
        np.flatnonzero(
            (~valid[:-1])
            | (~valid[1:])
            | (np.diff(t) * 86400 > 1.5 * raw.cadence_seconds)
        )
        + 1
    )
    for start, end in zip([0, *breaks], [*breaks, len(rows)], strict=True):
        if not valid[start] or end - start < 2:
            continue
        size = min(length, max(1, (end - start) // 2))
        for i in range(start, end, size):
            count = min(end - i, size)
            source = int(rng.integers(start, end - size + 1))
            for j in range(count):
                rows[i + j] = replace(rows[i + j], flux=raw.rows[source + j].flux)
    return replace(raw, rows=tuple(rows))


def generate(mission: str, seed: int, kind: str) -> RawObservation:
    rng = np.random.default_rng(seed + 10_000_000)
    base = control(
        fixture(mission),
        seed,
        True,
        white_ppm=float(rng.choice([100, 200, 500])),
        red_ppm=float(rng.choice([50, 100, 200])),
        lag_hours=float(rng.choice([1, 3, 6, 12, 24])),
    )
    return blocks(base, seed + 20_000_000) if kind == "block" else base


def evaluate(raw: RawObservation, loss: Vector | None = None) -> DetrendingEvaluation:
    return evaluate_detrending(
        normalized(raw, loss), (Detrender(2.0),), families=FAMILIES
    )


def search_spec(result: RankedSearch) -> dict[str, object]:
    r = result.searches[0]
    return dict(
        version="7.2.0",
        source=[asdict(s) for s in r.sources],
        detector=asdict(r.config),
        ranking=asdict(result.settings),
        detrending=[[asdict(s) for s in a.detrending] for a in result.searches],
        normalization=asdict(r.normalization) if r.normalization else None,
        noise=asdict(r.noise) if r.noise else None,
        families=[asdict(f) for f in FAMILIES],
    )


def trial(
    task: tuple[str, str, int], *, detector: BLSDetector = DETECTOR
) -> dict[str, object]:
    mission, split, i = task
    seed = (
        (1_000_000 if mission == "TESS" else 2_000_000)
        + (100_000 if split == "validation" else 0)
        + i
    )
    kind = "block" if i % 2 else "correlated"
    start = perf_counter()
    result = rank_scales(evaluate(generate(mission, seed, kind)), detector, RANKING)
    return dict(
        mission=mission,
        split=split,
        kind=kind,
        seed=seed,
        spec=search_spec(result),
        maximum=result.maximum,
        seconds=perf_counter() - start,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peaks", type=int, default=DETECTOR.settings.max_peaks)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--controls", type=int, default=500)
    parser.add_argument("--validation", type=int, default=250)
    args = parser.parse_args()
    if any(n < 2 or n > 100000 or n % 2 for n in (args.controls, args.validation)):
        parser.error("Use an even count from 2 to 100000 per split")
    tasks = [
        (m, s, i)
        for s, n in (("calibration", args.controls), ("validation", args.validation))
        for i in range(n)
        for m in ("Kepler", "TESS")
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        detector = BLSDetector(replace(GRID, max_peaks=args.peaks))
        for row in pool.map(partial(trial, detector=detector), tasks):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
