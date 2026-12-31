"""Blind trials with separate calibration, test and injection seeds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from time import perf_counter

import numpy as np

from heimdall.core import (
    BLSConfig,
    PeakScore,
    RankedSearch,
    RankingConfig,
    RawObservation,
    Statistic,
)
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    associate,
    evaluate_detrending,
    rank_scales,
)
from heimdall.worker import read_fits

from .detection import Truth, score
from .injections import circular, control, profile
from .noise_aware import normalized
from .recovery import ROOT

GRID = BLSConfig(
    min_period_days=1.0,
    max_period_days=14.0,
    grid_size=3001,
    durations_hours=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 12.0),
)
WIDTHS = (2.0, 4.0)
METHODS = (
    RankingConfig(),
    RankingConfig(Statistic.BETA, consensus_bonus=0.2, event_weight=0.25),
    RankingConfig(Statistic.DURATION, consensus_bonus=0.2, event_weight=0.25),
    RankingConfig(Statistic.LOCAL),
    RankingConfig(Statistic.EVENT),
)


@lru_cache
def fixture(mission: str) -> RawObservation:
    root = ROOT.parent / "tests" / "fixtures"
    name = {"TESS": "pi Men", "Kepler": "16 Cyg A"}[mission]
    item = next(
        row
        for row in json.loads((root / "manifest.json").read_text())["fixtures"]
        if row["mission"] == mission and row["target"] == name
    )
    return read_fits(root / item["path"])


def outcome(search: RankedSearch, p: PeakScore, t: Truth) -> dict[str, object]:
    result = search.searches[p.scale]
    match = score(replace(result, candidates=(p.peak.candidate,)), t)
    return dict(
        **match,
        depth_bias_ppm=1e6
        * (p.peak.candidate.fractional_depth - t.depth_percent / 100),
        duration_bias_hours=p.peak.duration_hours - t.duration_hours,
    )


def metrics(search: RankedSearch, truth: Truth | None) -> dict[str, object]:
    groups = [g for g in search.groups if g.score is not None]
    matches = [outcome(search, g.members[0], truth) for g in groups] if truth else []
    rank = next(
        (i for i, m in enumerate(matches, 1) if m["status"] == "recovered"), None
    )
    return dict(
        maximum=search.maximum,
        rank=rank,
        primary=matches[0] if matches else None,
        raw_snr=groups[0].members[0].peak.snr if groups else None,
        scales=len(groups[0].members) if groups else 0,
    )


def compare(search: RankedSearch, truth: Truth | None) -> dict[str, object]:
    peaks = tuple(
        sorted(
            (p for g in search.groups for p in g.members),
            key=lambda p: (p.scale, -p.peak.snr),
        )
    )
    baseline = max(r.baseline_days for r in search.searches)
    return {
        cfg.statistic.value: metrics(
            replace(
                search,
                settings=replace(cfg, refine=search.settings.refine),
                groups=associate(peaks, baseline, cfg),
            ),
            truth,
        )
        for cfg in METHODS
    }


def trial(task: tuple[str, str, int]) -> dict[str, object]:
    mission, split, i = task
    seed = (
        {"calibration": 10000, "test": 20000, "injection": 30000}[split]
        + i
        + (100000 if mission == "TESS" else 0)
    )
    rng = np.random.default_rng(seed)
    white = int(rng.choice([50, 100, 200, 500]))
    red = int(rng.choice([0, 50, 100, 200]))
    lag = int(rng.choice([1, 3, 6, 12, 24]))
    base = control(
        fixture(mission), seed, bool(red), white_ppm=white, red_ppm=red, lag_hours=lag
    )
    truth = None
    loss = None
    impact = None
    if split == "injection":
        period, density = (
            (1.37, 11000.0),
            (1.69, 1400.0),
            (3.3, 800.0),
            (5.21, 220.0),
            (8.27, 90.0),
            (10.33, 55.0),
        )[i % 6]
        period *= rng.uniform(0.94, 1.06)
        ppm = (50.0, 100.0, 200.0, 500.0, 1000.0)[(i // 6) % 5]
        impact = float(rng.choice([0.0, 0.3, 0.6, 0.8]))
        t = np.array([row.time_bjd_tdb for row in base.rows])
        truth = circular(
            period, float(np.nanmin(t)) + rng.uniform(0, period), ppm, density, impact
        )
        loss = profile(t, truth, base.exposure_seconds)
    start = perf_counter()
    curve = normalized(base, loss)
    evaluation = evaluate_detrending(
        curve, (Detrender(2.0),), families=(DurationFamily(1, 12, WIDTHS),)
    )
    search = rank_scales(evaluation, BLSDetector(GRID))
    return dict(
        experiment=dict(
            grid=asdict(GRID),
            widths=WIDTHS,
            ranking=[asdict(c) for c in METHODS],
            source=asdict(base.provenance),
            detector=asdict(search.searches[0].config),
        ),
        mission=mission,
        split=split,
        seed=seed,
        white=white,
        red=red,
        lag=lag,
        impact=impact,
        truth=asdict(truth) if truth else None,
        methods=compare(search, truth),
        seconds=perf_counter() - start,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--calibration", type=int, default=40)
    parser.add_argument("--controls", type=int, default=20)
    parser.add_argument("--injections", type=int, default=60)
    args = parser.parse_args()
    if not all(
        0 < n <= 10000 for n in (args.calibration, args.controls, args.injections)
    ):
        parser.error("Use 1 to 10000 trials per split to keep seed ranges disjoint")
    tasks = [
        (m, s, i)
        for s, n in (
            ("calibration", args.calibration),
            ("test", args.controls),
            ("injection", args.injections),
        )
        for i in range(n)
        for m in ("Kepler", "TESS")
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(trial, tasks):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
