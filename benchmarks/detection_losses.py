"""Locate the first missing blind-search output using paired simulations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from time import perf_counter
from typing import Any

import numpy as np

from heimdall.core import (
    CandidateBudget,
    CandidateHandoff,
    DetectionResult,
    RankedSearch,
    RawObservation,
    TransitCandidate,
)
from heimdall.engine import BLSDetector, rank_scales

from .calibration import DETECTOR, RANKING, evaluate, generate, search_spec
from .detection import Truth, ephemeris, score
from .injections import circular, profile
from .noise_aware import Vector
from .observability import observability, retention

type Row = dict[str, Any]


def matched(result: DetectionResult, candidate: TransitCandidate, truth: Truth) -> bool:
    return (
        score(replace(result, candidates=(candidate,)), truth)["status"] == "recovered"
    )


def grid_trace(r: DetectionResult, t: Truth) -> Row:
    grid = r.periodogram
    p = np.asarray(grid.periods_days)
    power = np.asarray(grid.power)
    # Only trials that could pass the period test need an epoch comparison.
    region = np.flatnonzero(abs(p / t.period_days - 1) <= 0.005)
    matches = {
        int(i)
        for i in region
        if power[i] > 0
        and ephemeris(r, t, float(p[i]), grid.epochs_bjd[i])["status"] == "recovered"
    }
    maxima = np.flatnonzero(
        (power > 0)
        & (power > np.r_[-np.inf, power[:-1]])
        & (power >= np.r_[power[1:], -np.inf])
    )
    ranked = maxima[np.argsort(-power[maxima], kind="stable")]
    local = next((rank for rank, i in enumerate(ranked, 1) if i in matches), None)
    kept = next(
        (rank for rank, peak in enumerate(r.peaks, 1) if peak.index in matches), None
    )
    return dict(
        nearest_power=float(power[np.argmin(abs(p - t.period_days))]),
        matched_power=max((float(power[i]) for i in matches), default=None),
        local_rank=local,
        peak_rank=kept,
    )


def group_trace(search: RankedSearch, t: Truth, budget: CandidateBudget) -> Row:
    handoff = CandidateHandoff(search, budget)

    def match(i: int, j: int) -> bool:
        member = search.groups[i].members[j]
        return matched(search.searches[member.scale], member.peak.candidate, t)

    members = [
        i
        for i, g in enumerate(search.groups)
        if any(match(i, j) for j in range(len(g.members)))
    ]
    reps = [i for i in members if match(i, 0)]
    rank = next((i + 1 for i in reps if search.groups[i].score is not None), None)
    return dict(
        member=bool(members),
        representative=bool(reps),
        rank=rank,
        retained=rank is not None and rank <= len(handoff.retained),
        selected=rank is not None and rank <= len(handoff.selected),
    )


def classify(row: Row, passed: bool) -> str:
    stages = row["stages"]
    if not any(
        s["observability"]["events"] >= DETECTOR.settings.min_events for s in stages
    ):
        return "sampling"
    if not any(s["matched_power"] is not None for s in stages):
        return "periodogram"
    if not any(s["local_rank"] for s in stages):
        return "local_maximum"
    if not any(s["peak_rank"] for s in stages):
        return "peak_extraction"
    if not row["representative"]:
        return "association"
    if row["rank"] is None:
        return "unscored"
    if not row["retained"]:
        return "group_budget"
    if not row["selected"]:
        return "selection_budget"
    if row["rank"] != 1:
        return "ranking"
    return "recovered" if passed else "threshold"


def simulation(mission: str, i: int) -> tuple[int, str, RawObservation, Truth, Vector]:
    """Shared deterministic Phase 7.2 population, independent of refinement."""
    seed = (1_200_000 if mission == "TESS" else 2_200_000) + i
    kind = "block" if (i // 30) % 2 else "correlated"
    rng = np.random.default_rng(seed + 30_000_000)
    raw = generate(mission, seed, kind)
    times = np.asarray([r.time_bjd_tdb for r in raw.rows])
    period, density = (
        (1.37, 11000.0),
        (1.69, 1400.0),
        (3.3, 800.0),
        (5.21, 220.0),
        (8.27, 90.0),
        (10.33, 55.0),
    )[i % 6]
    period *= rng.uniform(0.94, 1.06)
    truth = circular(
        period,
        float(np.nanmin(times)) + rng.uniform(0, period),
        (50.0, 100.0, 200.0, 500.0, 1000.0)[(i // 6) % 5],
        density,
        float(rng.choice([0.0, 0.3, 0.6, 0.8])),
    )
    signal = profile(times, truth, raw.exposure_seconds)
    return seed, kind, raw, truth, signal


def trial(
    task: tuple[str, int, CandidateBudget], *, detector: BLSDetector = DETECTOR
) -> Row:
    mission, i, budget = task
    start = perf_counter()
    seed, kind, raw, truth, signal = simulation(mission, i)
    injected = evaluate(raw, signal)
    search = rank_scales(injected, detector, RANKING)
    control = evaluate(raw)
    loss = profile(control.original.times, truth, raw.exposure_seconds)
    stages = []
    for a, b, r in zip(
        control.configurations, injected.configurations, search.searches, strict=True
    ):
        noise = a.noise
        nearest = min(
            range(len(noise.durations)),
            key=lambda j: abs(noise.durations[j].hours - truth.duration_hours),
        )
        precision = noise.alignments[nearest].precision_ppm
        obs = observability(
            a.scale.curve,
            loss,
            truth,
            raw.cadence_seconds,
            precision,
            r.excluded_indices,
        )
        stages.append(
            dict(
                window=a.scale.window_days,
                noise_hours=noise.durations[nearest].hours,
                precision_ppm=precision,
                observability=asdict(obs),
                area=retention(a.scale.curve, b.scale.curve, loss, r.excluded_indices),
                **grid_trace(r, truth),
            )
        )
    return dict(
        mission=mission,
        seed=seed,
        kind=kind,
        truth=asdict(truth),
        budget=asdict(budget),
        spec=search_spec(search),
        raw_samples=int((signal > 0).sum()),
        retained_samples=int((loss > 0).sum()),
        normalized_area=retention(control.original, injected.original, loss),
        stages=stages,
        maximum=search.maximum,
        **group_trace(search, truth, budget),
        seconds=perf_counter() - start,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peaks", type=int, default=DETECTOR.settings.max_peaks)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--injections", type=int, default=120)
    parser.add_argument("--retained", type=int, default=15)
    parser.add_argument("--selected", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.injections <= 100000:
        parser.error("Use 1 to 100000 injections")
    budget = CandidateBudget(args.retained, args.selected)
    tasks = [(m, i, budget) for i in range(args.injections) for m in ("Kepler", "TESS")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        detector = BLSDetector(replace(DETECTOR.settings, max_peaks=args.peaks))
        for row in pool.map(partial(trial, detector=detector), tasks):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
