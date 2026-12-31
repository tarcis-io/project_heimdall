"""Disjoint blind injections and a conditional moving-block residual bootstrap."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Any

import numpy as np

from heimdall.core import CandidateHandoff, CandidateRefinement, RefinementConfig
from heimdall.engine import (
    BoxRefiner,
    NumericalCurve,
    RefinementContext,
    calibrate_depth,
    rank_scales,
    reconstructed_curve,
    refine_candidates,
    refine_path,
)

from .calibration import DETECTOR, RANKING, evaluate
from .detection import ephemeris
from .detection_losses import simulation

type Row = dict[str, Any]
SETTINGS = RefinementConfig(max_candidates=1)


def bootstrap(
    curve: NumericalCurve,
    ref: CandidateRefinement,
    seed: int,
    repeats: int = 32,
    *,
    block_samples: int | None = None,
    estimates_out: list[float | None] | None = None,
) -> Row:
    """Condition on the selected peak. Retain the fitted baseline and sample times."""
    path = ref.primary
    box = path.final
    assert box
    t = curve.times
    fit = box.candidate
    dt = t - fit.epoch_bjd_tdb
    eclipse = (
        abs(dt - fit.period_days * np.rint(dt / fit.period_days))
        <= box.duration_hours / 48
    )
    replay = reconstructed_curve(curve, path)
    trend = np.asarray(replay.detrending[-1].trend)
    model = 1 - fit.fractional_depth * eclipse
    residual = replay.fluxes - model
    rng = np.random.default_rng(seed)
    cadence = float(np.median(np.diff(t)))
    length = block_samples or max(1, round(box.duration_hours / 24 / cadence))
    # Restrict draws to each fitted local window. Outside rows stay fixed.
    stretches = []
    for w in path.steps[-1].windows:
        if w.reason:
            continue
        for part in np.split(
            np.arange(w.start, w.stop),
            np.flatnonzero(np.diff(t[w.start : w.stop]) > 1.5 * cadence) + 1,
        ):
            stretches.append(part)
    estimates = []
    for _ in range(repeats):
        y = curve.fluxes.copy()
        for part in stretches:
            size = min(length, max(1, len(part) // 2))
            starts = rng.integers(
                0, len(part) - size + 1, size=(len(part) + size - 1) // size
            )
            indices = (starts[:, None] + np.arange(size)).ravel()[: len(part)]
            y[part] = trend[part] * (
                model[part] + residual[part[indices]] - residual[part].mean()
            )
        trial = refine_path(
            curve.with_fluxes(tuple(y)), ref.initial, SETTINGS, path.mask, path.baseline
        ).final
        if estimates_out is not None:
            estimates_out.append(
                trial.candidate.fractional_depth * 1e6 if trial else None
            )
        if trial:
            estimates.append(trial.candidate.fractional_depth * 1e6)
    return dict(
        draws=repeats,
        fits=len(estimates),
        block_samples=length,
        sigma_ppm=float(np.std(estimates, ddof=1))
        if len(estimates) >= 0.8 * repeats
        else None,
    )


def trial(task: tuple[str, str, int]) -> Row:
    mission, split, i = task
    seed, noise, raw, truth, loss = simulation(
        mission, i + (600 if split == "training" else 1200)
    )
    evaluation = evaluate(raw, loss)
    search = rank_scales(evaluation, DETECTOR, RANKING)
    result = refine_candidates(
        RefinementContext(evaluation.original, CandidateHandoff(search)),
        BoxRefiner(SETTINGS),
    )
    row: Row = dict(mission=mission, split=split, seed=seed, noise=noise)
    if result.candidates:
        ref = result.candidates[0]
        c = ref.initial.candidate
        timing = ephemeris(
            search.searches[ref.group.members[0].scale],
            truth,
            c.period_days,
            c.epoch_bjd_tdb,
        )
        q = ref.quality
        if timing["status"] == "recovered" and q.uncertainty and q.iterative:
            row.update(
                error=q.iterative.depth_ppm - truth.depth_percent * 1e4,
                sigma=q.uncertainty.combined_ppm,
                rating=q.reliability,
            )
            if split == "validation" and i % 4 == 0:
                row["bootstrap"] = bootstrap(evaluation.original, ref, seed + 40000000)
    return row


def summarize(rows: list[Row]) -> Row:
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Overlapping trial seeds")
    output = {}
    for m in sorted({r["mission"] for r in rows}):

        def residual(r: Row) -> float:
            return float(r["error"] / r["sigma"])

        training = [
            r
            for r in rows
            if r["mission"] == m and r["split"] == "training" and "error" in r
        ]
        profile = calibrate_depth(m + "-primary-v9", tuple(map(residual, training)))
        validation = [
            r
            for r in rows
            if r["mission"] == m and r["split"] == "validation" and "error" in r
        ]

        def metrics(
            group: list[Row], profile_factors: tuple[float, ...] = profile.factors
        ) -> Row:
            z = np.array(list(map(residual, group)))
            return dict(
                n=len(group),
                median_bias_ppm=float(np.median([r["error"] for r in group])),
                median_z=float(np.median(z)),
                mad_sigma=float(1.4826 * np.median(abs(z - np.median(z)))),
                within_combined=[int(sum(abs(z) <= k)) for k in (1, 2)],
                covered=[int(sum(abs(z) <= k)) for k in profile_factors],
                median_half_width_ppm=[
                    float(np.median([r["sigma"] * k for r in group]))
                    for k in profile_factors
                ],
            )

        boot = [r for r in validation if "bootstrap" in r]
        usable = [r for r in boot if r["bootstrap"]["sigma_ppm"] is not None]
        output[m] = dict(
            profile=asdict(profile),
            validation=metrics(validation),
            by_rating={
                k: metrics([r for r in validation if r["rating"] == k])
                for k in sorted({r["rating"] for r in validation})
            },
            bootstrap=dict(
                tested=len(boot),
                usable=len(usable),
                draws=sum(r["bootstrap"]["draws"] for r in boot),
                fits=sum(r["bootstrap"]["fits"] for r in boot),
                within_sigma=[
                    sum(
                        abs(r["error"]) <= k * r["bootstrap"]["sigma_ppm"]
                        for r in usable
                    )
                    for k in (1, 2)
                ],
            ),
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(
            pool.map(
                trial,
                [
                    (m, s, i)
                    for s in ("training", "validation")
                    for i in range(120)
                    for m in ("Kepler", "TESS")
                ],
            )
        )
    print(
        json.dumps(
            dict(summary=summarize(rows), trials=rows), indent=2, allow_nan=False
        )
    )
