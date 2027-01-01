"""Seeded Phase 10.1 population. Disjoint development and validation replicates."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from math import pi, sin, sqrt
from typing import Any

import numpy as np

from heimdall.core import (
    AssessmentConfig,
    CircularTransit,
    LightCurve,
    PhysicalFitConfig,
    QuadraticLimbDarkening,
    TransitAssessment,
    TransitCandidate,
)
from heimdall.engine import NumericalCurve, assess_transit

from .physical_injections import strip_flux

type Row = dict[str, Any]


def measures(a: TransitAssessment, truth: CircularTransit) -> Row:
    row: Row = dict(
        status=a.fit.status,
        states=[p.state for p in a.parameters],
        geometry=a.geometry.state if a.geometry else None,
        events=a.fit.events,
        restarted=a.restarted,
        attempts=len(a.fit.start_chi_squares),
    )
    if a.fit.solution:
        row["estimate"] = astuple(a.fit.solution.orbit)
        bands: dict[str, list[list[int]]] = {}
        for j, p in enumerate(a.parameters):
            for b in p.intervals:
                # -1 abstained, 0 missed and 1 contained the injected value.
                scores = bands.setdefault(b.method, [[-1] * 5 for _ in range(3)])
                lo, hi = b.regions[0]
                if b.informative and lo is not None and hi is not None:
                    scores[(0.68, 0.90, 0.95).index(b.level)][j] = int(
                        lo <= astuple(truth)[j] <= hi
                    )
        row["bands"] = bands
    return row


def population_input(
    i: int,
) -> tuple[
    NumericalCurve, TransitCandidate, float, PhysicalFitConfig, CircularTransit, Row
]:
    seed = 10100000 + i
    rng = np.random.default_rng(seed)
    cadence = (120.0, 600.0, 1765.46, 58.849)[i % 4]
    mission = "TESS" if i % 4 < 2 else "Kepler"
    exposure = cadence * (0.792 if mission == "TESS" else 0.921)
    k = (0.005, 0.02, 0.08, 0.2)[(i // 4) % 4]
    b = (0.05, 0.45, 0.85 * (1 - k), 1 - k * 0.95, 1 + 0.3 * k)[(i // 16) % 5]
    count = (2, 3, 5, 10)[(i // 80) % 4]
    period = float(rng.choice([1.5, 3.1, 9.7, 26.0]))
    width = float(rng.choice([1.0, 2.0, 4.0, 6.0, 12.0]))
    width = min(width, period * 3.0)
    axis = sqrt(b * b + ((1 + k) ** 2 - b * b) / sin(pi * width / 24 / period) ** 2)
    epoch = 2457001.0 + rng.uniform(0, cadence / 86400)
    truth = CircularTransit(period, epoch, k, b, axis)
    limb = QuadraticLimbDarkening(float(rng.choice([0.1, 0.3, 0.55])), 0.2)
    dilution = float(rng.choice([0.0, 0.1, 0.45]))
    cfg = PhysicalFitConfig(
        limb, dilution, exposure_seconds=exposure, samples=3, max_evaluations=45
    )
    # Retain local windows at the actual cadence and vary the sub-cadence phase.
    times = np.concatenate(
        [
            np.arange(-width / 8, width / 8, cadence / 86400)
            + epoch
            + cycle * period
            + rng.uniform(0, cadence / 86400)
            for cycle in range(count)
        ]
    )
    if i % 11 == 0:
        times = times[np.abs(times - epoch) > width / 60]
    offset = times - epoch
    # Chunk independent oracle allocations for high cadence and long duration.
    flux = np.concatenate(
        [
            strip_flux(truth, t, exposure, limb, dilution)
            for t in np.array_split(offset, 1 + len(times) // 500)
        ]
    )
    sigma = 0.00045 if mission == "TESS" else 0.00012 * sqrt(1765.46 / cadence)
    noise = rng.normal(0, sigma, len(times))
    red = bool(rng.integers(2))
    if red:
        noise = np.convolve(noise, [0.5] * 4, mode="same")
    if i % 13 == 0:
        noise[len(times) // 3] += 8 * sigma
    curve = NumericalCurve(
        LightCurve(tuple(times), tuple(flux + noise), tuple(np.full_like(times, sigma)))
    )
    box = TransitCandidate(
        period + width / 24 * 0.03 / count,
        epoch - width / 24 * 0.04,
        max(1e-7, 1 - float(flux.min())),
    )
    return (
        curve,
        box,
        width * 0.94,
        cfg,
        truth,
        dict(
            seed=seed,
            split="development" if i < 960 else "validation",
            mission=mission,
            cadence=cadence,
            red=red,
            truth=astuple(truth),
            hours=width,
            requested=count,
            dilution=dilution,
        ),
    )


def trial(i: int) -> Row:
    curve, box, duration, cfg, truth, metadata = population_input(i)
    a = assess_transit(
        curve,
        box,
        duration,
        cfg,
        AssessmentConfig(profile_steps=0, bootstrap_draws=32, seed=metadata["seed"]),
    )
    return dict(**metadata, **measures(a, truth))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int, default=2240)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(trial, range(args.count)):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
