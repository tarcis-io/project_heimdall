"""Independent Cartesian-strip injection oracle and conditional recovery study."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    CircularTransit,
    LightCurve,
    PhysicalFitConfig,
    QuadraticLimbDarkening,
    TransitCandidate,
)
from heimdall.engine import NumericalCurve, fit_transit

from .physical import CONFIG, summarize

type Vector = NDArray[np.float64]
type Row = dict[str, Any]


def strip_flux(
    orbit: CircularTransit,
    t: Vector,
    seconds: float,
    limb: QuadraticLimbDarkening,
    dilution: float,
) -> Vector:
    """Integrate the analytic vertical chord brightness across the occultor."""
    k = orbit.radius_ratio
    nodes, weights = np.polynomial.legendre.leggauss(31)
    angle = (t[:, None] + seconds * nodes / 172800) * (2 * np.pi / orbit.period_days)
    separation = np.sqrt(
        orbit.impact**2 + (orbit.scaled_axis**2 - orbit.impact**2) * np.sin(angle) ** 2
    )
    inside = (np.cos(angle) > 0) & (separation < 1 + k)
    z = separation[inside, None]
    left, right = z - k, np.minimum(z + k, 1.0)
    cross = np.clip((1 + z * z - k * k) / (2 * np.maximum(z, 1e-15)), left, right)
    a, b, c = 1 - limb.u1 - limb.u2, limb.u1 + 2 * limb.u2, -limb.u2
    area = np.zeros(len(z))
    for lo, hi in ((left, cross), (cross, right)):
        x = lo + (hi - lo) * (1 + np.sin(np.pi * nodes / 2)) / 2
        g = np.maximum(1 - x * x, 1e-20)
        h = np.sqrt(np.clip(k * k - (x - z) ** 2, 0, g))
        chord = (
            2 * a * h
            + b
            * (
                h * np.sqrt(np.maximum(g - h * h, 0))
                + g * np.arcsin(np.minimum(1, h / np.sqrt(g)))
            )
            + 2 * c * (g * h - h**3 / 3)
        )
        area += np.sum(
            chord * (hi - lo) * np.cos(np.pi * nodes / 2) * np.pi / 4 * weights, axis=1
        )
    loss = np.zeros_like(angle)
    loss[inside] = area / (np.pi * (1 - limb.u1 / 3 - limb.u2 / 6))
    return np.asarray(1 - (1 - dilution) * np.sum(loss * weights / 2, axis=1))


def inputs(
    i: int,
) -> tuple[NumericalCurve, TransitCandidate, CircularTransit, PhysicalFitConfig]:
    # Paired noise conditions with disjoint seeds across replicates and cells.
    tess, red, sparse = bool(i & 1), bool(i & 2), bool(i & 4)
    k, b = ((0.02, 0.25), (0.08, 0.55), (0.08, 1.01))[(i // 8) % 3]
    seed = 10000000 + i
    rng = np.random.default_rng(seed)
    cadence, exposure, sigma = (
        (120.0, 95.04, 0.0005) if tess else (1765.46, 1625.35, 0.00012)
    )
    epoch = 2457001.0 + rng.uniform(0, cadence / 86400)
    orbit = CircularTransit(3.071, epoch, k, b, 9.0)
    config = replace(CONFIG, exposure_seconds=exposure, dilution=0.05, profile=i < 24)
    times = np.arange(2457000.0, 2457000.0 + (6 if sparse else 18), cadence / 86400)
    flux = strip_flux(orbit, times - epoch, exposure, config.limb, config.dilution)
    noise = rng.normal(0, sigma, len(times))
    if red:
        noise = np.convolve(noise, [0.5, 0.5, 0.5, 0.5], mode="same")
    curve = NumericalCurve(
        LightCurve(tuple(times), tuple(flux + noise), tuple(np.full_like(times, sigma)))
    )
    box = TransitCandidate(orbit.period_days + 0.0002, epoch - 0.002, k * k * 0.95)
    return curve, box, orbit, config


def trial(i: int) -> Row:
    curve, box, orbit, config = inputs(i)
    seed = 10000000 + i
    tess, red, sparse = bool(i & 1), bool(i & 2), bool(i & 4)
    fit = fit_transit(curve, box, 0.94 * orbit.duration_hours, config)
    row = summarize(fit)
    row.update(
        seed=seed,
        mission="TESS" if tess else "Kepler",
        red=red,
        sparse=sparse,
        truth=asdict(orbit),
    )
    if fit.solution:
        row["bias"] = {name: row[name] - value for name, value in asdict(orbit).items()}
        row["covered"] = [
            abs(err) <= se
            for err, se in zip(row["bias"].values(), row["errors"], strict=False)
        ]
    return row


def report(rows: list[Row]) -> Row:
    converged = [r for r in rows if "bias" in r]
    usable = [r for r in converged if r["covered"]]
    radius = [
        abs(r["bias"]["radius_ratio"]) / r["truth"]["radius_ratio"] for r in converged
    ]
    return dict(
        total=len(rows),
        converged=len(converged),
        with_covariance=len(usable),
        improved_rms=sum(r["rms_ppm"] < r["box_rms_ppm"] for r in converged),
        median_relative_radius_error=float(np.median(radius)),
        coverage=np.mean([r["covered"] for r in usable], axis=0).tolist()
        if usable
        else [],
        warnings=sum(bool(r["warnings"]) for r in converged),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial, range(96)))
    groups = {
        "all": rows,
        "white": [r for r in rows if not r["red"]],
        "correlated": [r for r in rows if r["red"]],
        "grazing": [r for r in rows if r["truth"]["impact"] > 1],
        "sparse": [r for r in rows if r["sparse"]],
        "TESS": [r for r in rows if r["mission"] == "TESS"],
        "Kepler": [r for r in rows if r["mission"] == "Kepler"],
    }
    print(
        json.dumps(
            dict(summary={k: report(v) for k, v in groups.items()}, trials=rows),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
