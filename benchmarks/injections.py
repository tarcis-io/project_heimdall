"""Blind BLS controls on real sampling. Each seed shares noise across injections."""

import argparse
import json
from dataclasses import replace
from math import asin, isfinite, pi, sqrt

import numpy as np

from heimdall.core import RawObservation
from heimdall.worker import read_fits

from .detection import Truth, run
from .noise_aware import Vector, normalized
from .recovery import ROOT


def circular(
    period: float, epoch: float, ppm: float, density: float, impact: float = 0.3
) -> Truth:
    """Uniform disk depth and circular first-to-fourth contact time, SI density."""
    if (
        not all(map(isfinite, (period, epoch, ppm, density, impact)))
        or min(period, ppm, density) <= 0
    ):
        raise ValueError("Invalid orbit")
    k = sqrt(ppm * 1e-6)
    a = (6.67430e-11 * density * (period * 86400) ** 2 / (3 * pi)) ** (1 / 3)
    if k >= 1 or not 0 <= impact <= 1 - k or a <= 1 + k:
        raise ValueError("Require a detached, non-grazing orbit")
    duration = (
        24 * period / pi * asin(sqrt(((1 + k) ** 2 - impact**2) / (a * a - impact**2)))
    )
    return Truth("circular", period, epoch, duration, ppm / 10000)


def profile(t: Vector, truth: Truth, exposure_seconds: float) -> Vector:
    """Integrate a periodic box at nine midpoints within each exposure."""
    period = truth.period_days
    offsets = np.arange(-4, 5) * exposure_seconds / (9 * 86400)
    phase = (
        t[:, None] - truth.midpoint_jd + offsets + period / 2
    ) % period - period / 2
    return np.asarray(
        (abs(phase) < truth.duration_hours / 48).mean(axis=1)
        * truth.depth_percent
        / 100,
        dtype=float,
    )


def control(
    raw: RawObservation,
    seed: int,
    correlated: bool,
    *,
    white_ppm: float = 200.0,
    red_ppm: float = 100.0,
    lag_hours: float = 6.0,
) -> RawObservation:
    rng = np.random.default_rng(seed)
    t = np.array([r.time_bjd_tdb for r in raw.rows])
    y = 1 + rng.normal(0, white_ppm / 1e6, len(t))
    if correlated:
        # A stationary exponential process with actual gap lengths.
        red = rng.normal(0, red_ppm / 1e6, len(t))
        for i, dt in enumerate(np.diff(t), 1):
            coeff = np.exp(-abs(dt) * 24 / lag_hours) if isfinite(dt) else 0.0
            red[i] = red[i - 1] * coeff + sqrt(1 - coeff**2) * red[i]
        y += red
    return replace(
        raw,
        rows=tuple(
            replace(r, flux=float(v), error=white_ppm / 1e6)
            if isfinite(r.flux)
            and r.error is not None
            and isfinite(r.error)
            and r.error > 0
            else r
            for r, v in zip(raw.rows, y, strict=True)
        ),
    )


def archive_trials() -> None:
    fixtures = ROOT.parent / "tests" / "fixtures"
    for item in json.loads((fixtures / "manifest.json").read_text())["fixtures"]:
        if item["target"] not in ("16 Cyg A", "pi Men"):
            continue
        raw = read_fits(fixtures / item["path"])
        t = np.array([r.time_bjd_tdb for r in raw.rows])
        original = normalized(raw)
        for p, rho in ((5.21, 220.0), (10.33, 55.0)):
            for ppm in (100.0, 1000.0):
                truth = circular(p, float(original.times[0]) + 1.31, ppm, rho)
                injected = normalized(raw, profile(t, truth, raw.exposure_seconds))
                loss = profile(original.times, truth, raw.exposure_seconds)
                run(injected, (truth,), item["target"], paired=(original, loss))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    if parser.parse_args().archive:
        archive_trials()
        return
    item = json.loads((ROOT / "v1" / "products.json").read_text())[0]
    raw = read_fits(ROOT.parent / "tests" / "fixtures" / "kepler" / item["filename"])
    t = np.array([r.time_bjd_tdb for r in raw.rows])
    for seed in (7, 17):
        epoch = float(np.nanmin(t)) + seed / 13
        for correlated in (False, True):
            label = f"{'red' if correlated else 'white'}-{seed}"
            base = control(raw, seed, correlated)
            run(normalized(base), (), label + "-null")
            for p, rho in ((1.37, 1400.0), (5.21, 220.0), (10.33, 55.0)):
                for ppm in (100.0, 1000.0):
                    truth = circular(p, epoch, ppm, rho)
                    run(
                        normalized(base, profile(t, truth, raw.exposure_seconds)),
                        (truth,),
                        label,
                    )
    # Kept separate from the circular suite. The box exceeds the duty limit.
    stress = Truth("stress", 1.5, epoch, 12.0, 0.1)
    run(normalized(base, profile(t, stress, raw.exposure_seconds)), (stress,), "stress")


if __name__ == "__main__":
    main()
