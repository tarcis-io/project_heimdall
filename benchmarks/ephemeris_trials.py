"""Frozen 12.1 experiments. Simulation truth is used only for generation and scoring."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import ceil

import numpy as np

from heimdall.core import (
    CircularTransit,
    LightCurve,
    TimingConfig,
    TransitAssessment,
    TransitCandidate,
)
from heimdall.engine import (
    NumericalCurve,
    assess_transit,
    characterize_transit,
    measure_events,
    refine_ephemeris,
)

from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import FAST, Row
from .recovery import ROOT
from .umbrella_validation import SCREEN, injection, observation

PIN = ROOT / "v12_1"
PLAN = json.loads((PIN / "plan.json").read_text())
SIZES = {
    "resolved": 256,
    "grazing": 256,
    "boundary": 208,
    "red": 256,
    "null": 500,
    "archive": 20,
    "injection": 200,
}
JOBS = [(group, i) for group, size in SIZES.items() for i in range(size)]


def simulated(group: str, i: int) -> Row:
    seed = 12100000 + 10000 * list(SIZES).index(group) + i
    rng = np.random.default_rng(seed)
    cadence, exposure, sigma = (
        (120.0, 95.04, 0.0006) if i % 2 else (1765.46, 1625.35, 0.00016)
    )
    k = rng.uniform(0.05, 0.115)
    b = {
        "resolved": rng.uniform(0.15, 0.65),
        "grazing": 1 - k + rng.uniform(0.01, 1.2 * k),
        "boundary": 1 - k + rng.uniform(-0.01, 0.01),
        "red": rng.uniform(0.1, 1.01),
        "null": 0.5,
    }[group]
    orbit = CircularTransit(
        rng.uniform(2.6, 3.5), 2457001 + rng.uniform(0, 0.4), k, b, rng.uniform(7, 11)
    )
    t = np.arange(2457000.0, 2457021.0, cadence / 86400)
    noise = rng.normal(0, sigma, len(t))
    if group == "red" or (group == "null" and i % 4 < 2):
        noise = np.convolve(noise, [0.5] * 4, mode="same")
    cfg = replace(CONFIG, exposure_seconds=exposure, samples=3, profile=False)
    if group == "null":
        # No injected or astrophysical signal. Test a pre-specified template.
        curve = NumericalCurve(
            LightCurve(tuple(t), tuple(1 + noise), (sigma,) * len(t))
        )
        events = measure_events(curve, orbit, cfg, TimingConfig(seed=seed))
        return dict(
            group=group, index=i, accepted=sum(e.reason is None for e in events)
        )
    flux = strip_flux(orbit, t - orbit.epoch_bjd_tdb, exposure, cfg.limb, 0)
    curve = NumericalCurve(LightCurve(tuple(t), tuple(flux + noise), (sigma,) * len(t)))
    box = TransitCandidate(
        orbit.period_days + 0.0002, orbit.epoch_bjd_tdb - 0.002, k * k
    )
    source = assess_transit(curve, box, orbit.duration_hours, cfg, FAST)
    return score(
        group, i, curve, source, orbit, "TESS-like" if i % 2 else "Kepler-like"
    )


def score(
    group: str,
    i: int,
    curve: NumericalCurve,
    source: TransitAssessment,
    truth: CircularTransit | None,
    name: str,
) -> Row:
    result = refine_ephemeris(
        curve, characterize_transit(source), TimingConfig(seed=121000 + i)
    )
    used = [e for e in result.events if not e.reason]
    f = result.ephemeris
    row: Row = dict(
        group=group,
        index=i,
        name=name,
        fit=source.fit.status,
        state=result.state,
        flags=result.flags,
        total=len(result.events),
        used=len(used),
        available=f is not None,
        period=f.period_days if f else None,
        holdouts=[
            r.holdout_z for r in result.diagnostics.residuals if r.holdout_z is not None
        ]
        if result.diagnostics
        else [],
        forecasts={},
    )
    if truth and f:
        end = used[-1].cycle
        offset = (
            round((used[-1].predicted - truth.epoch_bjd_tdb) / truth.period_days) - end
        )
        horizons = {f"c{n}": n for n in PLAN["horizons_cycles"]}
        horizons.update(
            {f"d{days}": ceil(days / f.period_days) for days in PLAN["horizons_days"]}
        )
        for label, n in horizons.items():
            center, sigma = f.predict(end + n)
            actual = truth.epoch_bjd_tdb + (end + n + offset) * truth.period_days
            row["forecasts"][label] = [(center - actual) * 86400, sigma]
    return row


def trial(job: tuple[str, int]) -> Row:
    group, i = job
    if group == "archive":
        name, kind, curve, source, truth, _ = observation(i + 756, SCREEN)
        role = {
            5: "eclipsing_binary",
            9: "eclipsing_binary",
            17: "unmodified",
            18: "known_signal",
        }.get(i, kind)
        return dict(score(group, i, curve, source, truth, name), role=role)
    if group == "injection":
        name, curve, source, truth = injection(776 + i)
        return score(group, i, curve, source, truth, name)
    return simulated(group, i)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("all", "synthetic", "real"), default="all")
    args = parser.parse_args()
    jobs = [
        job
        for job in JOBS
        if args.stage == "all"
        or (job[0] in ("archive", "injection")) == (args.stage == "real")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(trial, jobs):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
