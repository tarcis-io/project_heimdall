"""No truth or catalog ephemeris enters the search or removal strategies."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np

from heimdall.core import (
    CircularTransit,
    LightCurve,
    MultiSignalConfig,
    ScientificReview,
    TimingReference,
)
from heimdall.engine import NumericalCurve
from heimdall.engine.multisignal import ResidualSearch
from heimdall.worker import read_fits

from .eligibility_data import sample
from .noise_aware import normalized
from .physical import CONFIG
from .physical_injections import strip_flux
from .recovery import ROOT

PIN = ROOT / "v15"
PLAN = json.loads((PIN / "plan.json").read_text())
PRODUCTS = json.loads((PIN / "products.json").read_text())
type Job = tuple[str, int]
type TrialInput = tuple[
    str,
    NumericalCurve,
    MultiSignalConfig,
    ScientificReview,
    tuple[TimingReference, ...],
    tuple[str, ...],
]
JOBS = tuple((kind, i) for kind, count in PLAN["counts"].items() for i in range(count))


def baseline_job(job: Job) -> Job:
    kind, i = job
    if kind == "single":
        return (
            ("resolved", i)
            if i < 100
            else ("shallow", i - 100)
            if i < 200
            else ("grazing", i - 200)
        )
    return job


def prepare(job: Job) -> TrialInput:
    kind, i = job
    settings = MultiSignalConfig()
    if kind not in ("double", "triple", "catalog"):
        key, j = baseline_job(job)
        name, curve, review, truth = sample((key, j))
        if key in ("resolved", "shallow", "grazing", "null"):
            settings = replace(
                settings,
                physical=replace(
                    CONFIG,
                    exposure_seconds=540.0 if j % 2 else 1620.0,
                    samples=3,
                    profile=False,
                ),
            )
        return (
            name,
            curve,
            settings,
            review,
            (TimingReference(*truth),) if truth else (),
            (key,),
        )
    if kind == "catalog":
        item = PRODUCTS[i]
        path = ROOT.parent / "tests/fixtures/multisignal" / item["filename"]
        if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Invalid Kepler product")
        raw = read_fits(path)
        if raw.target.catalog_id != item["id"]:
            raise ValueError("Unexpected Kepler target")
        curve = normalized(raw)
        refs = tuple(
            TimingReference(p["period_days"], p["epoch_bjd_tdb"], p["duration_hours"])
            for p in item["planets"]
        )
        return (
            item["planets"][0]["name"].split()[0],
            curve,
            settings,
            ResidualSearch().search(curve, settings),
            refs,
            ("catalog",),
        )
    rng = np.random.default_rng(PLAN["seed"] + i + (1000 if kind == "triple" else 0))
    cadence = 600 if i % 2 else 1800
    seconds = 0.9 * cadence
    settings = replace(
        settings,
        physical=replace(CONFIG, exposure_seconds=seconds, samples=3, profile=False),
    )
    p = rng.uniform(2.15, 3.1)
    q = p * rng.uniform(1.985, 2.015) if i % 5 == 0 else rng.uniform(3.6, 5.9)
    t = np.arange(0, 24, cadence / 86400)
    if i & 4:
        t = t[abs(t - 10) > 0.25]
    noise = rng.normal(0, 0.0002, len(t))
    if i & 2:
        noise = np.convolve(noise, [0.5] * 4, mode="same")
    flux = 1.0 + noise + 0.00015 * np.sin(2 * t)
    t = t + 2457000
    epoch = float(t[0] + p * rng.uniform(0.2, 0.7))
    second = epoch + 0.01 if i % 5 == 1 else float(t[0] + q * rng.uniform(0.15, 0.8))
    label = ("grazing", "shallow", "resolved")[i % 3]
    k, b = {"grazing": (0.08, 1.01), "shallow": (0.022, 0.3), "resolved": (0.05, 0.45)}[
        label
    ]
    orbits = [
        CircularTransit(p, epoch, 0.085, 0.3, 9.0),
        CircularTransit(q, second, k, b, 11.0),
    ]
    if kind == "triple":
        orbits.append(
            CircularTransit(
                rng.uniform(6.1, 7.5),
                float(t[0] + rng.uniform(0.6, 4)),
                0.04,
                0.5,
                13.0,
            )
        )
    for orbit in orbits:
        flux *= strip_flux(orbit, t - orbit.epoch_bjd_tdb, seconds, CONFIG.limb, 0)
    curve = NumericalCurve(LightCurve(tuple(t), tuple(flux), (0.0002,) * len(t)))
    refs = tuple(
        TimingReference(o.period_days, o.epoch_bjd_tdb, o.duration_hours)
        for o in orbits
    )
    tags = (
        label,
        ("near_resonance", "overlap", "ordinary", "ordinary", "ordinary")[i % 5],
        "red" if i & 2 else "white",
    )
    return kind, curve, settings, ResidualSearch().search(curve, settings), refs, tags
