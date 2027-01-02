"""Independent test inputs for paired system recovery. Truth stays with the scorer."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np

from heimdall.core import (
    CircularTransit,
    LightCurve,
    MultiSignalConfig,
    TimingReference,
)
from heimdall.engine import NumericalCurve, ResidualSearch, normalize, preprocess
from heimdall.worker import read_fits

from .multisignal_data import JOBS as ORIGINAL
from .multisignal_data import Job, TrialInput, prepare
from .physical import CONFIG
from .physical_injections import strip_flux
from .recovery import ROOT

PIN = ROOT / "v15_1"
PLAN = json.loads((PIN / "plan.json").read_text())
NEW = tuple((k, i) for k, n in PLAN["counts"].items() for i in range(n))
JOBS = (*ORIGINAL, *NEW)


def sample(job: Job) -> TrialInput:
    kind, i = job
    if job in ORIGINAL:
        return prepare(job)
    if kind in ("pair", "three"):
        return prepare(("double", 300 + i) if kind == "pair" else ("triple", 200 + i))
    rng = np.random.default_rng(
        PLAN["seed"] + 1000 * list(PLAN["counts"]).index(kind) + i
    )
    settings = MultiSignalConfig()
    refs: tuple[TimingReference, ...] = ()
    if kind in ("shallow", "noise", "four"):
        cadence = 600 if i % 2 else 1800
        seconds = 0.9 * cadence
        settings = replace(
            settings,
            physical=replace(
                CONFIG, exposure_seconds=seconds, samples=3, profile=False
            ),
        )
        t = np.arange(0, 24, cadence / 86400)
        if i & 4:
            t = t[abs(t - 10) > 0.25]
        noise = rng.normal(0, 0.0002, len(t))
        if i & 2:
            noise = np.convolve(noise, [0.5] * 4, mode="same")
        flux = 1 + noise + 0.00015 * np.sin(2 * t)
        t += 2457000
        tags: tuple[str, ...] = ("red" if i & 2 else "white",)
        orbits: list[CircularTransit] = []
        if kind == "four":
            p = rng.uniform(1.85, 2.25)
            q = 2 * p * rng.uniform(0.996, 1.004) if i % 2 else rng.uniform(3, 4)
            for j, (period, k) in enumerate(
                zip(
                    (p, q, rng.uniform(4.6, 5.6), rng.uniform(6, 7.2)),
                    (0.085, 0.05, 0.04, 0.035),
                    strict=True,
                )
            ):
                epoch = 2457000 + rng.uniform(0.2, 0.7) * period
                if j == 1 and not i % 2:
                    epoch = orbits[0].epoch_bjd_tdb + 0.01
                orbits.append(CircularTransit(period, epoch, k, 0.3, 9 + j))
            tags += ("near_resonance" if i % 2 else "overlap",)
        elif kind == "shallow":
            orbits.append(
                CircularTransit(
                    rng.uniform(2.5, 3.5), 2457000 + rng.uniform(0.5, 2), 0.02, 0.25, 9
                )
            )
        for x in orbits:
            flux *= strip_flux(x, t - x.epoch_bjd_tdb, seconds, CONFIG.limb, 0)
        refs = tuple(
            TimingReference(x.period_days, x.epoch_bjd_tdb, x.duration_hours)
            for x in orbits
        )
        curve = NumericalCurve(LightCurve(tuple(t), tuple(flux), (0.0002,) * len(t)))
        name = kind
    else:
        products = json.loads((PIN / "products.json").read_text())
        item = products[{"quarters": 10, "single_control": 12}.get(kind, 0) + i % 10]
        reports = []
        for file in item["files"]:
            path = ROOT.parent / file["path"]
            if sha256(path.read_bytes()).hexdigest() != file["sha256"]:
                raise ValueError("Changed observation")
            raw = read_fits(path)
            if raw.target.catalog_id != item["id"]:
                raise ValueError("Wrong archive target")
            reports.append(preprocess(raw))
        curve = NumericalCurve(normalize(reports[0], *reports[1:]).curve)
        name = item["name"]
        tags = (item["mission"],)
        if kind == "holdout":
            period = rng.uniform(2.5, 3.5)
            grazing = i // 10 % 2
            x = CircularTransit(
                period,
                float(curve.times[0] + period * rng.uniform(0.25, 0.65)),
                0.08,
                1.01 if grazing else 0.5,
                9,
            )
            y = strip_flux(
                x, curve.times - x.epoch_bjd_tdb, raw.exposure_seconds, CONFIG.limb, 0
            )
            curve = curve.with_fluxes(tuple(curve.fluxes * y))
            refs = (TimingReference(period, x.epoch_bjd_tdb, x.duration_hours),)
            tags += ("grazing" if grazing else "central",)
        else:
            refs = tuple(TimingReference(*p) for p in item["references"])
    return name, curve, settings, ResidualSearch().search(curve, settings), refs, tags
