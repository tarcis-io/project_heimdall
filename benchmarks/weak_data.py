"""Independent populations. Synthetic truth is available only to scoring."""

import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np

from heimdall.core import CircularTransit, LightCurve, TimingReference
from heimdall.engine import NumericalCurve, normalize, preprocess
from heimdall.worker import read_fits

from .discovery_data import PIN as OLD
from .discovery_data import data
from .multisignal_data import Job
from .physical import CONFIG
from .physical_injections import Vector, strip_flux
from .recovery import ROOT

PIN = ROOT / "v15_3"
PLAN = json.loads((PIN / "plan.json").read_text())
PRODUCTS = json.loads((PIN / "products.json").read_text())
JOBS = tuple((k, i) for k, n in PLAN["counts"].items() for i in range(n))
REPLAY = [
    r
    for r in map(json.loads, (OLD / "trials.jsonl").read_text().splitlines())
    if r["kind"] in ("shallow", "pair", "three")
]


@dataclass(frozen=True)
class Sample:
    curve: NumericalCurve
    seconds: float
    refs: tuple[TimingReference, ...]
    tags: tuple[str, ...]
    profile: Vector | None = None
    original: Vector | None = None


@lru_cache(maxsize=4)
def archive(i: int) -> tuple[NumericalCurve, float]:
    item = PRODUCTS[i]
    path = ROOT.parent / item["path"]
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Archive digest mismatch")
    raw = read_fits(path)
    if raw.target.catalog_id != item["id"]:
        raise ValueError("Unexpected target")
    return NumericalCurve(normalize(preprocess(raw)).curve), raw.exposure_seconds


def sample(job: Job) -> Sample:
    kind, i = job
    rng = np.random.default_rng(
        PLAN["seed"] + 10000 * list(PLAN["counts"]).index(kind) + i
    )
    if kind in ("multiple", "replay"):
        k, j = (
            ("quarters" if i >= 2 else "sectors", i % 2)
            if kind == "multiple"
            else (REPLAY[i]["kind"], REPLAY[i]["index"])
        )
        name, curve, cfg, _, refs, labels = data((k, j))
        seconds = cfg.physical.exposure_seconds
        if not seconds:
            seconds = curve.segments[0].report.observation.exposure_seconds
        return Sample(curve, seconds, refs, (name, *labels))
    if kind in ("injection", "native"):
        host = i % 40
        base, seconds = archive(host)
        item = PRODUCTS[host]
        tags = (item["mission"], item["id"])
        if kind == "native":
            return Sample(base, seconds, (), tags)
        label = ("central", "grazing", "shallow", "central", "grazing")[i // 40 % 5]
        period = rng.uniform(2.5, 3.5)
        x = CircularTransit(
            period,
            float(base.times[0] + period * rng.uniform(0.25, 0.65)),
            0.022 if label == "shallow" else 0.08,
            1.01 if label == "grazing" else 0.4,
            9,
        )
        strip = strip_flux(x, base.times - x.epoch_bjd_tdb, seconds, CONFIG.limb, 0)
        return Sample(
            base.with_fluxes(tuple(base.fluxes * strip)),
            seconds,
            (TimingReference(period, x.epoch_bjd_tdb, x.duration_hours),),
            (*tags, label),
            strip,
            base.fluxes * strip,
        )
    cadence = 600 if i % 2 else 1800
    seconds = 0.9 * cadence
    t = np.arange(0.0, 24 if i & 4 else 30, cadence / 86400)
    if i & 8:
        t = t[abs(t - 11) > 0.35]
    red = bool(i & 2)
    noise = rng.normal(0, 0.0002, len(t))
    if red:
        noise = np.convolve(noise, [0.5] * 4, mode="same")
    y = 1 + noise + 0.00015 * np.sin(2 * t + rng.uniform(0, 6))
    if i & 16:
        y[t > 14] += 0.00018
    t += 2457000
    n = {
        "single": 1,
        "secondary": 2,
        "tertiary": 3,
        "transfer": 2,
        "residual": 1,
        "peer_null": 1,
        "four": 4,
    }.get(kind, 0)
    mode = ("ordinary", "overlap", "near_resonance")[i % 3] if n > 1 else "ordinary"
    orbits: list[CircularTransit] = []
    profile = None
    for j in range(n):
        period = rng.uniform(2.5, 3.5) if n == 1 else rng.uniform(1.8, 2.2) + 1.65 * j
        if mode == "near_resonance" and j == 1:
            period = orbits[0].period_days * 2 * rng.uniform(0.995, 1.005)
        epoch = 2457000 + period * rng.uniform(0.2, 0.7)
        if j == 1 and mode == "overlap":
            epoch = orbits[0].epoch_bjd_tdb + 0.012
        k = (0.075, 0.05, 0.04, 0.035)[j]
        if j == n - 1 and kind in ("single", "secondary", "tertiary", "transfer"):
            k = rng.uniform(0.018, 0.023)
        orbit = CircularTransit(period, epoch, k, 0.3, 9 + j)
        orbits.append(orbit)
        profile = strip_flux(orbit, t - epoch, seconds, CONFIG.limb, 0)
        y *= profile
    curve = NumericalCurve(
        LightCurve(tuple(t), tuple(y / np.median(y)), (0.0002,) * len(t))
    )
    refs = tuple(
        TimingReference(x.period_days, x.epoch_bjd_tdb, x.duration_hours)
        for x in orbits
    )
    return Sample(
        curve,
        seconds,
        refs,
        ("red" if red else "white", mode, str(cadence)),
        profile,
        y,
    )
