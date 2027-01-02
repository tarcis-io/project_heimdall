"""Freeze paired 15.1 searches before exposing references to the scorer."""

import json
from hashlib import sha256

import numpy as np

from heimdall.core import (
    CircularTransit,
    MultiSignalConfig,
    SystemRecoveryResult,
    TimingReference,
)
from heimdall.engine import (
    MultiSignalStrategies,
    NumericalCurve,
    ResidualSearch,
    normalize,
    preprocess,
    search_adaptive,
)
from heimdall.worker import read_fits

from .multisignal_data import Job, TrialInput
from .multisignal_trials import Replay
from .physical import CONFIG
from .physical_injections import strip_flux
from .recovery import ROOT
from .system_data import sample

PIN = ROOT / "v15_2"
PLAN = json.loads((PIN / "plan.json").read_text())
JOBS = tuple((k, i) for k, n in PLAN["counts"].items() for i in range(n))
MISSES = tuple(
    r["index"]
    for r in map(json.loads, (ROOT / "v15_1/trials.jsonl").read_text().splitlines())
    if r["kind"] == "holdout" and not r["after"]
)
type Prepared = tuple[
    str, SystemRecoveryResult, tuple[TimingReference, ...], tuple[str, ...]
]


def data(job: Job) -> TrialInput:
    kind, i = job
    if kind == "calibration":
        return sample(("noise", 500 + i))
    if kind == "miss":
        return sample(("holdout", MISSES[i]))
    if kind not in ("injection", "native", "sectors", "quarters"):
        return sample(job)
    products = json.loads((PIN / "products.json").read_text())
    item = products[{"sectors": 20, "quarters": 22}.get(kind, 0) + i % 20]
    reports = []
    for product in item["files"]:
        path = ROOT.parent / product["path"]
        if sha256(path.read_bytes()).hexdigest() != product["sha256"]:
            raise ValueError("Archive file changed")
        raw = read_fits(path)
        if raw.target.catalog_id != item["id"]:
            raise ValueError("Archive ID mismatch")
        reports.append(preprocess(raw))
    curve = NumericalCurve(normalize(reports[0], *reports[1:]).curve)
    cfg = MultiSignalConfig()
    refs: tuple[TimingReference, ...] = ()
    tags: tuple[str, ...] = (item["mission"],)
    if kind == "injection":
        rng = np.random.default_rng(PLAN["seed"] + i)
        period = rng.uniform(2.5, 3.5)
        grazing = i // 20 % 2
        orbit = CircularTransit(
            period,
            float(curve.times[0] + period * rng.uniform(0.25, 0.65)),
            0.08,
            1.01 if grazing else 0.5,
            9,
        )
        profile = strip_flux(
            orbit,
            curve.times - orbit.epoch_bjd_tdb,
            raw.exposure_seconds,
            CONFIG.limb,
            0,
        )
        curve = curve.with_fluxes(tuple(curve.fluxes * profile))
        refs = (TimingReference(period, orbit.epoch_bjd_tdb, orbit.duration_hours),)
        tags += ("grazing" if grazing else "central",)
    elif kind in ("sectors", "quarters"):
        refs = tuple(TimingReference(*r) for r in item["references"])
    return item["name"], curve, cfg, ResidualSearch().search(curve, cfg), refs, tags


def prepare(job: Job) -> Prepared:
    name, curve, cfg, review, refs, tags = data(job)
    return (
        name,
        search_adaptive(
            curve, cfg, strategies=MultiSignalStrategies(search=Replay(curve, review))
        ),
        refs,
        tags,
    )
