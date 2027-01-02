"""Frozen observation recipes. Only the scorer uses the supplied references."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from heimdall.core import (
    Cadence,
    CircularTransit,
    DataProvenance,
    FluxColumn,
    Mission,
    RawObservation,
    Target,
    TimingReference,
)
from heimdall.worker import read_fits

from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import Row
from .recovery import ROOT

PIN = ROOT / "v16"
PLAN = json.loads((PIN / "plan.json").read_text())
ARCHIVE = json.loads((ROOT / "v1/products.json").read_text())
MULTIPLE = json.loads((ROOT / "v15_2/products.json").read_text())
CASES = (
    *(f"catalog-{i}" for i in PLAN["catalog"]),
    *(f"multiple-{i}" for i in PLAN["multiple"]),
    *(
        f"injection-{i}-{kind}"
        for i in PLAN["injection_hosts"]
        for kind in PLAN["injections"]
    ),
    *(f"noise-{i}" for i in range(PLAN["controls"])),
    "short-1",
    "invalid-1",
)


@dataclass(frozen=True)
class Case:
    name: str
    products: tuple[RawObservation, ...]
    refs: tuple[TimingReference, ...] = ()
    orbits: tuple[CircularTransit, ...] = ()


def checked(path: Path, item: Row) -> RawObservation:
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Observation checksum changed")
    return read_fits(path)


def sample(key: str) -> Case:
    kind, index, *scenario = key.split("-")
    i = int(index)
    if kind == "multiple":
        host = MULTIPLE[i]
        return Case(
            host["name"],
            tuple(checked(ROOT.parent / q["path"], q) for q in host["files"]),
            tuple(TimingReference(*v) for v in host["references"]),
        )
    if kind == "noise":
        rng = np.random.default_rng(PLAN["seed"] + i)
        t = np.arange(0.0, 24.0, 1 / 48)
        noise = rng.normal(0, 0.0002, len(t))
        if i % 2:
            noise = np.convolve(noise, [0.5] * 4, mode="same")
        rows = tuple(
            Cadence(float(t0 + 2457000), float(1 + y), 0.0002, 0)
            for t0, y in zip(t, noise, strict=True)
        )
        return Case(
            "red" if i % 2 else "white",
            (
                RawObservation(
                    Target(Mission.KEPLER, key),
                    DataProvenance(key, str(PLAN["seed"] + i)),
                    1,
                    25,
                    "simulation",
                    FluxColumn.PDCSAP,
                    1800.0,
                    1620.0,
                    rows,
                ),
            ),
        )
    item = ARCHIVE[i]
    path = next((ROOT.parent / "tests/fixtures").rglob(item["filename"]))
    raw = checked(path, item)
    if kind == "invalid":
        return Case(key, (raw, raw))
    if kind == "short":
        return Case(key, (replace(raw, rows=raw.rows[400:430]),))
    if kind == "catalog":
        return Case(
            item["target"],
            (raw,),
            tuple(
                TimingReference(t["period_days"], t["midpoint_jd"], t["duration_hours"])
                for t in item["reference_transits"]
            ),
        )
    t = np.asarray([r.time_bjd_tdb for r in raw.rows])
    finite = np.isfinite(t)
    start = float(np.min(t[finite]))
    label = scenario[0]
    epochs = [
        (
            2.717,
            start + 0.82,
            0.022 if label == "shallow" else 0.08,
            1.01 if label == "grazing" else 0.4,
        )
    ]
    if label == "near_resonance":
        epochs.append((5.448, start + 1.73, 0.032, 0.35))
    factors = np.ones(len(t))
    refs = []
    orbits = []
    for p, e, k, b in epochs:
        x = CircularTransit(p, e, k, b, 9)
        strip = strip_flux(x, t[finite] - e, raw.exposure_seconds, CONFIG.limb, 0)
        factors[finite] *= strip
        refs.append(TimingReference(p, e, x.duration_hours))
        orbits.append(x)
    injected = replace(
        raw,
        rows=tuple(
            replace(r, flux=float(r.flux * f))
            for r, f in zip(raw.rows, factors, strict=True)
        ),
    )
    return Case(item["target"], (injected,), tuple(refs), tuple(orbits))
