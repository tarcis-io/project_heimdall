"""Frozen campaign manifests and independently randomized within-star blocks."""

import argparse
import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from heimdall.core import (
    CircularTransit,
    Mission,
    StudySplit,
    Target,
    TimingReference,
    digest,
)
from heimdall.engine import normalize, preprocess
from heimdall.worker import Product, fetch_product

from .certify_bayes import PIN, PLAN
from .physical import CONFIG
from .physical_injections import strip_flux
from .recovery import ROOT
from .science_inputs import Case, sample
from .study_inputs import NULLS, Trial, generate, inventory, verify

LEGACY = ROOT / "v16_1/products.json"


def freeze(requests: Path, output: Path, cache: Path) -> None:
    """Pin exact MAST filenames, resolving them only through the archive adapter."""
    records = []
    for q in json.loads(requests.read_text()):
        product = Product(
            Target(Mission(q["mission"]), q["id"]), q["filename"], q.get("sector")
        )
        raw = fetch_product(product, cache, expected_sha256=q.get("sha256"))
        flux = normalize(preprocess(raw)).curve.fluxes
        records.append(
            dict(
                id=raw.target.catalog_id,
                mission=raw.target.mission,
                window=raw.sector_or_quarter,
                url=product.url,
                path=str((cache / product.filename).resolve()),
                sha256=raw.provenance.revision,
                references=q.get("references", []),
                noise_ppm=float(np.median(abs(np.diff(flux))) * 1e6),
            )
        )
    inventory(records)
    with output.open("x") as f:
        print(json.dumps(records, indent=2, allow_nan=False), file=f)


def frozen() -> None:
    verify()
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        checksum, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Phase 16.1 changed: {path}")


def stream(host: str, axis: str) -> np.random.Generator:
    return np.random.default_rng(int(digest(f"{PLAN['seed']}:{host}:{axis}")[:16], 16))


@dataclass(frozen=True)
class Recipe:
    job: Trial
    shallow: bool
    grazing: bool
    period_bin: int
    noise: str
    gap: bool
    overlap: bool
    resonant: bool
    diluted: bool


def block(host: str, count: int) -> list[tuple[int, ...]]:
    """Each host sees every depth class and period range, in independent order."""
    axes = []
    for name, levels in (
        ("depth", 2),
        ("geometry", 3),
        ("period", 3),
        ("noise", len(NULLS)),
        ("gap", 4),
        ("overlap", 3),
        ("resonance", 2),
        ("dilution", 2),
    ):
        rng = stream(host, name)
        # Randomize which level gets a spare draw in an incomplete block.
        labels = rng.permutation(levels)
        axes.append(rng.permutation(labels[np.arange(count) % levels]).tolist())
    return list(zip(*axes, strict=True))


def design(tier: str, manifest: Path, *, unseal: bool = False) -> list[Recipe]:
    budget = PLAN["tiers"][tier]
    products = json.loads(manifest.read_text())
    stars = inventory(products)
    if tier == "offline" and products != json.loads(LEGACY.read_text()):
        raise ValueError("Offline is reserved for the regression fixtures")
    if tier == "pilot" and products != json.loads((PIN / "products.json").read_text()):
        raise ValueError("Unexpected pilot inventory")
    forbidden = {
        s["host"]
        for p in (LEGACY, PIN / "products.json")
        for s in inventory(json.loads(p.read_text()))
    }
    if tier not in ("offline", "pilot") and any(s["host"] in forbidden for s in stars):
        raise ValueError("Previously inspected target")
    if any(
        sum(s["host"].startswith(m + ":") for s in stars) < budget["stars"] // 2
        for m in ("Kepler", "TESS")
    ):
        raise ValueError("Insufficient independent stars per mission")
    jobs = []

    def add(job: Trial, a: tuple[int, ...]) -> None:
        d, g, p, n, gap, overlap, res, dil = a
        jobs.append(
            Recipe(
                job,
                bool(d),
                g == 0,
                p,
                NULLS[n],
                gap == 0,
                overlap == 0,
                bool(res),
                bool(dil),
            )
        )

    for star in stars:
        host = star["host"]
        split = StudySplit.DEVELOPMENT if tier == "offline" else star["split"]
        if (split == StudySplit.HOLDOUT) != unseal:
            continue
        for f in star["files"]:
            if (
                sha256((ROOT.parent / f["path"]).read_bytes()).hexdigest()
                != f["sha256"]
            ):
                raise ValueError("FITS checksum mismatch")
        levels = block(host, budget["replicates"])
        for kind in ("native", "inverted", "randomized"):
            if kind == "native" or int(digest(host)[:4], 16) % 4 == 0:
                add(Trial(kind, 0, host, split, star), levels[0])
        for i, axis in enumerate(levels):
            add(Trial("real", i, host, split, star, paired=i == 0), axis)
    for kind in ("single", "multi", "null", "binary", "primary"):
        count = budget[kind]
        prefix = f"{tier}:{kind}"
        splits = stream(prefix, "split").permutation(np.arange(count) % 4)
        for i, axis in enumerate(block(prefix, count)):
            split = list(StudySplit)[int(splits[i])]
            if (split == StudySplit.HOLDOUT) == unseal:
                add(Trial(kind, i, f"{prefix}:{i}", split, paired=i % 10 == 0), axis)
    if not jobs:
        raise ValueError("No trials in selected partition")
    return jobs


def population(recipe: Recipe) -> tuple[Case, Case]:
    job = recipe.job
    if job.product:
        base = generate(replace(job, kind="native"))
        if job.kind != "real":
            return base, generate(job)
    else:
        raw = sample("noise-0").products[0]
        t = np.arange(len(raw.rows)) / 48
        rng = stream(job.host, "flux")
        y = rng.normal(0, 0.0002, len(t))
        if recipe.noise == "red":
            y = np.convolve(y, [0.5] * 4, mode="same")
        elif recipe.noise == "activity":
            y += 0.001 * np.sin(t * 2 * np.pi / rng.uniform(2, 6) + 0.6 * np.sin(t / 5))
        elif recipe.noise == "flare":
            y += 0.01 * np.exp(-np.mod(t, rng.uniform(3, 7)) * 20)
        elif recipe.noise == "jump":
            y[t > rng.uniform(5, 19)] += 0.003
        rows = tuple(
            replace(r, flux=1 + float(y[i]))
            for i, r in enumerate(raw.rows)
            if not recipe.gap or not 400 <= i < 448
        )
        base = Case(
            job.host,
            (replace(raw, target=replace(raw.target, catalog_id=job.host), rows=rows),),
        )
        if job.kind == "null":
            return base, base
    key = f"{job.host}:{job.index}"
    start = min(
        r.time_bjd_tdb
        for raw in base.products
        for r in raw.rows
        if np.isfinite(r.time_bjd_tdb)
    )
    edges = (0.71, 1.8, 3.5, 6.0 if job.kind == "multi" else 15.0)
    p = float(
        stream(key, "period").uniform(
            edges[recipe.period_bin], edges[recipe.period_bin + 1]
        )
    )
    e = start + float(stream(key, "epoch").uniform(0, p))
    k = (
        float(np.sqrt(stream(key, "radius").uniform(50, 500) / 1e6))
        if recipe.shallow
        else float(stream(key, "radius").uniform(0.035, 0.085))
    )
    if job.kind in ("multi", "primary"):
        k = 0.08
    if job.kind == "binary":
        k = 0.18
    b = 1.0 if recipe.grazing else float(stream(key, "impact").uniform(0.05, 0.82))
    orbits = [CircularTransit(p, e, k, b, 4.2 * p ** (2 / 3))]
    if job.kind == "multi":
        q = p * (2.005 if recipe.resonant else 1.68)
        orbits.append(
            CircularTransit(
                q, e + (0 if recipe.overlap else 0.72), 0.018, 0.4, 4.2 * q ** (2 / 3)
            )
        )
    modified = []
    for raw in base.products:
        times = np.array([r.time_bjd_tdb for r in raw.rows])
        ok = np.isfinite(times)
        scale = np.ones(len(times))
        for x in orbits:
            f = strip_flux(
                x, times[ok] - x.epoch_bjd_tdb, raw.exposure_seconds, CONFIG.limb, 0.0
            )
            if job.kind == "binary":
                secondary = strip_flux(
                    x, times[ok] - e - p / 2, raw.exposure_seconds, CONFIG.limb, 0.0
                )
                f = 1 + ((f - 1) + 0.45 * (secondary - 1)) * (
                    0.08 if recipe.diluted else 1.0
                )
            scale[ok] *= f
        modified.append(
            replace(
                raw,
                rows=tuple(
                    replace(r, flux=float(r.flux * v))
                    for r, v in zip(raw.rows, scale, strict=True)
                ),
            )
        )
    if job.kind == "binary":
        orbits = []
    return base, Case(
        job.host,
        tuple(modified),
        tuple(
            TimingReference(x.period_days, x.epoch_bjd_tdb, x.duration_hours)
            for x in orbits
        ),
        tuple(orbits),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache/162-archive")
    freeze(**vars(parser.parse_args()))
