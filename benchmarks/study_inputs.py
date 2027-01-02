"""Star-disjoint study design and pre-quality, exposure-integrated injections."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from heimdall.core import CircularTransit, StudySplit, TimingReference, digest

from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import Row
from .recovery import ROOT
from .science_inputs import Case, checked, sample

PIN = ROOT / "v16_1"
PLAN = json.loads((PIN / "protocol.json").read_text())
SPLITS = list(StudySplit)
NULLS = ("white", "red", "activity", "flare", "jump")


@dataclass(frozen=True)
class Trial:
    kind: str
    index: int
    host: str
    split: StudySplit
    product: Row | None = None
    paired: bool = False
    deep: bool = False

    @property
    def seed(self) -> int:
        return int(PLAN["seed"]) + int(
            digest(f"{self.kind}:{self.index}:{self.host}")[:12], 16
        )


def inventory(products: list[Row]) -> list[Row]:
    history = set(json.loads((PIN / "history.json").read_text()))
    seen: set[str] = set()
    grouped: dict[str, list[Row]] = {}
    for item in products:
        host = f"{item['mission']}:{item['id']}"
        if (
            item["mission"] not in ("Kepler", "TESS")
            or not np.isfinite(item["noise_ppm"])
            or item["noise_ppm"] < 0
        ):
            raise ValueError("Invalid mission or noise stratum")
        if host in history or item["sha256"] in seen:
            raise ValueError("Previously used host or duplicate product")
        seen.add(item["sha256"])
        grouped.setdefault(host, []).append(item)
    stars: list[Row] = []
    for host, files in sorted(grouped.items()):
        ordered = sorted(files, key=lambda x: x["sha256"])
        stars.append(
            dict(
                host=host,
                files=ordered,
                noise=float(np.median([x["noise_ppm"] for x in ordered])),
            )
        )
    for mission in ("Kepler", "TESS"):
        subset = sorted(
            (x for x in stars if x["host"].startswith(mission + ":")),
            key=lambda x: x["noise"],
        )
        for i in range(0, len(subset), 4):
            block = sorted(
                subset[i : i + 4], key=lambda x: digest(str(PLAN["seed"]) + x["host"])
            )
            for j, star in enumerate(block):
                star["split"] = SPLITS[j]
    return stars


def schedule(tier: str, manifest: Path) -> list[Trial]:
    budget = PLAN["tiers"][tier]
    stars = inventory(json.loads(manifest.read_text()))
    if len(stars) < budget["stars"] or any(
        sum(s["host"].startswith(m + ":") for s in stars) < budget["stars"] // 2
        for m in ("Kepler", "TESS")
    ):
        raise ValueError("Provide more independent stars from both missions")
    if tier != "offline":
        prior = {
            f"{x['mission']}:{x['id']}"
            for x in json.loads((PIN / "products.json").read_text())
        }
        if any(s["host"] in prior for s in stars):
            raise ValueError("Exclude offline regression stars from new studies")
    tasks = []
    for i, star in enumerate(stars):
        args = (star["host"], star["split"], star)
        first = (
            i == 0 or stars[i - 1]["host"].split(":")[0] != star["host"].split(":")[0]
        )
        tasks.append(
            Trial(
                "native", i, *args, paired=first or (tier != "offline" and i % 5 == 0)
            )
        )
        if first or (tier != "offline" and i % 10 == 0):
            tasks.extend(Trial(kind, i, *args) for kind in ("inverted", "randomized"))
    for i in range(budget["real"]):
        star = stars[i % len(stars)]
        tasks.append(
            Trial(
                "real",
                i,
                star["host"],
                star["split"],
                star,
                paired=i in (0, len(stars) // 2) or (tier != "offline" and i % 10 == 0),
            )
        )
    for kind in ("single", "multi", "null", "binary"):
        for i in range(budget[kind]):
            tasks.append(
                Trial(
                    kind,
                    i,
                    f"sim:{kind}:{i}",
                    SPLITS[(i + i // 4) % 4],
                    paired=i == 0 or (tier != "offline" and i % 10 == 0),
                    deep=kind in ("single", "multi") and i < budget["deep"] // 2,
                )
            )
    for i in range(2 if tier == "offline" else budget["multi"] // 3):
        tasks.append(Trial("primary", i, f"sim:primary:{i}", SPLITS[(i + 2) % 4]))
    for i in (20, 22):
        tasks.append(Trial("multiple", i, f"legacy:{i}", StudySplit.DEVELOPMENT))
    return tasks


def generate(job: Trial) -> Case:
    if job.kind == "multiple":
        return sample(f"multiple-{job.index}")
    rng = np.random.default_rng(job.seed)
    i = job.index
    if job.product:
        files = job.product["files"]
        products = tuple(checked(ROOT.parent / x["path"], x) for x in files)
        if any(
            f"{r.target.mission}:{r.target.catalog_id}" != job.host for r in products
        ):
            raise ValueError("Target mismatch")
        refs = tuple(
            dict.fromkeys(TimingReference(*v) for x in files for v in x["references"])
        )
        if job.kind == "native":
            return Case(job.host, products, refs)
    else:
        raw = sample(f"noise-{i % 2}").products[0]
        t = np.arange(len(raw.rows)) / 48
        y = rng.normal(0, 0.0002, len(t))
        mode = NULLS[i % 5] if job.kind == "null" else NULLS[i % 3]
        if mode == "red":
            y = np.convolve(y, [0.5] * 4, mode="same")
        if mode == "activity":
            y += 0.001 * np.sin(2 * np.pi * t / 3.9 + 0.4 * np.sin(t / 6))
        if mode == "flare":
            y += 0.01 * np.exp(-np.mod(t, 5.17) * 20)
        if mode == "jump":
            y[t > 12] += 0.003
        rows = tuple(
            replace(r, flux=float(1 + v))
            for j, (r, v) in enumerate(zip(raw.rows, y, strict=True))
            if i % 3 != 2 or not 400 < j < 448
        )
        products = (
            replace(raw, rows=rows, target=replace(raw.target, catalog_id=job.host)),
        )
    start = min(
        r.time_bjd_tdb
        for raw in products
        for r in raw.rows
        if np.isfinite(r.time_bjd_tdb)
    )
    p = float(
        np.exp(rng.uniform(np.log(0.71), np.log(15 if job.kind != "multi" else 6)))
    )
    epoch = start + float(rng.uniform(0, p))
    k = (
        float(np.sqrt(rng.uniform(50, 500) / 1e6))
        if i % 2
        else float(rng.uniform(0.035, 0.085))
    )
    b = 1.0 if i % 5 == 2 else float(rng.uniform(0, 0.85))
    if job.kind in ("multi", "primary"):
        k = 0.08
    if job.kind == "binary":
        k = 0.18
    orbits = [CircularTransit(p, epoch, k, b, 4.2 * p ** (2 / 3))]
    if job.kind == "multi":
        q = p * (2.005 if i % 2 else 1.68)
        orbits.append(
            CircularTransit(
                q, epoch + (0 if i % 3 == 0 else 0.7), 0.018, 0.4, 4.2 * q ** (2 / 3)
            )
        )
    transform = job.kind in ("inverted", "randomized")
    modified = []
    for raw in products:
        t = np.array([r.time_bjd_tdb for r in raw.rows])
        flux = np.array([r.flux for r in raw.rows], dtype=float)
        ok = np.isfinite(t) & np.isfinite(flux)
        if transform:
            center = np.median(flux[ok])
            y = flux[ok] - center
            if job.kind == "inverted":
                flux[ok] = center - y
            else:
                spec = np.fft.rfft(y)
                spec[1 : (len(y) + 1) // 2] *= np.exp(
                    1j * rng.uniform(0, 2 * np.pi, (len(y) - 1) // 2)
                )
                flux[ok] = center + np.fft.irfft(spec, len(y))
        elif job.kind != "null":
            for x in orbits:
                f = strip_flux(
                    x, t[ok] - x.epoch_bjd_tdb, raw.exposure_seconds, CONFIG.limb, 0
                )
                if job.kind == "binary":
                    secondary = strip_flux(
                        x, t[ok] - epoch - p / 2, raw.exposure_seconds, CONFIG.limb, 0
                    )
                    f = 1 + ((f - 1) + 0.45 * (secondary - 1)) * (0.08 if i % 2 else 1)
                flux[ok] *= f
        modified.append(
            replace(
                raw,
                rows=tuple(
                    replace(r, flux=float(v))
                    for r, v in zip(raw.rows, flux, strict=True)
                ),
            )
        )
    if transform or job.kind in ("null", "binary"):
        return Case(job.host, tuple(modified))
    return Case(
        job.host,
        tuple(modified),
        tuple(
            TimingReference(x.period_days, x.epoch_bjd_tdb, x.duration_hours)
            for x in orbits
        ),
        tuple(orbits),
    )


def verify() -> None:
    for folder in (PIN, ROOT / "v16"):
        for line in (folder / "baseline.sha256").read_text().splitlines():
            checksum, path = line.split()
            if sha256((ROOT.parent / path).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Baseline drift in {path}")
