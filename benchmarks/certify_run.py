"""Blind end-to-end runs and post-search attribution. One job per process at a time."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from math import remainder
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from heimdall.core import RankedSearch, TimingReference, canonical, digest
from heimdall.engine import (
    Detrender,
    NoiseCharacterizer,
    SciencePipeline,
    measure_injection,
    science_pass,
)
from heimdall.engine.science import environment
from heimdall.worker import checkpoint

from . import study_trials
from .certify_bayes import PIN, PLAN
from .certify_inputs import LEGACY, Recipe, design, frozen, population
from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import Row
from .recovery import ROOT
from .science_inputs import Case


def sensitivity(base: Case, case: Case) -> list[Row]:
    """Project paired flux differences at identical timestamps onto each planet."""
    pipe = SciencePipeline()
    native = pipe.prepare(base.products[0], *base.products[1:]).curve
    injected = pipe.prepare(case.products[0], *case.products[1:]).curve
    if not np.array_equal(native.times, injected.times):
        raise ValueError("Mismatched paired cadences")
    detrend = Detrender(2.0)
    flat = detrend(native)
    diff = flat.fluxes - detrend(injected).fluxes
    bins = NoiseCharacterizer()(flat).durations
    delta = np.diff(flat.fluxes)
    white = float(np.median(abs(delta - np.median(delta))) / (0.67448975 * np.sqrt(2)))
    rows = []
    for x in case.orbits:
        duration = min(bins, key=lambda b: abs(b.hours - x.duration_hours))
        if duration.beta is None or not white:
            rows.append(dict(band="unavailable", duration=x.duration_hours))
            continue
        mid = 1 - float(strip_flux(x, np.zeros(1), 0.0, CONFIG.limb, 0.0)[0])
        template = np.zeros_like(native.times)
        assigned = np.zeros(len(template), dtype=bool)
        for raw in case.products:
            times = np.array([r.time_bjd_tdb for r in raw.rows])
            mask = np.isin(native.times, times) & ~assigned
            template[mask] = 1 - strip_flux(
                x,
                native.times[mask] - x.epoch_bjd_tdb,
                raw.exposure_seconds,
                CONFIG.limb,
                0.0,
            )
            assigned |= mask
        if not assigned.all():
            raise ValueError("Missing exposure metadata")
        evidence = measure_injection(
            x.radius_ratio, mid, template, diff, white, duration.beta
        )
        normalized = measure_injection(
            x.radius_ratio,
            mid,
            template,
            native.fluxes - injected.fluxes,
            white,
            duration.beta,
        )
        rows.append(
            dict(
                **asdict(evidence),
                band=evidence.band,
                normalized=normalized.transmission,
                white_ppm=white * 1e6,
                beta=duration.beta,
                noise_hours=duration.hours,
                duration=x.duration_hours,
            )
        )
    return rows


def trace(searches: list[RankedSearch], ref: TimingReference) -> Row:
    """Rank the nearest trial period in each original scale, including non-peaks."""
    grids = []
    for run in searches[0].searches:
        p = np.asarray(run.periodogram.periods_days)
        power = np.asarray(run.periodogram.power)
        if not len(p):
            continue
        j = int(np.argmin(abs(p - ref.period_days)))
        if np.isfinite(power[j]):
            grids.append(
                dict(
                    period=float(p[j]),
                    power=float(power[j]),
                    rank=1 + int(np.sum(power > power[j])),
                )
            )
    candidates = []
    for number, search in enumerate(searches, 1):
        for rank, g in enumerate(search.groups, 1):
            c = g.members[0].peak.candidate
            ratio = c.period_days / ref.period_days
            for factor in (1.0, 0.5, 2.0, 1 / 3, 3.0):
                if abs(ratio / factor - 1) <= 0.01:
                    candidates.append(
                        dict(
                            search=number,
                            rank=rank,
                            factor=factor,
                            epoch_offset=abs(
                                remainder(
                                    c.epoch_bjd_tdb - ref.epoch_bjd_tdb, ref.period_days
                                )
                            )
                            * 24
                            / ref.duration_hours,
                        )
                    )
                    break
    return dict(grids=grids, related=candidates)


def evaluate(recipe: Recipe) -> Row:
    start = perf_counter()
    base, case = population(recipe)
    # Reuse the frozen scorer with a different input factory. Only raw products
    # pass into SciencePipeline. Observe the existing periodograms after search.
    with ExitStack() as stack:
        stack.enter_context(patch.object(study_trials, "generate", return_value=case))
        searches = study_trials.observe(stack, science_pass, "rank_scales")
        row = study_trials.trial(recipe.job)
    row.update(
        trace=[trace(searches, ref) for ref in case.refs],
        sensitivity=sensitivity(base, case) if case.orbits else [],
        noise=None if recipe.job.product else recipe.noise,
        seconds=perf_counter() - start,
    )
    return row


def execute(recipe: Recipe, *, root: str, directory: Path) -> Row:
    job = recipe.job
    key = digest(root + canonical(asdict(recipe)))
    if cached := checkpoint(directory, key):
        return dict(json.loads(cached))
    row: Row = dict(
        key=key,
        host=job.host,
        kind=job.kind,
        index=job.index,
        split=job.split,
        axes={k: v for k, v in asdict(recipe).items() if k != "job"},
        noise_ppm=job.product["noise"] if job.product else None,
    )
    try:
        result = dict(row, **evaluate(recipe))
        checkpoint(directory, key, canonical(result))
        return result
    except Exception as exc:
        return dict(row, error=f"{type(exc).__name__}: {exc}")


def run(
    directory: Path, tier: str, workers: int, manifest: Path | None, unseal: bool
) -> None:
    frozen()
    path = manifest or (LEGACY if tier == "offline" else PIN / "products.json")
    recipes = design(tier, path, unseal=unseal)
    sources = [
        ROOT / "certify_inputs.py",
        ROOT / "certify_run.py",
        PIN / "baseline.sha256",
        *sorted((ROOT.parent / "src/heimdall").rglob("*.py")),
    ]
    meta = dict(
        tier=tier,
        plan=PLAN,
        environment=json.loads(environment()),
        code=digest(canonical([digest(p.read_text()) for p in sources])),
        manifest=digest(path.read_text()),
        unseal=unseal,
        keys=[digest(canonical(asdict(r))) for r in recipes],
    )
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "holdout" if unseal else "campaign"
    (directory / f"{prefix}.json").write_text(canonical(meta) + "\n")
    work = partial(execute, root=digest(canonical(meta)), directory=directory / "jobs")
    failures = 0
    with (
        get_context("spawn").Pool(workers, maxtasksperchild=16) as pool,
        (directory / f"{prefix}.jsonl").open("w") as f,
    ):
        for i, row in enumerate(pool.imap(work, recipes), 1):
            print(canonical(row), file=f, flush=True)
            print(i, len(recipes), row["host"], row.get("error", "ok"), flush=True)
            failures += "error" in row
    if failures:
        raise SystemExit(f"{failures} incomplete trials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tier", choices=PLAN["tiers"], default="offline")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--unseal", action="store_true")
    run(**vars(parser.parse_args()))
