"""Offline Phase 9 catalog regressions, synthetic binaries and blind noise controls."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from typing import Any

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    Diagnostics,
    Finding,
    RefinementConfig,
    TransitCandidate,
    VettingConfig,
)
from heimdall.engine import (
    BoxRefiner,
    RefinementContext,
    inspect_candidate,
    rank_scales,
    refine_candidates,
    vet_candidates,
)
from heimdall.worker import read_fits

from .calibration import DETECTOR, RANKING, evaluate, generate
from .handoff import catalog_search
from .noise_aware import normalized
from .recovery import ROOT

type Row = dict[str, Any]
PRODUCTS = {
    "KIC 10661783": "v9",
    "HAT-P-7": "v1",
    "pi Men": "v1",
    "WASP-121": "v4",
    "WASP-5": "v6",
}


def findings(data: Diagnostics, state: Finding) -> list[str]:
    return [e.name for e in data.evidence if e.state == state]


def archive(target: str) -> Row:
    version = PRODUCTS[target]
    item = next(
        i
        for i in json.loads((ROOT / version / "products.json").read_text())
        if i["target"] == target
    )
    folder = {"v1": item["mission"].lower(), "v9": "vetting"}.get(version, "refinement")
    file = ROOT.parent / "tests" / "fixtures" / folder / item["filename"]
    if sha256(file.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Archive digest mismatch")
    raw = read_fits(file)
    original = normalized(raw)
    result = refine_candidates(
        RefinementContext(original, CandidateHandoff(catalog_search(raw)))
    )
    vetted = vet_candidates(original, result)
    first = vetted.candidates[0]
    diag = first.diagnostics
    return dict(
        target=target,
        period=first.source.preferred.candidate.period_days,
        events=len(diag.events),
        secondary=asdict(diag.secondary) if diag.secondary else None,
        review=findings(diag, Finding.REVIEW),
        inconclusive=findings(diag, Finding.INCONCLUSIVE),
        preserved=vetted.refinement is result
        and all(
            a.source is b
            for a, b in zip(vetted.candidates, result.candidates, strict=True)
        ),
    )


def trial(task: tuple[str, str, int]) -> Row:
    mission, kind, i = task
    seed = (5100000 if mission == "TESS" else 5200000) + i
    noise = "block" if i % 2 else "correlated"
    raw = generate(mission, seed, noise)
    if kind == "noise":
        evaluation = evaluate(raw)
        search = rank_scales(evaluation, DETECTOR, RANKING)
        result = refine_candidates(
            RefinementContext(evaluation.original, CandidateHandoff(search)),
            BoxRefiner(RefinementConfig(max_candidates=1)),
        )
        data = vet_candidates(evaluation.original, result).candidates[0].diagnostics
    else:
        # Paired binary tests at the orbital and half period on the same noise.
        curve = normalized(raw)
        epoch = float(curve.times[0]) + 0.7
        phase = (curve.times - epoch) / 3
        primary = abs(phase - np.rint(phase)) < 2 / 72
        secondary = abs(phase - np.floor(phase) - 0.5) < 1.5 / 72
        y = curve.fluxes * (1 - 0.02 * primary - 0.005 * secondary)
        data = inspect_candidate(
            curve.with_fluxes(tuple(y)),
            TransitCandidate(3 if kind == "binary" else 1.5, epoch, 0.02),
            4,
        )
    return dict(
        mission=mission,
        kind=kind,
        noise=noise,
        seed=seed,
        review=findings(data, Finding.REVIEW),
        inconclusive=findings(data, Finding.INCONCLUSIVE),
    )


def summarize(rows: list[Row], products: list[Row]) -> Row:
    cohorts = {}
    for mission, kind, noise in sorted(
        {(r["mission"], r["kind"], r["noise"]) for r in rows}
    ):
        group = [
            r
            for r in rows
            if (r["mission"], r["kind"], r["noise"]) == (mission, kind, noise)
        ]
        cohorts[f"{mission}-{kind}-{noise}"] = dict(
            trials=len(group),
            review=Counter(x for r in group for x in r["review"]),
            inconclusive=Counter(x for r in group for x in r["inconclusive"]),
        )
    return dict(
        settings=asdict(VettingConfig()),
        catalog=products,
        cohorts=cohorts,
        checks=dict(
            handoff_preserved=all(p["preserved"] for p in products),
            binary_secondary=any(
                p["target"] == "KIC 10661783" and "secondary" in p["review"]
                for p in products
            ),
            synthetic_signals=all(
                (r["kind"] != "binary" or "secondary" in r["review"])
                and (r["kind"] != "half" or "odd_even" in r["review"])
                for r in rows
            ),
            complete={p["target"] for p in products} == set(PRODUCTS)
            and len({(r["mission"], r["kind"], r["seed"]) for r in rows}) == 120
            and len(cohorts) == 12
            and all(c["trials"] == 10 for c in cohorts.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        products = list(pool.map(archive, PRODUCTS))
        rows = list(
            pool.map(
                trial,
                [
                    (m, k, i)
                    for m in ("Kepler", "TESS")
                    for k in ("binary", "half", "noise")
                    for i in range(20)
                ],
            )
        )
    report = summarize(rows, products)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(report["checks"].values()):
        raise SystemExit("Vetting regression failed")
