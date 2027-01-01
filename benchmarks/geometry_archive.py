"""Offline archive controls, cadence pair and blind physical injections."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from typing import Any

import numpy as np

from heimdall.core import (
    AssessmentConfig,
    CandidateHandoff,
    CircularTransit,
    FitExperiment,
    ModelingAssessment,
    PhysicalBaseline,
    PhysicalFitConfig,
    QuadraticLimbDarkening,
    RawObservation,
    RefinementConfig,
    TransitAssessment,
    TransitCandidate,
)
from heimdall.engine import (
    BoxRefiner,
    NumericalCurve,
    RefinementContext,
    assess_candidates,
    assess_transit,
    refine_candidates,
    vet_candidates,
)
from heimdall.worker import read_fits

from .handoff import catalog_search
from .noise_aware import normalized
from .physical import CONFIG, PRODUCTS, summarize
from .physical_injections import strip_flux
from .recovery import ROOT

type Row = dict[str, Any]
DIR = ROOT / "v10_1"
NEW: list[Row] = json.loads((DIR / "products.json").read_text())
PRIOR: list[Row] = json.loads((ROOT / "v10/archive.json").read_text())


def product(version: str, target: str) -> RawObservation:
    item = next(
        r
        for r in json.loads((ROOT / version / "products.json").read_text())
        if r["target"] == target
    )
    folder = {
        "v10_1": "physical",
        "v11_1": "physical",
        "v9": "vetting",
        "v9_1": "vetting",
        "v1": item.get("mission", "").lower(),
    }.get(version, "refinement")
    path = ROOT.parent / "tests/fixtures" / folder / item["filename"]
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Fixture digest mismatch")
    return read_fits(path)


def settings(
    cfg: PhysicalFitConfig, seconds: float, steps: int = 0
) -> AssessmentConfig:
    variants = (
        FitExperiment(
            "limb_low", replace(cfg, limb=QuadraticLimbDarkening(0.15, 0.15))
        ),
        FitExperiment(
            "limb_high", replace(cfg, limb=QuadraticLimbDarkening(0.48, 0.22))
        ),
        FitExperiment("diluted", replace(cfg, dilution=0.25)),
        FitExperiment("constant", replace(cfg, baseline=PhysicalBaseline.CONSTANT)),
        FitExperiment("fixed", replace(cfg, baseline=PhysicalBaseline.FIXED)),
        FitExperiment("longer_exposure", replace(cfg, exposure_seconds=seconds * 1.04)),
    )
    return AssessmentConfig(profile_steps=steps, experiments=variants)


def record(name: str, a: TransitAssessment) -> Row:
    row = summarize(a.fit)
    row.update(
        target=name,
        states=[p.state for p in a.parameters],
        sensitivity=[p.sensitivity for p in a.parameters],
        modes=[asdict(m) for m in a.modes],
        geometry=asdict(a.geometry) if a.geometry else None,
        experiments={key: asdict(o) if o else None for key, o in a.experiments},
        restarted=a.restarted,
        profiles={p.name: p.profile for p in a.parameters if p.profile},
    )
    return row


def archive_input(index: int) -> tuple[str, RawObservation, TransitCandidate, float]:
    if index < 6:
        # Replay the exact preferred boxes saved by the blind Phase 10 run.
        name = PRODUCTS[index]["target"]
        raw = product(PRODUCTS[index]["version"], name)
        box = TransitCandidate(**PRIOR[index]["box"])
        hours = PRIOR[index]["box_hours"]
    elif index < 9:
        item = NEW[index - 6]
        name = item["target"]
        raw = product("v10_1", name)
        if index == 6:
            peak = CandidateHandoff(catalog_search(raw)).selected[0].members[0].peak
            box, hours = peak.candidate, peak.duration_hours
        else:
            box = TransitCandidate(item["period"], item["epoch"], 0.015)
            hours = item["hours"]
    else:
        name = "AI Phe"
        raw = product("v9_1", name)
        box = TransitCandidate(24.59, 2458362.823114254, 0.1)
        hours = 10.0
    return name, raw, box, hours


def archive(index: int, *, profiles: bool = True) -> Row:
    name, raw, box, hours = archive_input(index)
    steps = 5 if profiles and index in (2, 6) else 0
    a = assess_transit(
        normalized(raw),
        box,
        hours,
        CONFIG,
        settings(CONFIG, raw.exposure_seconds, steps),
    )
    return record(name, a)


def blind_input(
    i: int,
) -> tuple[str, NumericalCurve, ModelingAssessment, CircularTransit]:
    name = ("16 Cyg A", "pi Men")[i % 2]
    raw = product("v1", name)
    cfg = replace(CONFIG, dilution=0.55 if 4 <= i < 6 else 0.0)
    truth = CircularTransit(
        3.071,
        float(normalized(raw).times[1000]) + 0.15,
        0.085,
        (0.35, 0.82, 1.01)[(i // 2) % 3],
        9.0,
    )
    if i < 6:
        t = np.array([r.time_bjd_tdb for r in raw.rows]) - truth.epoch_bjd_tdb
        flux = strip_flux(truth, t, raw.exposure_seconds, cfg.limb, cfg.dilution)
        raw = replace(
            raw,
            rows=tuple(
                replace(r, flux=r.flux * float(v))
                for r, v in zip(raw.rows, flux, strict=True)
            ),
        )
    curve = normalized(raw)
    context = RefinementContext(curve, CandidateHandoff(catalog_search(raw)))
    refined = refine_candidates(context, BoxRefiner(RefinementConfig(max_candidates=1)))
    vetted = vet_candidates(curve, refined)
    applied = assess_candidates(curve, vetted, cfg, AssessmentConfig(profile_steps=0))
    assert applied.vetting is vetted
    return name, curve, applied, truth


def blind(i: int) -> Row:
    name, _, applied, truth = blind_input(i)
    vetted = applied.vetting
    rows = [record(name, a) for a in applied.assessments]
    return dict(
        target=name,
        truth=asdict(truth) if i < 6 else None,
        results=rows,
        preserved=applied.vetting is vetted and len(rows) == len(vetted.candidates),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        archive_rows = list(pool.map(archive, range(10)))
        controls = list(pool.map(blind, range(8)))
    print(
        json.dumps(
            dict(archive=archive_rows, blind=controls), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
