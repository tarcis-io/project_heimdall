"""Reproduce Phase 10 archive comparisons and independent physical injections."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from typing import Any

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    PhysicalFit,
    PhysicalFitConfig,
    QuadraticLimbDarkening,
    RefinementConfig,
)
from heimdall.engine import (
    BoxRefiner,
    RefinementContext,
    fit_candidates,
    refine_candidates,
    vet_candidates,
)
from heimdall.worker import read_fits

from .handoff import catalog_search
from .noise_aware import normalized
from .recovery import ROOT

type Row = dict[str, Any]
PRODUCTS: list[Row] = json.loads((ROOT / "v10/products.json").read_text())
CONFIG = PhysicalFitConfig(QuadraticLimbDarkening(0.3, 0.2), 0.0)


def summarize(fit: PhysicalFit) -> Row:
    row: Row = dict(
        events=fit.events,
        samples=fit.samples,
        status=fit.status,
        uncertainty=fit.uncertainty,
        box=asdict(fit.candidate),
        box_hours=fit.duration_hours,
        backend=fit.backend,
    )
    s = fit.solution
    if s:
        row.update(
            asdict(s.orbit),
            hours=s.orbit.duration_hours,
            warnings=s.warnings,
            rms_ppm=s.rms_ppm,
            box_rms_ppm=s.box_rms_ppm,
            lag_one=s.lag_one,
            reduced_chi_square=s.reduced_chi_square,
            integration_ppm=s.integration_error_ppm,
            profile=[asdict(p) for p in s.profile],
            errors=np.sqrt(np.diag(s.covariance)).tolist() if s.covariance else [],
        )
    return row


def archive(product: Row) -> Row:
    version = product["version"]
    item = next(
        i
        for i in json.loads((ROOT / version / "products.json").read_text())
        if i["target"] == product["target"]
    )
    folder = {"v1": item["mission"].lower(), "v9": "vetting"}.get(version, "refinement")
    file = ROOT.parent / "tests" / "fixtures" / folder / item["filename"]
    if sha256(file.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Archive digest mismatch")
    raw = read_fits(file)
    curve = normalized(raw)
    result = refine_candidates(
        RefinementContext(curve, CandidateHandoff(catalog_search(raw))),
        BoxRefiner(RefinementConfig(max_candidates=1)),
    )
    vetted = vet_candidates(curve, result)
    physical = fit_candidates(curve, vetted, CONFIG)
    fit = physical.fits[0]
    row = summarize(fit)
    row.update(
        target=product["target"],
        preserved=physical.vetting is vetted
        and fit.candidate is vetted.candidates[0].source.preferred.candidate,
        exposure_seconds=curve.segments[0].report.observation.exposure_seconds,
    )
    if fit.solution and "radius_ratio" in product:
        row["difference"] = {
            key: row[key] - product[key]
            for key in ("radius_ratio", "impact", "scaled_axis")
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        print(json.dumps(list(pool.map(archive, PRODUCTS)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
