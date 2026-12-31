"""Catalog-only handoff audit. Never apply a synthetic threshold to real products."""

import json
from dataclasses import replace
from time import perf_counter

from heimdall.core import (
    CandidateHandoff,
    Mission,
    RankedSearch,
    RawObservation,
    Target,
)
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    evaluate_detrending,
    rank_scales,
)
from heimdall.worker import Product, fetch_product

from .calibration import RANKING
from .detection import SETTINGS, WINDOWS, Truth
from .detection_losses import grid_trace, group_trace
from .noise_aware import normalized
from .recovery import ROOT


def catalog_search(raw: RawObservation) -> RankedSearch:
    evaluation = evaluate_detrending(
        normalized(raw), (Detrender(2.0),), families=(DurationFamily(1, 12, WINDOWS),)
    )
    return rank_scales(
        evaluation, BLSDetector(replace(SETTINGS, max_peaks=20)), RANKING
    )


def main() -> None:
    for version in ("v1", "v4", "v5", "v6"):
        for item in json.loads((ROOT / version / "products.json").read_text()):
            if item["split"] == "evaluation":
                continue
            target = Target(Mission(item["mission"]), item["catalog_id"])
            product = Product(
                target,
                item["filename"],
                item["sector_or_quarter"] if target.mission == Mission.TESS else None,
            )
            raw = fetch_product(product, ROOT / "cache", expected_sha256=item["sha256"])
            start = perf_counter()
            search = catalog_search(raw)
            handoff = CandidateHandoff(search)
            matches = []
            for ref in item["reference_transits"]:
                t = Truth(**ref)
                if (
                    not SETTINGS.min_period_days
                    <= t.period_days
                    <= SETTINGS.max_period_days
                ):
                    continue
                matches.append(
                    dict(
                        name=t.name,
                        **group_trace(search, t, handoff.budget),
                        scales=[grid_trace(r, t) for r in search.searches],
                    )
                )
            print(
                json.dumps(
                    dict(
                        version=version,
                        target=item["target"],
                        matches=matches,
                        seconds=perf_counter() - start,
                        periods=[
                            g.members[0].peak.candidate.period_days
                            for g in handoff.selected
                        ],
                        harmonics=[g.harmonic_of_primary for g in handoff.selected],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
