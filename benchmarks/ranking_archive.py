"""Frozen-grid catalog validation and paired archive ranking trials."""

import json
from dataclasses import asdict
from time import perf_counter

import numpy as np

from heimdall.core import Mission, RankingConfig, Target
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    evaluate_detrending,
    rank_scales,
)
from heimdall.worker import Product, fetch_product

from .detection import SETTINGS, WINDOWS, Truth
from .injections import circular, profile
from .noise_aware import normalized
from .ranking import compare
from .recovery import ROOT


def main() -> None:
    for version in ("v1", "v4", "v5"):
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
            original = normalized(raw)
            references = item["reference_transits"]
            cases: list[Truth | None] = [Truth(**references[0]) if references else None]
            if item["target"] in ("16 Cyg A", "pi Men"):
                cases.extend(
                    circular(p, float(original.times[0]) + 1.31, 100, rho)
                    for p, rho in ((5.21, 220.0), (10.33, 55.0))
                )
            for ref in cases:
                curve = original
                if ref and ref.name == "circular":
                    t = np.asarray([r.time_bjd_tdb for r in raw.rows])
                    curve = normalized(raw, profile(t, ref, raw.exposure_seconds))
                start = perf_counter()
                evaluation = evaluate_detrending(
                    curve, (Detrender(2.0),), families=(DurationFamily(1, 12, WINDOWS),)
                )
                search = rank_scales(
                    evaluation, BLSDetector(SETTINGS), RankingConfig(refine=2)
                )
                result = compare(search, ref)
                print(
                    json.dumps(
                        dict(
                            target=item["target"],
                            version=version,
                            truth=asdict(ref) if ref else None,
                            methods=result,
                            seconds=perf_counter() - start,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
