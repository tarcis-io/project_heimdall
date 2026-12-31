"""Verify pinned archive products. Run with uv run --locked benchmarks/run.py."""

import argparse
import json
from dataclasses import asdict
from math import isclose
from pathlib import Path
from statistics import median

from heimdall.core import Mission, SegmentWarning, Target
from heimdall.engine import (
    Detrender,
    NoiseCharacterizer,
    NumericalCurve,
    normalize,
    preprocess,
)
from heimdall.worker import Product, fetch_product

ROOT = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=["development", "evaluation"], default="development"
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    args = parser.parse_args()
    for entry in json.loads((ROOT / "v1/products.json").read_text()):
        if entry["split"] != args.split:
            continue
        target = Target(Mission(entry["mission"]), entry["catalog_id"])
        part = entry["sector_or_quarter"]
        product = Product(
            target, entry["filename"], part if target.mission == Mission.TESS else None
        )
        raw = fetch_product(product, args.cache, expected_sha256=entry["sha256"])
        report = preprocess(raw)
        observed = dict(
            rows=len(raw.rows), retained=report.retained, segments=len(report.segments)
        )
        if observed != entry["expected"] or part != raw.sector_or_quarter:
            raise ValueError(
                f"Unexpected observation for {entry['target']}: {observed}"
            )
        normalized = normalize(report)
        curve = normalized.curve
        flattened = Detrender(window_days=0.5)(NumericalCurve(curve))
        estimate = flattened.detrending[0]
        noise = NoiseCharacterizer()(flattened)
        if len(curve.times) != report.retained or any(
            not isclose(median(curve.fluxes[s.start : s.stop]), 1.0, rel_tol=1e-14)
            for s in normalized.segments
        ):
            raise ValueError(f"Unexpected normalization for {entry['target']}")
        print(
            json.dumps(
                dict(
                    target=entry["target"],
                    **observed,
                    noise=dict(
                        config=asdict(noise.config),
                        samples=noise.samples,
                        excluded=len(noise.excluded_indices),
                        durations=[asdict(d) for d in noise.durations],
                    ),
                    detrending=dict(
                        algorithm=estimate.config.algorithm,
                        version=estimate.config.version,
                        parameters=dict(estimate.config.parameters),
                        skipped=len(estimate.skipped_indices),
                        trend_min=min(estimate.trend),
                        trend_max=max(estimate.trend),
                    ),
                    normalization=dict(
                        algorithm=normalized.metadata.config.algorithm,
                        version=normalized.metadata.config.version,
                        parameters=dict(normalized.metadata.config.parameters),
                    ),
                    warning_counts={
                        warning: sum(warning in s.warnings for s in normalized.segments)
                        for warning in SegmentWarning
                    },
                    segment_medians_e_per_s=[
                        s.median_flux for s in normalized.segments
                    ],
                    singleton_segments=sum(
                        s.stop - s.start == 1 for s in normalized.segments
                    ),
                    rejected=report.rejected_by_reason,
                    gaps_days=report.gaps_days,
                    baseline_days=report.baseline_days,
                    coverage_days=report.coverage_days,
                    exposure_days=report.exposure_days,
                    median_cadence_seconds=report.median_cadence_seconds,
                )
            )
        )


if __name__ == "__main__":
    main()
