"""Verify pinned archive products. Run with uv run --locked benchmarks/run.py."""

import argparse
import json
from pathlib import Path

from heimdall.core import Mission, Target
from heimdall.engine import preprocess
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
        print(
            json.dumps(
                dict(
                    target=entry["target"],
                    **observed,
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
