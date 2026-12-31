"""Independent TESS binary snapshots at given ephemerides, outside null calibration."""

import json
from dataclasses import asdict
from hashlib import sha256
from typing import Any

from heimdall.core import ErrorModel, ScanKind, TransitCandidate
from heimdall.engine import inspect_candidate
from heimdall.worker import read_fits

from .noise_aware import normalized
from .recovery import ROOT


def archive(item: dict[str, Any]) -> dict[str, Any]:
    product = ROOT.parent / "tests" / "fixtures" / "vetting" / item["filename"]
    if sha256(product.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Invalid TESS fixture digest")
    raw = read_fits(product)
    if (
        raw.target.catalog_id != item["catalog_id"]
        or raw.sector_or_quarter != item["sector_or_quarter"]
    ):
        raise ValueError("Unexpected target or sector")
    curve = normalized(raw)
    hypothesis = TransitCandidate(
        item["period_days"], item["epoch"], float(1 - curve.fluxes.min())
    )
    info = inspect_candidate(curve, hypothesis, item["hours"])
    return dict(
        target=item["target"],
        primary=len(info.events),
        support=next(
            e.state for e in info.evidence if e.name == "primary_secondary_support"
        ),
        winners={
            k: asdict(w)
            if (w := info.scan.scan(k).best(ErrorModel.REGULARIZED))
            else None
            for k in (ScanKind.FREE, ScanKind.TARGETED, ScanKind.EXCLUDED)
        },
    )


if __name__ == "__main__":
    print(
        json.dumps(
            [
                archive(item)
                for item in json.loads((ROOT / "v9_1" / "products.json").read_text())
            ],
            indent=2,
            allow_nan=False,
        )
    )
