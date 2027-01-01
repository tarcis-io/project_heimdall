"""Separate implementation checks from exploratory scientific targets."""

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from heimdall.core import CircularTransit

from .physical import CONFIG, PRODUCTS
from .physical_injections import report

type Row = dict[str, Any]


def acceptance(directory: Path) -> Row:
    archive = json.loads((directory / "archive.json").read_text())
    data = json.loads((directory / "injections.json").read_text())
    rows = data["trials"]
    references = {r["target"]: r for r in PRODUCTS if "radius_ratio" in r}
    checks = dict(
        complete=len(rows) == 96
        and len({r["seed"] for r in rows}) == 96
        and [r["target"] for r in archive] == [p["target"] for p in PRODUCTS],
        handoff=all(r["preserved"] for r in archive),
        resolved_exposures=all(
            r.get("integration_ppm", float("inf")) < 1 for r in archive
        ),
        binary_warning=any(
            r["target"] == "KIC 10661783" and "poor_fit" in r.get("warnings", [])
            for r in archive
        ),
    )
    groups = data["summary"]
    groups["non_grazing"] = report([r for r in rows if r["truth"]["impact"] < 1])
    groups["six_events"] = report([r for r in rows if not r["sparse"]])
    differences = [r["difference"] for r in archive if "difference" in r]
    agreement = dict(
        planets=len(differences),
        radius_within_10_percent=sum(
            abs(r["difference"]["radius_ratio"])
            <= 0.1 * references[r["target"]]["radius_ratio"]
            for r in archive
            if "difference" in r
        ),
        impact_within_point_one=sum(abs(d["impact"]) <= 0.1 for d in differences),
        axis_within_10_percent=sum(
            abs(r["difference"]["scaled_axis"])
            <= 0.1 * references[r["target"]]["scaled_axis"]
            for r in archive
            if "difference" in r
        ),
    )
    targets = dict(
        convergence_95_percent=groups["all"]["converged"] >= 0.95 * len(rows),
        median_radius_error_below_5_percent=groups["all"][
            "median_relative_radius_error"
        ]
        < 0.05,
        archive_radius_within_10_percent=agreement["radius_within_10_percent"]
        == len(references),
        archive_impact_within_point_one=agreement["impact_within_point_one"]
        == len(references),
        archive_axis_within_10_percent=agreement["axis_within_10_percent"]
        == len(references),
        one_sigma_coverage_58_to_78_percent=all(
            len(groups[g]["coverage"]) == 5
            and all(0.58 <= v <= 0.78 for v in groups[g]["coverage"])
            for g in ("white", "correlated")
        ),
    )
    standardized = np.array(
        [list(r["bias"].values()) for r in rows if r.get("errors")]
    ) / np.array([r["errors"] for r in rows if r.get("errors")])
    return dict(
        archive_settings=asdict(CONFIG),
        parameter_order=list(CircularTransit.__dataclass_fields__),
        checks=checks,
        experimental_targets=targets,
        reference_agreement=agreement,
        injection_status=Counter(r["status"] for r in rows),
        median_standardized_bias=np.median(standardized, axis=0).tolist(),
        coverage_groups=groups,
        uncertainty="uncalibrated",
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = acceptance(directory)
    (directory / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if not all(result["checks"].values()):
        raise SystemExit("Phase 10 regression check failed")
