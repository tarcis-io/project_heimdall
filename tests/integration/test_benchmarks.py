"""Exercise benchmark metadata and synthetic controls without archive access."""

import json
from pathlib import Path

from heimdall.core import (
    Cadence,
    DataProvenance,
    FluxColumn,
    Mission,
    RawObservation,
    Target,
)
from heimdall.engine import preprocess
from heimdall.worker import Product

ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "v1"


def test_manifest() -> None:
    targets: set[Target] = set()
    splits: dict[str, set[Mission]] = {"development": set(), "evaluation": set()}
    for item in json.loads((ROOT / "products.json").read_text()):
        target = Target(Mission(item["mission"]), item["catalog_id"])
        assert target not in targets
        targets.add(target)
        splits[item["split"]].add(target.mission)
        sector = item["sector_or_quarter"] if target.mission == Mission.TESS else None
        assert Product(target, item["filename"], sector).url.endswith(item["filename"])
        assert len(bytes.fromhex(item["sha256"])) == 32
        assert 0 < item["expected"]["retained"] <= item["expected"]["rows"]
    assert all(missions == set(Mission) for missions in splits.values())


def test_synthetic_controls() -> None:
    for item in json.loads((ROOT / "controls.json").read_text()):
        cadence = item["cadence_seconds"]
        rows = tuple(
            Cadence(2457000 + n * cadence / 86400, f, None, q)
            for n, f, q in zip(
                item["cadence_numbers"], item["flux"], item["quality"], strict=True
            )
        )
        raw = RawObservation(
            Target(Mission(item["mission"]), "synthetic"),
            DataProvenance(item["name"], "v1"),
            1,
            1,
            "fixture",
            FluxColumn.SAP,
            cadence,
            cadence,
            rows,
        )
        result = preprocess(raw)
        assert [list(segment.indices) for segment in result.segments] == item[
            "expected_segments"
        ]
