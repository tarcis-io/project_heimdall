"""Exercise both new missions directly from checksum-verified FITS products."""

import json

import pytest

from benchmarks.recovery import ROOT
from benchmarks.system_data import PIN
from benchmarks.system_trials import trial
from heimdall.engine import normalize, preprocess
from heimdall.worker import read_fits


@pytest.mark.parametrize(
    ("i", "name", "count", "follow"), [(0, "Kepler-234", 3, []), (9, "TOI-270", 1, [0])]
)
def test_independent_injection(
    i: int, name: str, count: int, follow: list[int]
) -> None:
    row = trial((("holdout", i), 1))
    assert row["name"] == name and row["preserved"]
    assert row["before"] == row["after"] == [0]
    assert row["selected"] == count and row["follow"] == follow
    assert not row["unsupported"] and not row["duplicates"]


def test_archive_split_and_quarters() -> None:
    products = json.loads((PIN / "products.json").read_text())
    old = {
        x["id"]
        for v in ("v15", "v14_2")
        for x in json.loads((ROOT / v / "products.json").read_text())
    }
    assert not old.intersection(p["id"] for p in products[:10])
    for item in products[10:12]:
        first, second = [
            preprocess(read_fits(ROOT.parent / f["path"])) for f in item["files"]
        ]
        result = normalize(first, second).curve
        assert result.normalization and len(result.normalization.sources) == 2
        result.normalization.validate_alignment(result.times, result.quality)
