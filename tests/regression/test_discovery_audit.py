"""Pin paired outcomes and verify complete products, including second sectors."""

import json
from pathlib import Path

import pytest

from benchmarks.discovery_data import JOBS, PIN
from benchmarks.discovery_report import report
from benchmarks.recovery import ROOT
from heimdall.worker import read_fits


def test_products() -> None:
    hosts = json.loads((PIN / "products.json").read_text())
    assert len(hosts) == 24
    seen = set()
    for item in hosts:
        for file in item["files"]:
            path = ROOT.parent / file["path"]
            if path not in seen:
                product = read_fits(path)
                assert product.target.catalog_id == item["id"]
                seen.add(path)
    assert len(seen) == 28
    assert all(len(h["files"]) == 2 for h in hosts[20:])


def test_paired_report(tmp_path: Path) -> None:
    audit = report(PIN)
    assert audit == json.loads((PIN / "report.json").read_text())
    assert audit["trials"] == len(JOBS) == 608 and not audit["release"]
    assert len(audit["stars"]) == 20
    assert audit["cohorts"]["miss"]["stages"] == dict(
        epoch=41, extraction=20, rank=4, support=3
    )
    assert audit["cohorts"]["miss"]["new_matches"] == 4
    assert audit["metrics"]["unsupported"] == 0
    assert audit["metrics"]["injection"] == 107 / 120
    assert audit["metrics"]["grazing"] == 47 / 60
    assert audit["metrics"]["removal_loss"] == 2 / 96
    assert audit["metrics"]["total_loss"] == 25 / 96
    assert {name for name, passed in audit["gates"].items() if not passed} == {
        "shallow",
        "secondary",
        "total_loss",
    }
    rows = list(map(json.loads, (PIN / "trials.jsonl").read_text().splitlines()))
    path = tmp_path / "trials.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="calibration"):
        report(tmp_path)
    rows[120]["tail"] = 0
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="tail"):
        report(tmp_path)
