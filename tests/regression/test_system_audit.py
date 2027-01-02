"""Keep the readiness decision tied to the paired, ordered archive experiment."""

import json
from pathlib import Path

import pytest

from benchmarks.system_data import PIN
from benchmarks.system_report import report


def test_system_ledger(tmp_path: Path) -> None:
    data = report(PIN)
    assert data == json.loads((PIN / "report.json").read_text())
    assert data["trials"] == 3658 and data["replayed"] == 1820
    assert data["metrics"]["preserved"] == 1 and not data["release"]
    assert data["metrics"]["unsafe"] == 0
    assert len(data["holdout_stars"]) == 10
    assert all(v["trials"] == 40 for v in data["holdout_stars"].values())
    assert data["cohorts"]["double"]["after"]["complete"]["hits"] == 286
    assert data["subgroups"]["original_red_shallow"]["by_slot"]["1"]["hits"] == 66
    assert data["beam"]["trials"] == data["greedy"]["trials"] == 24
    row = json.loads((PIN / "trials.jsonl").read_text().splitlines()[0])
    path = tmp_path / "trials.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        report(tmp_path)
    row["after"] = [0, 0]
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="attribution"):
        report(tmp_path)
    row["before"] = []
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Baseline mismatch"):
        report(tmp_path)
