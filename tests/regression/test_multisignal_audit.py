"""Check the frozen recovery experiment, including failed scientific gates."""

import json
from pathlib import Path

import pytest

from benchmarks.multisignal_data import PIN
from benchmarks.multisignal_report import report


def test_system_audit(tmp_path: Path) -> None:
    result = report(PIN)
    assert result == json.loads((PIN / "report.json").read_text())
    assert result["trials"] == 1892 and not result["release"]
    assert result["gates"]["preservation"] and result["gates"]["baseline"]
    assert result["metrics"]["unsupported"] == 0
    assert result["cohorts"]["null"]["follow"]["hits"] == 0
    assert len(result["stars"]) == 20
    assert all(row["trials"] == 24 for row in result["paired"].values())
    for name, expected in (("double", 238), ("triple", 108)):
        cohort = result["cohorts"][name]
        assert cohort["matched"]["complete"]["hits"] == expected
        assert cohort["any_rank"]["complete"]["hits"] > expected
        assert not result["gates"][name]
    # A duplicate reference must never receive double recovery credit.
    row = json.loads((PIN / "trials.jsonl").read_text().splitlines()[0])
    row["matched"] = [0, 0]
    (tmp_path / "trials.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="one-to-one"):
        report(tmp_path)
    (tmp_path / "trials.jsonl").write_text("")
    with pytest.raises(ValueError):
        report(tmp_path)
