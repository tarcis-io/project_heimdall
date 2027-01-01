"""Replay complete blind searches on checksum-pinned Kepler and TESS products."""

import json
from pathlib import Path

import pytest

from benchmarks.priority_report import report
from benchmarks.priority_trials import PIN, trial


@pytest.mark.parametrize(
    "index,period", [(0, 2.2049), (2, 6.2675), (5, 1.2312), (6, 7.794)]
)
def test_archive_priorities(index: int, period: float) -> None:
    row = trial(("archive", index))
    lead = row["rows"][0]
    assert row["retained"] and len(row["rows"]) == row["groups"]
    assert lead["period"] == pytest.approx(period, rel=0.001)
    assert lead["queue"] == "review" and "vetting" in lead["issues"]
    assert all(r["score"] is None for r in row["rows"] if r["rank"] > 2)


@pytest.mark.parametrize("i", [0, 5])
def test_injected_priorities(i: int) -> None:
    row = trial(("blind", i))
    assert row["retained"] and row["rows"][0]["match"]
    assert row["rows"][0]["queue"] == "review"


def test_readiness(tmp_path: Path) -> None:
    result = report(PIN)
    assert result == json.loads((PIN / "report.json").read_text())
    assert result["searches"] == result["retained_searches"] == 70
    assert all(result["gates"].values())
    assert result["by_signal"]["grazing"]["first"] == 6
    assert result["sparse"]["scored"] == 0
    assert result["null"]["scored"] == 20
    assert result["leading_alias"] == 4
    assert not result["informative_follow_up"] and not result["release"]
    (tmp_path / "trials.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        report(tmp_path)
