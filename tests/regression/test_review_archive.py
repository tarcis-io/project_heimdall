"""Replay blind Kepler and TESS reviews, including sparse and grazing regressions."""

import json
from pathlib import Path

import pytest

from benchmarks.review_report import report
from benchmarks.review_trials import PIN, Job, trial


@pytest.mark.parametrize(
    "job",
    [
        ("development", "archive", 0),
        ("development", "archive", 2),
        ("development", "archive", 6),
        ("development", "binary", 0),
        ("development", "binary", 1),
        ("development", "blind", 6),
        ("development", "blind", 7),
        ("evaluation", "injection", 0),
        ("evaluation", "injection", 3),
    ],
)
def test_real_review(job: Job) -> None:
    row = trial(job)
    expected = next(
        r
        for r in map(json.loads, (PIN / "trials.jsonl").read_text().splitlines())
        if (r["split"], r["kind"], r["index"]) == job
    )
    assert row["retained"]
    for key in (
        "name",
        "scored",
        "matches",
        "alias",
        "follow",
        "blind_route",
        "legacy",
    ):
        assert row[key] == expected[key]
    if job[1] in ("binary", "blind"):
        assert not row["follow"]
    if job[1] == "archive":
        assert row["scored"][0] == 1


def test_review_readiness(tmp_path: Path) -> None:
    audit = report(PIN)
    assert audit == json.loads((PIN / "report.json").read_text())
    assert audit["searches"] == 872 and not audit["release"]
    assert audit["metrics"]["retention"]["rate"] == 1
    assert audit["development"]["dense"]["legacy"]["top_one"]["hits"] == 22
    assert audit["development"]["dense"]["scored"]["top_one"]["hits"] == 24
    assert audit["development"]["sparse"]["sparse"]["hits"] == 4
    assert audit["evaluation"]["grazing"]["scored"]["top_one"]["hits"] == 100
    assert audit["evaluation"]["sparse"]["sparse"]["hits"] >= 80
    assert audit["null_follow_up"]["total"] == 300
    assert not audit["gates"]["positive_follow_up"]
    (tmp_path / "trials.jsonl").write_text("")
    with pytest.raises(ValueError, match="planned trial"):
        report(tmp_path)
