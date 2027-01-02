"""Re-run real Kepler and TESS measurements without network access."""

import json
from pathlib import Path

import pytest

from benchmarks.eligibility_data import PIN, Job, sample
from benchmarks.eligibility_report import report
from benchmarks.eligibility_trials import evaluate
from heimdall.engine import recover_timing


@pytest.mark.parametrize(
    "job",
    [
        ("replay", 10),
        ("replay", 1),
        ("replay", 50),
        ("binary", 5),
        ("injection", 0),
        ("injection", 18),
    ],
)
def test_replay_photometry(job: Job) -> None:
    data = sample(job)
    row = evaluate(job, data)
    assert row["retained"]
    if job == ("replay", 10):
        first = row["timing"][0]
        assert not row["matches"] and row["alternative"] == [1]
        assert abs(first["before"]["original_epoch"]) > 0.5
        assert abs(first["after"]["original_epoch"]) < 0.1
    if job == ("replay", 1):
        _, curve, review, _ = data
        fit = recover_timing(curve, review.candidates[0])
        assert any(e.reason == "segment_boundary" for e in fit.primary.events)
    expected = next(
        r
        for r in map(json.loads, (PIN / "trials.jsonl").read_text().splitlines())
        if (r["kind"], r["index"]) == job
    )
    for key in (
        "name",
        "scored",
        "matches",
        "previous",
        "follow",
        "paths",
        "alternative",
    ):
        assert row[key] == expected[key]


def test_fixed_audit(tmp_path: Path) -> None:
    result = report(PIN)
    assert result == json.loads((PIN / "report.json").read_text())
    assert result["searches"] == 1530 and not result["release"]
    assert result["metrics"]["retention"]["rate"] == 1
    assert result["cohorts"]["replay"]["review"]["top_one"]["hits"] == 87
    assert result["cohorts"]["replay"]["optional_timing"]["top_one"]["hits"] == 94
    assert result["controls"]["null"]["total"] == 500
    assert len(result["stars"]) == 20
    assert all(r["trials"] == 20 for r in result["stars"].values())
    (tmp_path / "trials.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        report(tmp_path)
