"""Retain real mission profiles and their original fits and timing diagnostics."""

import pytest

from benchmarks.adaptive_trials import trial


@pytest.mark.parametrize(
    "i,ppm", [(5, 186738), (6, 2737), (7, 13568), (8, 12635), (18, 291), (19, 2938)]
)
def test_adaptive_archive(i: int, ppm: float) -> None:
    row = trial(("archive", i))
    assert row["retained"]
    assert row["measured"] == pytest.approx(ppm, rel=0.02)
    assert row["refined"] is not None and row["state"] != "calibrated"
    assert row["events"] >= 3 and "student_0.95" in row["intervals"]
    if i == 8:
        assert "timing_warning" in row["flags"]


def test_missing_support_and_raw_recovery() -> None:
    sparse = trial(("archive", 9))
    assert sparse["measured"] is None and not sparse["intervals"]
    injected = trial(("injections", 1))
    assert injected["measured"] == pytest.approx(injected["truth"], rel=0.1)


def test_adaptive_report() -> None:
    import json

    from benchmarks.adaptive_report import report
    from benchmarks.adaptive_trials import PIN

    rebuilt = report(PIN)
    saved = json.loads((PIN / "report.json").read_text())
    assert all(rebuilt["checks"].values())
    assert not rebuilt["release"]
    assert rebuilt["availability"] == saved["availability"]
    assert rebuilt["errors"] == saved["errors"]
    assert rebuilt["replay_long_grazing"]["reference"]["measured"] == 2
    assert rebuilt["replay_long_grazing"]["adaptive"]["measured"] == 20
    assert rebuilt["evaluation"]["pooled"]["adaptive"]["total"] == 384
    for group, scores in rebuilt["coverage"].items():
        assert len(scores) == 12
        for method, score in scores.items():
            pinned = saved["coverage"][group][method]
            assert score["conditional"] == pinned["conditional"]
            assert score["status"] == pinned["status"]
    comparisons = rebuilt["comparisons"]
    assert comparisons == saved["comparisons"]
    assert comparisons["injections"]["overlap_matched"]["intervals"] == 40
    assert comparisons["injections"]["center_only"]["n"] == 40
    assert comparisons["16 Cyg A"]["overlap_matched"]["hits"] == 19
    assert comparisons["16 Cyg A"]["adaptive"]["hits"] == 3
