"""Rebuild the Phase 11.3 decision from the archived trials without resampling."""

import json

from benchmarks.strategy_report import PIN, report


def test_strategy_decision() -> None:
    actual = report(PIN)
    frozen = json.loads((PIN / "report.json").read_text())
    assert all(actual["checks"].values())
    for key in ("checks", "decision", "period_recovery", "paired_baseline", "fallback"):
        assert actual[key] == frozen[key]
    for key, group in actual["validation"].items():
        expected = frozen["validation"][key]
        for name in ("available", "failure_counts", "parameter_failures", "strategies"):
            assert group[name] == expected[name]
    assert actual["validation"]["sbc"]["n"] == 200
    assert actual["validation"]["fixed"]["n"] == 400
    assert actual["period_recovery"]["total"] == 100
    for key, reference in actual["reference"].items():
        assert (
            reference["repeat_agreement"]
            == frozen["reference"][key]["repeat_agreement"]
        )
    assert (
        sum(r["repeat_agreement"]["total"] for r in actual["reference"].values()) == 104
    )
    assert {k: v["status"] for k, v in actual["gates"].items()} == {
        k: v["status"] for k, v in frozen["gates"].items()
    }
    assert not actual["decision"]["scientific_release"]


def test_repeatability_guards() -> None:
    from benchmarks.strategy_nested import agreement
    from benchmarks.umbrella_report import read

    runs = next(r["runs"] for r in read(PIN, "nested") if r["passed"])
    first, second = runs
    assert agreement(first, second)["passed"]
    for change in (
        {"calls": first["limit"]},
        {"ess": 399},
        {"error": 0.5},
        {"mass": 1 - round(second["mass"])},
        {"logz": second["logz"] + 10},
    ):
        assert not agreement(first | change, second)["passed"]
