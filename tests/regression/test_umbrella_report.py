"""Pinned scientific results and safeguards, independent of the costly experiments."""

import json

import pytest

from benchmarks.geometry_report import rate
from benchmarks.umbrella_report import PIN, agreement, baseline, gate, read, report


def test_power_and_agreement() -> None:
    assert gate(rate(0, 49), 0.8)["status"] == "inconclusive"
    assert gate(rate(0, 50), 0.8)["status"] == "fail"
    assert gate(rate(99, 100), 0.8)["status"] == "pass"
    assert gate(rate(90, 100), 0.9)["status"] == "inconclusive"
    assert baseline()
    refs = read(PIN, "reference")
    pair = agreement(read(PIN, "long"), refs)
    assert 0 < len(pair["pairs"]) <= pair["reference_usable"] <= 50
    rejected = [dict(v, calls=120000) for v in refs]
    assert not agreement([], rejected)["pairs"]


def test_pinned_umbrella_validation() -> None:
    result = report(PIN)
    saved = json.loads((PIN / "report.json").read_text())
    assert all(result["checks"].values())
    assert result["calibrated"] is False
    assert result["gates"] == saved["gates"]
    assert result["validation"] == saved["validation"]
    assert result["period_matches"]["total"] == 100
    assert result["stages"]["long"]["n"] == 172
    assert result["validation"]["grazing"]["n"] == 52
    assert result["validation"]["full"]["n"] == 80
    assert len(result["baseline_comparison"]["fixed_replays"]) == 7
    assert result["reference"]["pairs"][0]["mass_delta"] == pytest.approx(
        saved["reference"]["pairs"][0]["mass_delta"]
    )
