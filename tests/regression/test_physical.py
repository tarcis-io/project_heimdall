"""Blind candidate handoff through physical fitting on checksum-pinned observations."""

import json
from typing import Any

import pytest

from benchmarks.physical import PRODUCTS, archive
from benchmarks.physical_injections import trial
from benchmarks.recovery import ROOT

EXPECTED = {r["target"]: r for r in json.loads((ROOT / "v10/archive.json").read_text())}


@pytest.mark.parametrize("product", PRODUCTS, ids=[p["target"] for p in PRODUCTS])
def test_archive_fit(product: dict[str, Any]) -> None:
    row = archive(product)
    expected = EXPECTED[product["target"]]
    assert row["preserved"] and row["status"] == "converged"
    assert row["events"] == expected["events"]
    assert row["samples"] == expected["samples"]
    assert row["exposure_seconds"] == pytest.approx(expected["exposure_seconds"])
    assert row["period_days"] == pytest.approx(expected["period_days"], abs=0.001)
    assert row["rms_ppm"] == pytest.approx(expected["rms_ppm"], rel=0.01)
    assert row["rms_ppm"] < row["box_rms_ppm"]
    assert row["integration_ppm"] < 1
    if "radius_ratio" in product:
        assert abs(row["difference"]["radius_ratio"]) < 0.1 * product["radius_ratio"]
        if product["target"] == "pi Men":
            # Near-tied local minima may exchange order across numerical libraries.
            assert row["uncertainty"] in {"unavailable", "unreliable"}
        else:
            assert row["radius_ratio"] == pytest.approx(
                expected["radius_ratio"], abs=0.0003
            )
            assert row["impact"] == pytest.approx(expected["impact"], abs=0.04)
            assert row["scaled_axis"] == pytest.approx(
                expected["scaled_axis"], rel=0.02
            )
    else:
        assert {"poor_fit", "correlated_residuals"} <= set(row["warnings"])


@pytest.mark.parametrize("index", [8, 9, 15, 17])
def test_physical_injection(index: int) -> None:
    row = trial(index)
    assert row["status"] == "converged"
    assert row["rms_ppm"] < row["box_rms_ppm"]
    if index in (8, 9):
        assert abs(row["bias"]["radius_ratio"]) < 0.002
    if index == 15:
        assert {"sparse_events", "correlated_residuals"} <= set(row["warnings"])
    if index == 17:
        assert "grazing" in row["warnings"]


def test_acceptance_report() -> None:
    from benchmarks.physical_report import acceptance

    directory = ROOT / "v10"
    report = acceptance(directory)
    assert all(report["checks"].values())
    assert report["uncertainty"] == "uncalibrated"
    saved = json.loads((directory / "report.json").read_text())
    assert report["experimental_targets"] == saved["experimental_targets"]
    assert report["reference_agreement"] == saved["reference_agreement"]
    assert report["coverage_groups"] == saved["coverage_groups"]
