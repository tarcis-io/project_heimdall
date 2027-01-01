"""Phase 10.1 regression checks against local mission products."""

import pytest

from benchmarks.geometry_archive import archive, blind
from benchmarks.geometry_population import trial


@pytest.mark.parametrize("i", [1, 2, 3, 9, 10, 12])
def test_population(i: int) -> None:
    row = trial(i)
    assert row["status"] == "converged"
    assert row["geometry"] != "fully_resolved" or "weakly_constrained" in row["states"]
    assert len(row["states"]) == 5


def test_cadence_pair_and_sparse_binary() -> None:
    short, long, sparse = map(archive, (7, 8, 9))
    assert short["geometry"]["state"] == "fully_resolved"
    assert long["geometry"]["state"] in {"unresolved", "partially_resolved"}
    for row in (short, long):
        assert abs(row["impact"] - 0.8186) < 0.07
        assert abs(row["radius_ratio"] - 0.124) < 0.005
        assert len(row["experiments"]) == 6
    assert (
        short["geometry"]["exposure_over_ingress"]
        < long["geometry"]["exposure_over_ingress"]
    )
    assert sparse["status"] == "insufficient_support" and sparse["geometry"] is None


def test_blind_injection() -> None:
    row = blind(0)
    assert row["preserved"] and row["results"]
    assert abs(row["results"][0]["period_days"] - row["truth"]["period_days"]) < 0.01


def test_blind_grazing_planet() -> None:
    row = archive(6, profiles=False)
    assert row["period_days"] == pytest.approx(7.79430132, abs=0.002)
    assert row["geometry"]["state"] in {
        "fitted_grazing",
        "possibly_grazing",
        "unresolved",
    }
    assert row["states"][2] != "well_constrained"
    assert row["geometry"]["exposure_over_ingress"] > 0.5


def test_calibration_artifacts() -> None:
    import json

    from benchmarks.geometry_archive import DIR
    from benchmarks.geometry_report import acceptance

    report = acceptance(DIR)
    assert report == json.loads((DIR / "report.json").read_text())
    assert all(report["checks"].values())
    assert report["summary"]["replay"]["converged"] >= 92
    assert report["summary"]["resolved_controls"]["radius_error"] < 0.03
    assert (
        report["intervals"]["replay_grazing"]["envelope"]["0.68"][2]["available"] < 0.5
    )
    archive_rows = json.loads((DIR / "archive.json").read_text())
    assert all(
        abs(r["truth"]["period_days"] - r["results"][0]["period_days"]) < 0.01
        for r in archive_rows["blind"]
        if r["truth"]
    )
