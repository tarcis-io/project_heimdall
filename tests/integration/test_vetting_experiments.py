"""Exercise the production paths used to construct the offline Phase 9 reports."""

import json

import pytest

from benchmarks.depth_intervals import trial as interval_trial
from benchmarks.recovery import ROOT
from benchmarks.vetting import trial


@pytest.mark.parametrize("mission", ["Kepler", "TESS"])
def test_paired_binary(mission: str) -> None:
    orbital = trial((mission, "binary", 0))
    half = trial((mission, "half", 0))
    assert orbital["seed"] == half["seed"]
    assert "secondary" in orbital["review"]
    assert "odd_even" in half["review"]


def test_residual_resampling() -> None:
    stored = json.loads((ROOT / "v9" / "intervals.json").read_text())
    row = next(
        r for r in stored["trials"] if r["mission"] == "Kepler" and "bootstrap" in r
    )
    result = interval_trial(("Kepler", "validation", row["seed"] - 2201200))
    assert result["bootstrap"]["fits"] == row["bootstrap"]["fits"]
    assert result["bootstrap"]["sigma_ppm"] == pytest.approx(
        row["bootstrap"]["sigma_ppm"], rel=1e-5
    )
