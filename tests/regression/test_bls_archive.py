"""Offline full-product PDCSAP checks. No catalog priors enter the search."""

import json
from pathlib import Path

import pytest

from benchmarks.detection import SETTINGS, Truth, score
from benchmarks.noise_aware import normalized
from benchmarks.recovery import ROOT
from heimdall.engine import BLSDetector, DetectionContext, Detrender, NoiseCharacterizer
from heimdall.worker import read_fits

PRODUCTS = {
    item["target"]: item
    for item in json.loads((ROOT / "v1" / "products.json").read_text())
    if item["split"] == "development"
}


@pytest.mark.parametrize(
    ("target", "period", "depth_ppm", "events"),
    [
        ("16 Cyg A", 12.168890, 665, 5),
        ("HAT-P-7", 2.204899, 6257, 39),
        ("Kepler-10", 0.837454, 161, 99),
        ("Kepler-17", 1.485446, 17139, 56),
        ("pi Men", 6.267451, 255, 5),
    ],
)
def test_full_product(target: str, period: float, depth_ppm: int, events: int) -> None:
    item = PRODUCTS[target]
    path = (
        Path(__file__).parents[1]
        / "fixtures"
        / item["mission"].lower()
        / item["filename"]
    )
    curve = Detrender(2.0)(normalized(read_fits(path)))
    noise = NoiseCharacterizer()(curve)
    result = BLSDetector(SETTINGS).search(DetectionContext(curve, noise))
    assert result.excluded_indices == noise.excluded_indices
    assert len(result.excluded_indices) == (28 if target == "pi Men" else 0)
    assert result.samples + len(result.excluded_indices) == item["expected"]["retained"]
    assert result.sources and result.normalization and result.detrending
    assert result.baseline_days > (27 if target == "pi Men" else 88)
    assert result.weighted and len(result.periodogram.power) == 8001
    (candidate,) = result.candidates
    assert candidate.period_days == pytest.approx(period, abs=1e-6)
    assert candidate.fractional_depth * 1e6 == pytest.approx(depth_ppm, abs=1)
    assert result.peaks[0].event_count == events
    matches = [score(result, Truth(**ref)) for ref in item["reference_transits"]]
    if target == "16 Cyg A":
        # An unmatched trigger is a regression observation, not a known planet.
        assert not matches
    else:
        assert matches[0]["status"] == "recovered"
        error = matches[0]["epoch_error_hours"]
        assert isinstance(error, float) and error < 0.1
        assert [m["status"] for m in matches[1:]] == (
            ["outside"] if target == "Kepler-10" else []
        )
