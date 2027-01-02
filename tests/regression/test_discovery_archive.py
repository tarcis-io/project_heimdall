"""Recompute real TOI and Kepler searches blind to the timing references."""

import json
from dataclasses import replace

from benchmarks.discovery_data import PIN, prepare
from benchmarks.discovery_trials import score
from heimdall.core import CombinedCalibration, MorphologySearchConfig
from heimdall.engine import JointDepthCorrection, discover_transits


def test_grazing_recovery() -> None:
    name, source, truth, tags = prepare(("miss", 0))
    calibration = CombinedCalibration(
        MorphologySearchConfig(),
        tuple(json.loads((PIN / "calibration.json").read_text())),
    )
    result = discover_transits(source, calibration)
    row = score(("miss", 0), name, result, truth, tags)
    assert name == "TOI-270" and not row["before"] and row["after"] == [0]
    assert row["attribution"][0]["stage"] == "rank"
    assert "rounded" in row["attribution"][0]["templates"]
    assert row["preserved"] and row["follow"] == 0


def test_kepler_confirmation() -> None:
    name, source, truth, tags = prepare(("injection", 0))
    result = discover_transits(source)
    row = score(("injection", 0), name, result, truth, tags)
    assert name == "Kepler-237" and row["before"] == row["after"] == [0]
    assert row["attribution"][0]["peak"]
    assert result.groups[0].reason == "baseline"
    base = source.baseline
    assert JointDepthCorrection().factors(base.original, base.signals[0])
    assert (
        JointDepthCorrection().factors(
            replace(base.original, normalization=None), base.signals[0]
        )
        is None
    )
