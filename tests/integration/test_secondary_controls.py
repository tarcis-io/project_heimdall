"""Calibration units, split isolation and denominator preservation."""

import json
from dataclasses import asdict

import pytest

from benchmarks.secondary_controls import CONFIG, injections, null
from benchmarks.secondary_report import assemble, depths, load_profile, secondary
from benchmarks.vetting_population import prepare
from heimdall.core import ErrorModel, ScanKind


def test_independent_null_replay() -> None:
    row = prepare(("Kepler", "null", "training", 0))
    scored = null(row)
    assert scored["primary"] == 8
    key = "unrestricted/regularized"
    assert scored["maxima"][key] == pytest.approx(2.86005, rel=0.001)
    missing = null(dict(mission="Kepler", split="validation", noise="block", seed=-1))
    report, artifacts = secondary("Kepler", [scored, missing])
    assert report["validation"] == report["insufficient_primaries"] == 1
    assert report["scans"][key]["inconclusive"] == 1
    profile = load_profile(json.loads(json.dumps(artifacts[key])))
    assert profile.domain.settings == CONFIG
    assert (
        profile.domain.kind == ScanKind.FREE
        and profile.domain.estimator == ErrorModel.REGULARIZED
    )
    assert profile.null.maxima == (scored["maxima"][key],)
    assert asdict(profile) == artifacts[key]


def test_simulations_separate_supplied_and_selected_peaks() -> None:
    binary, alias, planet = injections(("TESS", 0))
    assert binary["seed"] == alias["seed"] == planet["seed"]
    assert (
        binary["kind"] == "binary"
        and alias["kind"] == "alias"
        and planet["kind"] == "planet"
    )
    assert binary["phase"] == planet["phase"]
    assert binary["missing"] and not alias["phase_match"]
    with pytest.raises(ValueError, match="Overlapping"):
        assemble([binary, alias], [], [], [])
    with pytest.raises(ValueError, match="Missing"):
        assemble([dict(binary, kind="null", split="training")], [], [], [])


def test_depth_labels_never_contribute_to_training() -> None:
    training = [dict(split="training", error=i, sigma=10.0) for i in range(50)]
    validation = dict(
        split="validation",
        error=1000.0,
        sigma=10.0,
        noise="block",
        events=3,
        rating="limited",
    )
    output = depths("Kepler", training + [validation, dict(split="validation")])
    assert output["profile"]["samples"] == 50 and output["validation"] == 2
    assert output["overall"]["n"] == 1
    assert output["overall"]["coverage"]["95"]["hits"] == 0
    assert output["noise"]["correlated"]["coverage"]["95"] is None
