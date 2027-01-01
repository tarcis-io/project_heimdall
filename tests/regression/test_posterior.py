"""Offline inference regressions and pinned difficult geometry."""

import pytest

from benchmarks.geometry_population import population_input
from benchmarks.posterior import evaluate
from benchmarks.posterior_validation import archive, calibration
from heimdall.core import InferenceConfig, SamplerConfig

QUICK = SamplerConfig(chains=2, warmup=12, draws=24, predictive_draws=4)


@pytest.mark.parametrize("i", [1, 2, 6, 9, 10])
def test_mission_inference(i: int) -> None:
    row = archive(i, QUICK)
    if i == 9:
        assert row["status"] == "insufficient_support"
        return
    assert row["status"] == "unconverged"
    assert row["median"][0] == pytest.approx(
        [0.0, 0.83751, 6.267, 0.0, 0.0, 0.0, 7.794, 0.0, 0.0, 0.0, 3.071][i], rel=0.005
    )
    assert not any(b[2] for limits in row["limits"] for b in limits)
    if i == 10:
        assert row["preserved"]


def test_missed_grazing_regression() -> None:
    curve, box, hours, cfg, truth, metadata = population_input(1420)
    assert metadata["seed"] == 10101420 and truth.impact + truth.radius_ratio > 1.0
    row = evaluate(
        "near-contact", curve, box, hours, cfg, InferenceConfig(QUICK), truth
    )
    assert row["status"] == "unconverged" and not row["limits"][2][2][2]


def test_prior_predictive_replay() -> None:
    row = calibration(0, QUICK)
    assert row == calibration(0, QUICK)
    assert len(row["rank"]) == 5 and all(0 <= r <= 2 for r in row["rank"])


def test_posterior_acceptance() -> None:
    import json

    from benchmarks.posterior_report import report
    from benchmarks.recovery import ROOT

    directory = ROOT / "v11"
    actual = report(directory)
    saved = json.loads((directory / "report.json").read_text())
    assert all(actual["checks"].values())
    assert actual["experimental_targets"] == saved["experimental_targets"]
    assert actual["ranks"] == saved["ranks"]
    assert actual["invalid_eligible"] == 0
    assert actual["previous_converged"] == [92, 96]
    assert actual["summary"]["resolved"]["convergence"]["hits"] == 8
    assert actual["difficult_seed"] == 10101420
    assert actual["calibration"] == "uncalibrated"
