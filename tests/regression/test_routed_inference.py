"""Blind TESS and Kepler regressions under deliberately short diagnostic budgets."""

import pytest

from benchmarks.strategy_trials import trial
from benchmarks.umbrella_validation import SCREEN
from heimdall.core import InferenceStrategy as Method


@pytest.mark.parametrize(
    "i,period", [(757, 0.83751), (762, 7.794), (775, 1.651), (767, 3.071)]
)
def test_routed_archive(i: int, period: float) -> None:
    row = trial(i, SCREEN)
    a = row["results"][0]
    assert row["period"] == pytest.approx(period, rel=0.005)
    assert a["preserved"] and not a["eligible"] and a["mass"] is None
    assert "insufficient_bulk_ess" in a["failures"]
    assert "impact" in a["windows"][0]["diagnostics"]


def test_no_support() -> None:
    assert trial(765, SCREEN)["results"][0]["failures"] == ("insufficient_support",)


def test_window_rejection() -> None:
    row = trial(308, SCREEN, (Method.UMBRELLA,))
    assert "window_normalization_failure" in row["results"][0]["failures"]
