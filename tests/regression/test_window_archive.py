"""MAST observations enter through the existing blind pipeline."""

from dataclasses import replace

import pytest

from benchmarks.umbrella_validation import SCREEN, trial
from heimdall.core import GeometryOutcome


@pytest.mark.parametrize(
    "i,name",
    [(762, "Kepler-447"), (775, "TOI-564"), (766, "Kepler-76"), (767, "16 Cyg A")],
)
def test_window_archive(i: int, name: str) -> None:
    row = trial(i, replace(SCREEN, draws=16, warmup=0))
    assert row["name"] == name and row["preserved"]
    assert row["status"] == GeometryOutcome.EXPLORATION
    assert row["mass"] is None and not row["eligible"]
    assert len(row["normalization"]["overlap"]) == 3


def test_window_support() -> None:
    assert trial(765)["status"] == GeometryOutcome.INSUFFICIENT
