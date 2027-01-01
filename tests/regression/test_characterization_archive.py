"""Replay TESS, Kepler and control light curves through the Phase 12 boundary."""

import json
from dataclasses import replace

import pytest

from benchmarks.characterization import PIN, report, trial
from benchmarks.geometry_archive import blind_input
from heimdall.core import InvalidInput, PosteriorState
from heimdall.engine import characterize_candidates


@pytest.mark.parametrize("index,period", [(757, 0.83751), (762, 7.794), (775, 1.651)])
def test_archive_prediction(index: int, period: float) -> None:
    row = trial(index)
    assert row["period"] == pytest.approx(period, rel=0.005)
    assert row["independent"] and row["withheld"] and row["preserved"]
    assert row["state"] == "failed"


def test_sparse_archive() -> None:
    row = trial(765)
    assert row["fit"] == "insufficient_support"
    assert row["sigma_seconds"] is row["period"] is None


@pytest.mark.parametrize("index", [0, 5, 6, 7])
def test_vetted_batch(index: int) -> None:
    _, _, source, truth = blind_input(index)
    result = characterize_candidates(source, (-2, 0, 2))
    assert result.source.vetting is source.vetting
    assert result.candidates and result.candidates[0].source is source.assessments[0]
    assert result.candidates[0].posterior_state == PosteriorState.DISABLED
    if index < 6:
        p = result.candidates[0].prediction
        assert p and p.orbit.period_days == pytest.approx(truth.period_days, abs=0.01)
    else:
        # A fit on an unmodified light curve is not a detection decision.
        assert (result.candidates[0].prediction is None) == (index == 6)
        assert result.candidates[0].grazing_mass is None
    first = source.assessments[0]
    other = replace(
        first, fit=replace(first.fit, duration_hours=first.fit.duration_hours + 1)
    )
    with pytest.raises(InvalidInput):
        characterize_candidates(
            replace(source, assessments=(other, *source.assessments[1:]))
        )
    with pytest.raises(InvalidInput):
        characterize_candidates(replace(source, assessments=()))
    with pytest.raises(InvalidInput):
        characterize_candidates(source, inference=())


def test_phase12_report() -> None:
    archive = json.loads((PIN / "report.json").read_text())
    assert report(archive["rows"]) == archive
    assert all(archive["checks"].values())
    assert archive["disabled"] == 32
    assert archive["posterior_states"] == {"experimental": 2, "failed": 30}
    assert archive["groups"]["injection"]["predicted"] == 8
    assert archive["groups"]["control"]["predicted"] == 1
    assert archive["groups"]["archive"]["predicted"] == 11
    rows = {r["index"]: r for r in archive["rows"]}
    assert rows[308]["geometry"] == "possibly_grazing"
    assert rows[309]["geometry"] == "fitted_grazing"
    assert rows[760]["sigma_seconds"] is None
    assert rows[763]["geometry"] == "fully_resolved"
    assert rows[764]["geometry"] == "unresolved"
