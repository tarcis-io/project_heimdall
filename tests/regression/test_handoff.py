"""Recover catalog timing from full offline Kepler and TESS light curves."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.calibration import RANKING
from benchmarks.detection import SETTINGS, Truth
from benchmarks.detection_losses import grid_trace, group_trace
from benchmarks.noise_aware import normalized
from benchmarks.recovery import ROOT
from heimdall.core import CandidateBudget, CandidateHandoff
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    evaluate_detrending,
    rank_scales,
)
from heimdall.worker import read_fits


@pytest.mark.parametrize("target", ["HAT-P-7", "pi Men"])
def test_archive_handoff(target: str) -> None:
    item = next(
        i
        for i in json.loads((ROOT / "v1" / "products.json").read_text())
        if i["target"] == target
    )
    raw = read_fits(
        Path(__file__).parents[1]
        / "fixtures"
        / item["mission"].lower()
        / item["filename"]
    )
    truth = Truth(**item["reference_transits"][0])
    curve = normalized(raw)
    evaluation = evaluate_detrending(
        curve, (Detrender(2.0),), families=(DurationFamily(1, 12, (2.0,)),)
    )
    search = rank_scales(
        evaluation, BLSDetector(replace(SETTINGS, max_peaks=20, min_snr=1e8)), RANKING
    )
    handoff = CandidateHandoff(search, CandidateBudget(8, 4))
    result = search.searches[0]
    assert not result.candidates and len(result.peaks) == 20
    assert len(handoff.retained) == 8 and len(handoff.selected) == 4
    assert handoff.selected[0].members[0].peak == result.peaks[0]
    assert handoff.selected[1].harmonic_of_primary == "2:1"
    trace = grid_trace(result, truth)
    assert trace["peak_rank"] == trace["local_rank"] == 1
    assert trace["matched_power"] == pytest.approx(result.peaks[0].snr)
    assert group_trace(search, truth, handoff.budget)["rank"] == 1
    assert (
        result.periodogram.epochs_bjd[result.peaks[0].index]
        == result.peaks[0].candidate.epoch_bjd_tdb
    )
