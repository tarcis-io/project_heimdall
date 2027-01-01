"""Re-observe real folded depth, missing support and preserved evidence."""

import json

import pytest

from benchmarks.geometry_archive import blind_input
from benchmarks.profile_report import report
from benchmarks.profile_trials import PIN, trial
from heimdall.core import InvalidInput
from heimdall.engine import (
    characterize_candidates,
    profile_candidates,
    refine_ephemeris,
)


@pytest.mark.parametrize(
    "i,ppm", [(5, 187381), (6, 2948), (7, 13562), (8, 13229), (18, 293)]
)
def test_archive_depth(i: int, ppm: float) -> None:
    row = trial(("archive", i))
    assert row["primary"]["depth"] == pytest.approx(ppm, rel=0.02)
    assert row["invariant"] and row["retained"]
    assert row["refined"] and row["comparisons"] == 2
    if i == 18:
        assert row["group"] == "known_signal"


def test_insufficient_support() -> None:
    row = trial(("archive", 9))
    assert row["primary"]["origin"] == "candidate"
    assert row["primary"]["depth"] is row["refined"] is None
    sparse = trial(("synthetic", 12))
    assert sparse["sparse"] and sparse["primary"]["depth"] is None


@pytest.mark.parametrize("i", [0, 5])
def test_batch(i: int) -> None:
    _, curve, modeled, _ = blind_input(i)
    source = characterize_candidates(modeled)
    timings = tuple(refine_ephemeris(curve, a) for a in source.candidates)
    plain = profile_candidates(curve, source)
    linked = profile_candidates(curve, source, timing=timings)
    assert linked.source.source.vetting is modeled.vetting
    assert linked.candidates[0].primary == plain.candidates[0].primary
    assert linked.candidates[0].timing is timings[0]
    assert linked.candidates[0].primary.depth.deficit_ppm is not None
    with pytest.raises(InvalidInput):
        profile_candidates(curve, source, timing=())


def test_profile_report() -> None:
    result = report(PIN)
    saved = json.loads((PIN / "report.json").read_text())
    assert all(result["checks"].values()) and not result["release"]
    assert result["posterior"] == {"experimental": 2, "failed": 2}
    assert result["injections"]["all"]["primary"]["measured"] == 38
    for key, group in result["gates"].items():
        assert group == saved["gates"][key]
    assert result["synthetic"]["dense"]["primary"]["truth_pairs"] == 102
    assert result["synthetic"]["sparse"]["primary"]["measured"] == 0
    assert result["synthetic"]["correlated"]["primary"]["measured"] == 50
