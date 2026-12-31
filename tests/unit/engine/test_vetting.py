"""Repeatable eclipses, unsupported windows and immutable diagnostic composition."""

import json
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.depth_intervals import summarize
from benchmarks.recovery import ROOT
from heimdall.core import (
    CalibrationState,
    CandidateHandoff,
    Diagnostics,
    Finding,
    InvalidInput,
    LightCurve,
    TransitCandidate,
    VettingConfig,
    VettingEvidence,
)
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    NumericalCurve,
    RefinementContext,
    calibrate_depth,
    evaluate_detrending,
    inspect_candidate,
    rank_scales,
    refine_candidates,
    vet_candidates,
)

C = TransitCandidate(2, 2457001, 0.02)


def binary() -> NumericalCurve:
    t = np.arange(12 * 480) / 480
    primary = abs(t % 2 - 1) <= 2 / 24
    secondary = abs((t + 1) % 2 - 1) <= 1 / 24
    flux = 1 - 0.02 * primary - 0.005 * secondary
    return NumericalCurve(
        LightCurve(
            tuple(2457000 + t),
            tuple(flux),
            (0.0001,) * len(t),
            tuple(map(int, primary)),
        )
    )


def test_binary_and_alias() -> None:
    curve = binary()
    data = inspect_candidate(curve, C, 4)
    assert len(data.events) == 6 and data.secondary
    assert data.secondary.phase == pytest.approx(0.5)
    # The selected width can dilute a narrow eclipse. Compare integrated deficits.
    assert data.secondary.depth_ratio * data.secondary.duration_hours == pytest.approx(
        0.5, abs=0.03
    )
    bright = inspect_candidate(curve.with_fluxes(tuple(2 - curve.fluxes)), C, 4)
    assert bright.inverted and bright.inverted.depth_ppm < 0
    assert data.shape and data.shape.flat_fraction > 0.9
    assert data.early_late and data.early_late.first_depth_ppm == pytest.approx(
        data.early_late.second_depth_ppm
    )
    assert next(x for x in data.evidence if x.name == "quality").state == Finding.REVIEW
    half = inspect_candidate(curve, replace(C, period_days=1), 4)
    assert (
        half.odd_even
        and half.odd_even.first_duration_hours < half.odd_even.second_duration_hours
    )
    assert abs(half.odd_even.first_depth_ppm - half.odd_even.second_depth_ppm) > 15000
    assert (
        next(x for x in half.evidence if x.name == "odd_even").state == Finding.REVIEW
    )
    assert {p.ratio for p in data.periods} == {1 / 3, 0.5, 1, 2, 3}


def test_gaps_and_inconclusive() -> None:
    curve = binary()
    keep = abs(curve.times - 2457003) > 0.5
    gap = NumericalCurve(
        LightCurve(tuple(curve.times[keep]), tuple(curve.fluxes[keep]))
    )
    d = inspect_candidate(gap, C, 4)
    assert (1, "gap_or_edge") in d.excluded
    assert [e.cycle for e in d.events] == [0, 2, 3, 4, 5]
    assert (
        next(e for e in d.evidence if e.name == "quality").state == Finding.INCONCLUSIVE
    )
    flat = inspect_candidate(curve.with_fluxes((1.0,) * len(curve.times)), C, 4)
    assert flat.shape is None and flat.secondary is None and flat.inverted is None
    sparse = inspect_candidate(curve, C, 4, VettingConfig(max_windows=1))
    assert all(e.state == Finding.INCONCLUSIVE for e in sparse.evidence)
    assert not inspect_candidate(curve, C, 36).odd_even
    with pytest.raises(InvalidInput):
        inspect_candidate(curve, C, 48)
    with pytest.raises(InvalidInput):
        VettingConfig(phase_bins=11)


def test_handoff_and_extension() -> None:
    curve = binary()
    evaluation = evaluate_detrending(
        curve, (Detrender(1.0),), families=(DurationFamily(1, 6, (1.0,)),)
    )
    handoff = CandidateHandoff(rank_scales(evaluation, BLSDetector()))
    original = refine_candidates(RefinementContext(curve, handoff))

    def extra(d: Diagnostics) -> VettingEvidence:
        return VettingEvidence("custom", Finding.MEASURED, str(len(d.events)))

    result = vet_candidates(curve, original, checks=(extra,))
    assert result.refinement is original and result.refinement.handoff is handoff
    assert result.candidates and all(
        v.source is r and v.diagnostics.evidence[-1].name == "custom"
        for v, r in zip(result.candidates, original.candidates, strict=True)
    )
    with pytest.raises(InvalidInput):
        vet_candidates(curve, original, checks=(extra, extra))


def test_interval_domains_and_replay() -> None:
    with pytest.raises(InvalidInput):
        calibrate_depth("x", (float("nan"),))
    assert calibrate_depth("x", ()).state == CalibrationState.INSUFFICIENT
    profile = calibrate_depth("x", tuple(float(i) for i in range(1, 100)))
    assert profile.widths("x", 2) == (
        CalibrationState.EXPERIMENTAL,
        (136.0, 180.0, 190.0),
    )
    assert profile.widths("y", 2) == (CalibrationState.OUTSIDE, ())
    with pytest.raises(InvalidInput):
        profile.widths("x", 0)
    doc = json.loads((ROOT / "v9" / "intervals.json").read_text())
    rows = doc["trials"]
    assert (
        len(rows) == 480 and json.loads(json.dumps(summarize(rows))) == doc["summary"]
    )
    with pytest.raises(ValueError):
        summarize(rows + rows)
