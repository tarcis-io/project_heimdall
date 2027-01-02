"""An eligibility pathway never changes a score or substitutes a depth definition."""

from dataclasses import replace

import pytest

from benchmarks.eligibility_data import Sample, sample
from heimdall.core import (
    EligibilityConfig,
    EligibilityState,
    EvidencePath,
    InvalidInput,
    RecoveryConfig,
    RecoveryState,
    ReviewFlag,
    ReviewRoute,
    Severity,
    TimingReference,
    TransitCandidate,
)
from heimdall.engine import (
    Detrender,
    FollowUpPolicy,
    assess_follow_up,
    recover_timing,
    timing_alignment,
)


@pytest.fixture(scope="module")
def grazing() -> Sample:
    return sample(("grazing", 0))


def test_independent_support(grazing: Sample) -> None:
    _, _, review, _ = grazing
    result = assess_follow_up(review)
    assert all(
        x.source is y for x, y in zip(result.candidates, review.candidates, strict=True)
    )
    first = result.candidates[0]
    row = first.source
    assert row.decision.route == ReviewRoute.REVIEW
    assert not first.measurements[0].available
    assert first.selected == EvidencePath.OVERLAP
    assert first.state == EligibilityState.FOLLOW_UP
    assert result.candidates[1].state != EligibilityState.FOLLOW_UP
    assert result.candidates[-1].state == EligibilityState.ABSTAIN
    policy = FollowUpPolicy()
    e = row.original.evidence
    assert e.adaptive and e.vetted
    model = replace(
        row, original=replace(row.original, evidence=replace(e, adaptive=None))
    )
    assert policy.assess(model, review).selected == EvidencePath.MODEL
    events = replace(
        row,
        original=replace(
            row.original, evidence=replace(e, adaptive=None, profile=None)
        ),
    )
    assert policy.assess(events, review).selected == EvidencePath.EVENTS
    strict = FollowUpPolicy(EligibilityConfig(event_snr=1e9))
    limited = strict.assess(row, review)
    assert limited.selected is None and "no_supported_measurement" in limited.blockers
    negative = replace(e, adaptive=replace(e.adaptive, depth_ppm=-1))
    blocked = policy.assess(
        replace(row, original=replace(row.original, evidence=negative)), review
    )
    assert (
        "nonpositive_overlap" in blocked.blockers
        and blocked.state == EligibilityState.REVIEW
    )
    with pytest.raises(InvalidInput):
        EligibilityConfig(minimum_events=1)


def test_veto_and_box_width() -> None:
    _, _, review, _ = sample(("resolved", 0))
    row = review.candidates[0]
    box = row.original.evidence
    r = box.refinement
    assert r and r.primary.final
    path = r.primary
    assert path.final
    changed = replace(
        path.steps[-1],
        fit=replace(path.final, duration_hours=r.initial.duration_hours * 1.5),
    )
    other = replace(
        box, refinement=replace(r, paths=(replace(path, steps=(changed,)),))
    )
    depth = ReviewFlag("depth", Severity.MAJOR, "Box depth changed by 500 ppm")
    warning = ReviewFlag("vetting", Severity.MAJOR, "secondary")
    evidence = replace(row.evidence, flags=(depth, warning, warning))
    case = replace(
        row, original=replace(row.original, evidence=other), evidence=evidence
    )
    assessment = FollowUpPolicy().assess(case, review)
    assert assessment.blockers == ("vetting: secondary",)
    assert any("Different box widths" in s for s in assessment.cautions)
    same = replace(
        case, original=replace(row.original, evidence=replace(box, refinement=None))
    )
    assert len(FollowUpPolicy().assess(same, review).blockers) == 2


def test_alignment() -> None:
    ref = TimingReference(3, 100, 2.4)
    x = TransitCandidate(3.01, 99.98, 0.01)
    a = timing_alignment(x, ref, (0, 1, 2, 3, 4), future_cycles=2)
    assert a.original_epoch == pytest.approx(-0.2)
    assert a.midpoint == pytest.approx(0)
    assert a.period_error_seconds == pytest.approx(864)
    assert a.drift == pytest.approx(0.4)
    assert a.maximum == pytest.approx(0.2)
    assert a.rms == pytest.approx(0.02**0.5)
    assert a.future == pytest.approx(0.4)
    for p, label in ((1.5, "half"), (6.0, "double")):
        assert (
            timing_alignment(replace(x, period_days=p), ref, (0, 2)).harmonic == label
        )
    for cycles in ((), (0, 0), (1, 0)):
        with pytest.raises(InvalidInput):
            timing_alignment(x, ref, cycles)
    with pytest.raises(InvalidInput):
        TimingReference(1, 100, 24)
    with pytest.raises(InvalidInput):
        RecoveryConfig(minimum_events=2)


def test_timing_support(grazing: Sample) -> None:
    _, curve, review, _ = grazing
    row = review.candidates[0]
    timing = recover_timing(curve, row)
    assert timing.source is row and timing.primary.state == RecoveryState.CONVERGED
    assert timing.primary.ephemeris and timing.primary.ephemeris.covariance[2] > 0
    assert (
        timing.primary.candidate
        and timing.primary.candidate is not row.evidence.parameters
    )
    assert [t.ratio for t in timing.harmonics] == [0.5, 2.0]
    assert (
        recover_timing(curve, row, RecoveryConfig(max_cycles=4)).primary.state
        == RecoveryState.UNSUPPORTED
    )
    flat = curve.with_fluxes((1.0,) * len(curve.times))
    missing = recover_timing(flat, row)
    assert (
        missing.primary.candidate is None
        and missing.primary.state == RecoveryState.UNSUPPORTED
    )
    unstable = recover_timing(curve, row, RecoveryConfig(max_rms_durations=1e-9))
    assert (
        unstable.primary.state == RecoveryState.UNSTABLE
        and unstable.primary.candidate is None
    )
    with pytest.raises(InvalidInput):
        recover_timing(curve.remove_trend(Detrender(2.0).estimate(curve)), row)
