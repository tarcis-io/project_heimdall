"""Decisions are separable from measurement reliability and blind ranking."""

from dataclasses import replace

import pytest

from benchmarks.priority_trials import batch
from heimdall.core import (
    CandidatePriorities,
    GeometryState,
    PriorityPolicy,
    ReviewFlag,
    ReviewRoute,
    Severity,
)
from heimdall.engine import (
    ConservativePriorityPolicy,
    LegacyPriorityPolicy,
    ReliabilityAwarePolicy,
    SparseEventPolicy,
    prioritize_candidates,
    review_candidates,
    review_priorities,
)


@pytest.fixture(scope="module")
def baseline() -> CandidatePriorities:
    return prioritize_candidates(batch("evaluation", 3)[2])


def test_legacy_and_conservative(baseline: CandidatePriorities) -> None:
    legacy = review_priorities(baseline, LegacyPriorityPolicy())
    assert legacy.baseline is baseline
    for old, current in zip(baseline.candidates, legacy.candidates, strict=True):
        assert old is current.original
        assert (
            old.score == current.decision.score
            and old.queue.value == current.decision.route
        )
    result = review_priorities(baseline)
    assert result == review_priorities(baseline)
    first, second = result.candidates[:2]
    assert first.decision.route == ReviewRoute.FOLLOW_UP
    assert second.decision.route == ReviewRoute.ALIAS
    assert second.evidence.alternatives == (1,)
    assert first.evidence.alternatives == (2,)
    assert all(
        r.decision.score == sum(value for _, value in r.decision.contributions)
        for r in result.candidates
        if r.decision.score is not None
    )
    strict = review_priorities(baseline, ConservativePriorityPolicy())
    assert strict.candidates[0].decision.route == ReviewRoute.REVIEW
    assert strict.candidates[1].decision == second.decision
    assert all(
        r.decision.route == ReviewRoute.ABSTAIN
        for r in review_priorities(baseline, SparseEventPolicy()).candidates
    )


def test_shared_risk_and_support(baseline: CandidatePriorities) -> None:
    first = review_priorities(baseline).candidates[0]
    strategy = ReliabilityAwarePolicy()
    e = first.evidence
    row = first.original
    for copies in (1, 4):
        flags = e.flags + (ReviewFlag("vetting", Severity.MAJOR, "secondary"),) * copies
        d = strategy.decide(row, replace(e, flags=flags), baseline.policy)
        assert d.route == ReviewRoute.REVIEW
        assert e.blind_score and d.score == e.blind_score - 3
    assert strategy.decide(row, e, PriorityPolicy(minimum_events=10)).score is None
    assert (
        strategy.decide(
            row, replace(e, grazing=True, positive_cycles=3), baseline.policy
        ).route
        == ReviewRoute.REVIEW
    )
    assert (
        strategy.decide(row, replace(e, blind_score=2), baseline.policy).route
        == ReviewRoute.REVIEW
    )
    assert (
        strategy.decide(row, replace(e, blind_events=2), baseline.policy).score is None
    )


def test_unscored_and_partial(baseline: CandidatePriorities) -> None:
    g = baseline.candidates[0].evidence.group
    row = baseline.candidates[0]
    # Exercise invalid scores and unlinked evidence without mutating the baseline.
    partial = replace(
        row,
        evidence=replace(
            row.evidence,
            group=replace(g, score=float("nan")),
            vetted=None,
            refinement=None,
            profile=None,
        ),
    )
    result = review_priorities(replace(baseline, candidates=(partial,))).candidates[0]
    assert result.decision.score is None
    assert "positive blind score" in result.decision.reason
    assert result.evidence.use_blind


def test_grazing_and_competing_periods(baseline: CandidatePriorities) -> None:
    first, other = baseline.candidates[:2]
    p = first.evidence.profile
    assert p and p.source.source.geometry
    a = p.source.source
    assert a.geometry
    model = replace(a, geometry=replace(a.geometry, state=GeometryState.GRAZING))
    p = replace(p, source=replace(p.source, source=model))
    first = replace(first, evidence=replace(first.evidence, profile=p))
    group = other.evidence.group
    member = group.members[0]
    for scale, offset in ((1.0, 0.4), (1.5, 0.0)):
        x = member.peak.candidate
        shifted = replace(
            x, period_days=x.period_days * scale, epoch_bjd_tdb=x.epoch_bjd_tdb + offset
        )
        changed = replace(member, peak=replace(member.peak, candidate=shifted))
        competitor = replace(
            other,
            evidence=replace(other.evidence, group=replace(group, members=(changed,))),
        )
        result = review_priorities(replace(baseline, candidates=(first, competitor)))
        assert not result.candidates[0].evidence.alternatives
        assert result.candidates[0].evidence.grazing


@pytest.mark.parametrize("index", [11, 23])
def test_unsupported_grazing_falls_back(index: int) -> None:
    profiles = batch("evaluation", index)[2]
    review = review_candidates(profiles)
    first = review.candidates[0]
    assert first.original.score is None and first.original.evidence.rank == 1
    assert first.evidence.use_blind and first.evidence.positive_cycles >= 2
    assert (
        first.evidence.parameters
        == first.original.evidence.group.members[0].peak.candidate
    )
    assert first.decision.score is not None
    assert review.candidates[1].decision.route == ReviewRoute.ALIAS


def test_sparse_cycles() -> None:
    profiles = batch("sparse", 0)[2]
    result = review_candidates(profiles)
    first = result.candidates[0]
    assert first.decision.route == ReviewRoute.SPARSE
    assert first.evidence.predicted == 2 and first.evidence.covered_non_dips == 0
    v = first.original.evidence.vetted
    assert v
    one, two = v.diagnostics.events
    for events in (
        (one, one),
        (one, replace(two, depth_ppm=1e7)),
        (one, replace(two, depth_ppm=-1)),
    ):
        modified = replace(v, diagnostics=replace(v.diagnostics, events=events))
        row = replace(
            first.original, evidence=replace(first.original.evidence, vetted=modified)
        )
        reviewed = review_priorities(replace(result.baseline, candidates=(row,)))
        assert reviewed.candidates[0].decision.route == ReviewRoute.ABSTAIN
    assert (
        SparseEventPolicy()
        .decide(
            first.original,
            replace(first.evidence, covered_non_dips=1),
            result.baseline.policy,
        )
        .score
        is None
    )
