"""Evidence joins, fallback states, correlated scores and incompatible depths."""

from dataclasses import replace

import pytest

from benchmarks.priority_trials import batch
from heimdall.core import (
    CandidateProfiles,
    EventWeighting,
    EvidenceState,
    ExposureMode,
    Finding,
    InvalidInput,
    PosteriorState,
    PriorityPolicy,
    ProfileState,
    ReviewQueue,
    StrategyAttempt,
    StrategyConfig,
    StrategyResult,
    TransitProfile,
    VettedCandidate,
)
from heimdall.engine import NumericalCurve, adaptive_profile, prioritize_candidates


@pytest.fixture(scope="module")
def example() -> tuple[NumericalCurve, CandidateProfiles]:
    _, curve, profiles, _ = batch("evaluation", 3)
    return curve, profiles


def single(
    source: CandidateProfiles, p: TransitProfile, v: VettedCandidate
) -> CandidateProfiles:
    model = source.source.source
    vetting = model.vetting
    refined = replace(vetting.refinement, candidates=(v.source,))
    vetted = replace(vetting, refinement=refined, candidates=(v,))
    updated = replace(model, vetting=vetted, assessments=(p.source.source,))
    return CandidateProfiles(
        replace(source.source, source=updated, candidates=(p.source,)), (p,)
    )


def test_partial_and_identity(
    example: tuple[NumericalCurve, CandidateProfiles],
) -> None:
    curve, source = example
    vetted = source.source.source.vetting
    refined = vetted.refinement
    h = refined.handoff
    g = h.search.groups[0]
    for groups in ((g, g), (replace(g, members=()),)):
        with pytest.raises(InvalidInput):
            prioritize_candidates(replace(h, search=replace(h.search, groups=groups)))
    with pytest.raises(InvalidInput):
        prioritize_candidates(replace(refined, candidates=refined.candidates * 2))
    with pytest.raises(InvalidInput):
        prioritize_candidates(replace(vetted, candidates=vetted.candidates[::-1]))
    with pytest.raises(InvalidInput):
        prioritize_candidates(replace(vetted, candidates=()))
    with pytest.raises(InvalidInput):
        prioritize_candidates(replace(source, candidates=()))
    with pytest.raises(InvalidInput):
        prioritize_candidates(source, adaptive=())
    with pytest.raises(InvalidInput):
        prioritize_candidates(
            source, adaptive=(adaptive_profile(curve, source.candidates[1]), None)
        )
    for stage in (h, refined):
        result = prioritize_candidates(stage)
        assert len(result.candidates) == len(h.search.groups)
        assert all(
            r.score is None and r.queue == ReviewQueue.ABSTAIN
            for r in result.candidates
        )
    assert prioritize_candidates(vetted).candidates[0].queue == ReviewQueue.REVIEW
    assert not prioritize_candidates(
        replace(h, search=replace(h.search, groups=()))
    ).candidates


def test_scoring(example: tuple[NumericalCurve, CandidateProfiles]) -> None:
    _, source = example
    p = source.candidates[0]
    v = source.source.source.vetting.candidates[0]
    clean = replace(
        p,
        refined=None,
        timing=None,
        primary=replace(
            p.primary, depth=replace(p.primary.depth, state=ProfileState.UNCALIBRATED)
        ),
    )
    finding = replace(v.diagnostics.evidence[0], state=Finding.MEASURED)
    v = replace(v, diagnostics=replace(v.diagnostics, evidence=(finding,)))
    result = prioritize_candidates(single(source, clean, v)).candidates[0]
    assert result.queue == ReviewQueue.FOLLOW_UP
    assert result.score == v.source.group.score
    assert any(
        n.family == "timing" and n.state == EvidenceState.MISSING for n in result.notes
    )
    brightening = replace(
        clean,
        primary=replace(
            clean.primary, depth=replace(clean.primary.depth, deficit_ppm=-500)
        ),
    )
    inconsistent = prioritize_candidates(single(source, brightening, v)).candidates[0]
    assert inconsistent.queue == ReviewQueue.REVIEW
    assert any(n.state == EvidenceState.CONFLICT for n in inconsistent.notes)
    bad = replace(finding, state=Finding.REVIEW)
    for copies in (1, 4):
        flagged = replace(
            v, diagnostics=replace(v.diagnostics, evidence=(bad,) * copies)
        )
        row = prioritize_candidates(single(source, clean, flagged)).candidates[0]
        assert row.score == sum(value for _, value in row.contributions)
        assert result.score is not None and row.score == result.score - 3
        assert row.queue == ReviewQueue.REVIEW
    low = prioritize_candidates(source, PriorityPolicy(signal_cap=8))
    assert [r.evidence.rank for r in low.candidates[:2]] == [1, 2]
    assert any(n.family == "signal" for n in low.candidates[0].notes)
    sparse = replace(
        v, diagnostics=replace(v.diagnostics, events=v.diagnostics.events[:1] * 5)
    )
    assert prioritize_candidates(single(source, p, sparse)).candidates[0].score is None
    with pytest.raises(InvalidInput):
        PriorityPolicy(signal_cap=float("nan"))


def test_consistency(example: tuple[NumericalCurve, CandidateProfiles]) -> None:
    curve, source = example
    p = source.candidates[0]
    v = source.source.source.vetting.candidates[0]
    assert p.timing and p.timing.ephemeris and p.refined
    ep = p.timing.ephemeris
    cfg = StrategyConfig()
    attempt = StrategyAttempt(cfg.strategy, "test", (), grazing_mass=0.25)
    c = replace(
        p.source,
        inference=StrategyResult(p.source.source, cfg, (attempt,), (), ()),
        posterior_state=PosteriorState.EXPERIMENTAL,
    )
    timing = replace(
        p.timing,
        source=c,
        ephemeris=replace(
            ep,
            period_days=2 * p.primary.period_days,
            epoch_bjd_tdb=ep.epoch_bjd_tdb + 0.5,
        ),
    )
    shifted = replace(
        p,
        source=c,
        timing=timing,
        comparisons=(replace(p.comparisons[0], shift_seconds=1e8),),
        refined=replace(p.refined, depth=replace(p.refined.depth, deficit_ppm=50000)),
    )
    changed = single(source, shifted, v)
    row = prioritize_candidates(
        changed, PriorityPolicy(duration_fraction=0.00001)
    ).candidates[0]
    assert any(m.stage == "posterior" and m.value == 0.25 for m in row.measurements)
    reasons = " ".join(n.reason for n in row.notes)
    for text in (
        "harmonic alias",
        "epoch shift",
        "duration shift",
        "centers diverge",
        "Refolding",
    ):
        assert text in reasons
    a = adaptive_profile(curve, p)
    for exposure, aggregation in (
        (ExposureMode.OVERLAP, EventWeighting.MEAN),
        (ExposureMode.CENTER, EventWeighting.MEDIAN),
        (ExposureMode.CENTER, EventWeighting.MEAN),
    ):
        altered = replace(
            a,
            settings=replace(a.settings, exposure=exposure, aggregation=aggregation),
            depth_ppm=50000,
            refined_depth_ppm=None,
            state=ProfileState.UNSTABLE,
        )
        result = prioritize_candidates(source, adaptive=(altered, None)).candidates[0]
        measurement = result.measurements[-1]
        if aggregation == EventWeighting.MEDIAN:
            assert (
                measurement.error is None
                and "student" not in measurement.uncertainty_method
            )
        if exposure == ExposureMode.CENTER and aggregation == EventWeighting.MEAN:
            assert any("Adaptive center mean" in n.reason for n in result.notes)
        else:
            assert any(n.state == EvidenceState.INCOMPARABLE for n in result.notes)


def test_missing_and_unstable(
    example: tuple[NumericalCurve, CandidateProfiles],
) -> None:
    curve, source = example
    p = source.candidates[0]
    v = source.source.source.vetting.candidates[0]
    c = p.source
    fit = c.source.fit
    assert fit.solution and p.timing
    noisy = replace(fit, solution=replace(fit.solution, warnings=("ill conditioned",)))
    warned = replace(c, source=replace(c.source, fit=noisy, geometry=None))
    incomplete = replace(
        p,
        source=warned,
        timing=replace(p.timing, source=warned, ephemeris=None),
        refined=None,
        primary=replace(
            p.primary,
            depth=replace(
                p.primary.depth, deficit_ppm=None, state=ProfileState.UNAVAILABLE
            ),
        ),
    )
    a = adaptive_profile(curve, p)
    extra = replace(
        a,
        reference=incomplete,
        settings=replace(a.settings, exposure=ExposureMode.CENTER),
        state=ProfileState.UNCALIBRATED,
        refined_depth_ppm=60000,
    )
    row = prioritize_candidates(
        single(source, incomplete, v), adaptive=(extra,)
    ).candidates[0]
    assert any(n.reason == "ill conditioned" for n in row.notes)
    assert any("Adaptive refolding" in n.reason for n in row.notes)
    assert row.queue == ReviewQueue.REVIEW
    fallback = replace(p, source=replace(c, prediction=None), timing=None)
    row = prioritize_candidates(single(source, fallback, v)).candidates[0]
    assert any(
        n.family == "geometry" and n.state == EvidenceState.MISSING for n in row.notes
    )
    path = v.source.primary
    missing = replace(path, steps=(replace(path.steps[-1], fit=None),))
    refined = source.source.source.vetting.refinement
    result = prioritize_candidates(
        replace(refined, candidates=(replace(v.source, paths=(missing,)),))
    )
    assert result.candidates[0].score is None
