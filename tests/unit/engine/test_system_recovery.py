"""Check score-only recovery, branch accounting and protected baseline decisions."""

from dataclasses import dataclass, replace

import pytest

from benchmarks.multisignal_data import prepare
from benchmarks.multisignal_trials import Replay
from heimdall.core import (
    AdaptiveSearchConfig,
    InvalidInput,
    MultiSignalConfig,
    MultiSignalResult,
    RemovalMode,
    ScientificReview,
    StopReason,
)
from heimdall.engine import (
    MultiSignalStrategies,
    NumericalCurve,
    recover_system,
    search_adaptive,
    search_system,
)


@pytest.fixture(scope="module")
def double() -> MultiSignalResult:
    _, curve, cfg, review, _, _ = prepare(("double", 4))
    return search_system(
        curve, cfg, strategies=MultiSignalStrategies(search=Replay(curve, review))
    )


def test_settings(double: MultiSignalResult) -> None:
    with pytest.raises(InvalidInput):
        AdaptiveSearchConfig(beam_width=4)
    with pytest.raises(InvalidInput):
        AdaptiveSearchConfig(minimum_duration_snr=float("nan"))
    with pytest.raises(InvalidInput):
        recover_system(double, AdaptiveSearchConfig(max_signals=1))
    result = recover_system(double, AdaptiveSearchConfig(max_signals=2))
    assert not result.branches
    assert [s.candidate for s in result.signals] == [
        s.candidate for s in double.signals
    ]
    assert all(s.removal_eligible for s in result.signals)
    assert any(s.original.excluded_samples for s in result.signals)
    assert result.expanded == (3,)
    assert any("budget" in r.recovery_rejections for r in result.assessments)


def test_shallow_detection_only() -> None:
    _, curve, cfg, review, truth, _ = prepare(("single", 144))
    result = search_adaptive(
        curve, cfg, strategies=MultiSignalStrategies(search=Replay(curve, review))
    )
    assert result.baseline.stop == StopReason.EXHAUSTED
    assert not result.baseline.signals
    (signal,) = result.signals
    assert signal.legacy_rejections == ("score",)
    assert signal.detected and signal.independent and signal.original.supported
    assert not signal.removal_eligible and not signal.follow_up
    assert signal.candidate.period_days == pytest.approx(truth[0].period_days, rel=0.01)
    assert not recover_system(
        result.baseline, AdaptiveSearchConfig(minimum_leave_one_out=1e4)
    ).signals


@dataclass
class Fixed:
    review: ScientificReview

    def search(
        self, curve: NumericalCurve, settings: MultiSignalConfig
    ) -> ScientificReview:
        return self.review


def limited(double: MultiSignalResult) -> MultiSignalResult:
    cfg = replace(double.settings, max_iterations=1)
    return search_system(
        NumericalCurve(double.original),
        cfg,
        strategies=MultiSignalStrategies(
            search=Fixed(double.iterations[0].assessment.source)
        ),
    )


def test_budget_and_beam(double: MultiSignalResult) -> None:
    base = limited(double)
    methods = MultiSignalStrategies(
        search=Fixed(double.iterations[1].assessment.source)
    )
    out = recover_system(
        base, AdaptiveSearchConfig(extra_searches=1, beam_width=3), strategies=methods
    )
    assert out.extra_searches == 1 and out.branches[0].retained
    assert out.branches[0].proposal.mode == RemovalMode.MASK
    assert out.branches[0].mask_width <= 1.5
    assert out.baseline.residual is base.original
    assert any(a.branch == 1 for a in out.signals)
    wide = recover_system(
        base, AdaptiveSearchConfig(extra_searches=4, beam_width=3), strategies=methods
    )
    assert 1 < wide.extra_searches <= 4
    assert any(b.parent for b in wide.branches)
    assert len({b.proposal.residual.fluxes for b in wide.branches}) == len(
        wide.branches
    )
    assert len(wide.signals) == 2
    again = recover_system(
        double,
        AdaptiveSearchConfig(beam_width=3, adaptive_mask=False),
        strategies=methods,
    )
    assert all(b.mask_width == 1.5 for b in again.branches)
    assert all(
        b.proposal.residual.times != double.residual.times for b in again.branches
    )


def test_rejected_removal(double: MultiSignalResult) -> None:
    base = limited(double)
    cfg = replace(base.settings, minimum_retained=1.0)
    result = recover_system(replace(base, settings=cfg))
    assert not result.extra_searches and result.branches[0].stop == StopReason.SUPPORT
    strict = replace(cfg, removal=replace(cfg.removal, mode=RemovalMode.PHYSICAL))
    assert not recover_system(replace(base, settings=strict)).branches


def test_missing_local_baseline() -> None:
    from heimdall.core import LightCurve, TransitCandidate
    from heimdall.engine import reassess

    box = TransitCandidate(2, 2457000, 0.01)
    curve = LightCurve((2457000.0, 2457002.0, 2457004.0), (0.99, 0.99, 0.99))
    result = reassess(curve, box, 2.0, (), AdaptiveSearchConfig())
    assert not result.supported and result.events == 0


def test_recheck_veto(double: MultiSignalResult) -> None:
    from heimdall.core import EligibilityAssessment, LightCurve, SignalSupportAssessment
    from heimdall.engine import CoherentSupport

    class Optimistic:
        def assess(
            self,
            row: EligibilityAssessment,
            iteration: int,
            curve: LightCurve,
            peers: tuple[SignalSupportAssessment, ...],
            independent: bool,
            baseline: MultiSignalConfig,
            settings: AdaptiveSearchConfig,
        ) -> SignalSupportAssessment:
            proposal = CoherentSupport().assess(
                row, iteration, curve, peers, independent, baseline, settings
            )
            return replace(
                proposal,
                detected=True,
                original=replace(proposal.original, supported=True),
            )

    # A favorable proposal still has to pass the independent original-curve check.
    out = recover_system(
        limited(double),
        AdaptiveSearchConfig(extra_searches=0, minimum_contrast=1e8),
        support=Optimistic(),
    )
    assert len(out.signals) == 1
    assert not out.signals[0].original.supported
