"""Verify statistics against simple boxes and independently calculated controls."""

from dataclasses import replace
from math import sqrt

import numpy as np
import pytest

from heimdall.core import (
    BLSConfig,
    DetectionPeak,
    EmpiricalNull,
    InvalidInput,
    LightCurve,
    RankingConfig,
    Statistic,
    TransitCandidate,
)
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DetrendingEvaluation,
    DurationFamily,
    NumericalCurve,
    associate,
    efficiencies,
    evaluate_detrending,
    rank_scales,
)
from heimdall.engine.detection.events import Samples, evidence


def test_significance() -> None:
    with pytest.raises(InvalidInput):
        RankingConfig(consensus_bonus=-1)
    for controls in ((), (float("nan"),)):
        with pytest.raises(InvalidInput):
            EmpiricalNull(controls)
    null = EmpiricalNull((2.0, 3.0, 4.0))
    assert null.probability(3) == 0.75
    assert null.probability(5) == 0.25
    with pytest.raises(InvalidInput):
        null.probability(float("inf"))
    assert efficiencies(np.ones(5), 0, 2) == (None, None)
    power = np.array([1.0, 2.0, 7.0, 4.0, 5.0])
    global_sde, local = efficiencies(power, 2, 2)
    assert global_sde == pytest.approx((7 - power.mean()) / power.std())
    assert local == pytest.approx(4 / (1.482602218505602 * 1.5))


def test_event_support() -> None:
    data = Samples(
        np.arange(6.0), np.array([0.9, 1.0, 0.8, 1.0, 1.1, 1.0]), np.ones(6) * 100, 1.0
    )
    peak = DetectionPeak(
        0, TransitCandidate(2.0, 0.0, 0.1), 1.0, 0.01, 10.0, 3, 3, None
    )
    stats = evidence(data, peak, 0.0)
    assert stats.support == pytest.approx(2 / 3)
    assert stats.dominance == pytest.approx(2 / 3)
    assert stats.effective_events == pytest.approx(1.8)
    assert stats.events[0].error == pytest.approx(sqrt(0.01 + 0.01 / 3))
    assert stats.events[1].without_snr == pytest.approx(0.0, abs=1e-10)
    assert stats.events[2].snr < 0
    flat = evidence(replace(data, flux=np.ones(6)), peak, 0.0)
    assert flat.effective_events == flat.dominance == 0


def test_multiscale_ranking() -> None:
    t = np.arange(0, 20, 1 / 48)
    y = 1 + np.random.default_rng(3).normal(0, 0.0001, len(t))
    y[abs(t % 2.0396 - 0.4) < 0.055] -= 0.006
    families = (DurationFamily(1, 3, (1.0, 2.0)),)

    def evaluate(flux: tuple[float, ...]) -> DetrendingEvaluation:
        return evaluate_detrending(
            NumericalCurve(LightCurve(tuple(t), flux)),
            (Detrender(1.0),),
            families=families,
        )

    detector = BLSDetector(
        BLSConfig(min_period_days=1.8, max_period_days=2.3, grid_size=51, min_snr=1e6)
    )
    evaluation = evaluate(tuple(y))
    base = rank_scales(evaluation, detector)
    config = RankingConfig(refine=1, consensus_bonus=0.2)
    improved = rank_scales(evaluation, detector, config)
    assert base.searches == improved.searches and all(
        not r.candidates for r in base.searches
    )
    group = improved.groups[0]
    assert len(group.members) == 2
    first = group.members[0]
    assert first.original in base.searches[first.scale].peaks
    assert abs(first.peak.candidate.period_days - 2.0396) < 0.005
    assert first.peak != first.original
    assert first.evidence.support == 1 and first.peak.event_count == len(
        first.evidence.events
    )
    assert first.sde and first.local_sde and first.beta_snr and first.duration_snr
    assert improved.maximum == pytest.approx(1.1 * first.peak.snr)
    for method in Statistic:
        assert (
            associate(group.members, 20.0, RankingConfig(method, event_weight=0.25))[
                0
            ].score
            is not None
        )
    missing = replace(first, beta_snr=None)
    assert associate((missing,), 20.0, RankingConfig(Statistic.BETA))[0].score is None
    doubled = replace(
        first,
        scale=5,
        peak=replace(
            first.peak,
            candidate=replace(
                first.peak.candidate, period_days=2 * first.peak.candidate.period_days
            ),
        ),
    )
    pair = associate((first, doubled), 20.0, config)
    assert pair[1].harmonic_of_primary == "2:1"
    assert not rank_scales(evaluate((1.0,) * len(t)), detector).groups


def test_refinement_respects_event_and_width_limits() -> None:
    from heimdall.engine import DetectionContext
    from heimdall.engine.detection.events import refine, samples

    t = np.arange(0, 5, 1 / 96)
    y = np.where(abs(t % 2 - 0.5) < 0.045, 0.99, 1.0)
    curve = NumericalCurve(LightCurve(tuple(t), tuple(y)))
    detector = BLSDetector(
        BLSConfig(
            min_period_days=1.9,
            max_period_days=2.1,
            durations_hours=(2.0,),
            grid_size=11,
        )
    )
    result = detector.search(DetectionContext(curve))
    peak = result.peaks[0]
    assert (
        refine(
            samples(curve, result),
            result,
            peak,
            replace(detector.settings, min_events=4),
        )
        == peak
    )
