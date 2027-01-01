"""Analytical contacts, signed ephemeris covariance and inference provenance."""

from dataclasses import replace
from math import asin, pi, sqrt

import pytest

from benchmarks.physical_injections import inputs
from benchmarks.posterior import FAST
from heimdall.core import (
    CircularTransit,
    FitStatus,
    InferenceStrategy,
    InvalidInput,
    ParameterReliability,
    PhysicalUncertainty,
    PosteriorState,
    StrategyAttempt,
    StrategyConfig,
    StrategyResult,
    TransitAssessment,
    WeightedEstimate,
)
from heimdall.engine import assess_transit, characterize_transit


@pytest.fixture(scope="module")
def source() -> TransitAssessment:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    s = a.fit.solution
    assert s
    orbit = CircularTransit(3, 2457000, 0.1, 0, 10)
    cov = ((1e-8, -1e-8), (-1e-8, 4e-8))
    return replace(
        a,
        fit=replace(
            a.fit, solution=replace(s, orbit=orbit, covariance=cov, warnings=())
        ),
    )


def test_contacts(source: TransitAssessment) -> None:
    result = characterize_transit(source, (-1, 0, 1))
    assert (
        result.posterior_state == PosteriorState.DISABLED
        and result.grazing_mass is None
    )
    p = result.prediction
    assert p and p.timing_uncertainty == PhysicalUncertainty.UNCALIBRATED
    assert p.duty_fraction == pytest.approx(asin(0.11) / pi)
    assert p.full_duration_hours is not None
    assert p.full_duration_hours == pytest.approx(72 * asin(0.09) / pi)
    assert p.ingress_hours == pytest.approx(
        (p.duration_hours - p.full_duration_hours) / 2
    )
    for n, event in zip((-1, 0, 1), p.contacts, strict=True):
        assert event.second and event.third
        assert event.first < event.second < event.center < event.third < event.fourth
        assert event.center == 2457000 + 3 * n
        assert (event.fourth - event.first) * 24 == pytest.approx(p.duration_hours)
        assert (event.third - event.second) * 24 == pytest.approx(p.full_duration_hours)
        assert event.center_sigma_seconds == pytest.approx(
            8.64 * sqrt(n * n - 2 * n + 4)
        )


@pytest.mark.parametrize("impact", [0.9, 1.01])
def test_inner_tangency(source: TransitAssessment, impact: float) -> None:
    s = source.fit.solution
    assert s
    s = replace(s, orbit=replace(s.orbit, impact=impact), covariance=())
    p = characterize_transit(
        replace(source, fit=replace(source.fit, solution=s))
    ).prediction
    assert p and p.ingress_hours is p.full_duration_hours is None
    assert p.timing_uncertainty == PhysicalUncertainty.UNAVAILABLE
    e = p.contacts[0]
    assert e.second is e.third is e.center_sigma_seconds is None


def test_abstention(source: TransitAssessment) -> None:
    for cycles in ((), (0, 0), (2, 1), (True,)):
        with pytest.raises(InvalidInput):
            characterize_transit(source, cycles)
    limited = replace(source, fit=replace(source.fit, status=FitStatus.LIMIT))
    assert characterize_transit(limited).prediction is None
    s = source.fit.solution
    assert s
    invalid = replace(s, covariance=((1.0, 1.0), (1.0, 1.0)))
    p = characterize_transit(
        replace(source, fit=replace(source.fit, solution=invalid))
    ).prediction
    assert p and p.contacts[0].center_sigma_seconds is None


def test_evidence(source: TransitAssessment) -> None:
    m = InferenceStrategy
    failed = StrategyAttempt(m.METROPOLIS, "primary", ("budget_exhausted",))
    r = StrategyResult(source, StrategyConfig(), (failed,), (), ())
    base = characterize_transit(source)
    failure = characterize_transit(source, inference=r)
    assert (
        failure.posterior_state == PosteriorState.FAILED
        and failure.grazing_mass is None
    )
    est = WeightedEstimate("impact", 0.93, ((0.95, 0.8, 1.02),), 0.4)
    param = ParameterReliability("impact", "degenerate", est, None, None, None)
    good = StrategyAttempt(
        m.NESTED, "failed_primary", (), grazing_mass=0.25, parameters=(param,)
    )
    r = replace(r, attempts=(failed, good), parameters=(param,))
    linked = characterize_transit(source, inference=r)
    assert linked.prediction == failure.prediction == base.prediction
    assert linked.posterior_state == PosteriorState.EXPERIMENTAL
    assert linked.inference is r and linked.grazing_mass == 0.25
    for bad in (
        replace(r, source=replace(source)),
        replace(r, attempts=()),
        replace(r, calibrated=True),
        replace(r, parameters=()),
        replace(r, attempts=(replace(good, grazing_mass=1.1),)),
        replace(r, parameters=(replace(param, estimate=replace(est, eligible=True)),)),
    ):
        with pytest.raises(InvalidInput):
            characterize_transit(source, inference=bad)
