"""Posterior correctness, calibration safeguards and deterministic failure paths."""

from dataclasses import replace
from math import log, pi

import numpy as np
import pytest
from numpy.typing import NDArray

from benchmarks.physical_injections import inputs
from heimdall.core import (
    AssessmentConfig,
    FitStatus,
    InferenceConfig,
    InferenceStatus,
    InvalidInput,
    LikelihoodConfig,
    NoiseLaw,
    PhysicalPrior,
    SamplerConfig,
)
from heimdall.engine import (
    Chain,
    Metropolis,
    ObservationNoise,
    TransitDensity,
    assess_transit,
    infer_transit,
)
from heimdall.engine.inference.diagnostics import diagnose
from heimdall.engine.inference.sampling import _axis
from heimdall.engine.modeling.fitting import _Problem, prepare

type Vector = NDArray[np.float64]
SMALL = SamplerConfig(chains=2, warmup=16, draws=32, predictive_draws=4)
FAST = AssessmentConfig(0, 0)


def test_limits() -> None:
    with pytest.raises(InvalidInput):
        PhysicalPrior("impact", 0, 1, (0.0, 0.0))
    with pytest.raises(InvalidInput):
        LikelihoodConfig(correlation=1.0)
    with pytest.raises(InvalidInput):
        SamplerConfig(draws=1)
    with pytest.raises(InvalidInput):
        InferenceConfig(priors=(PhysicalPrior("jitter", 0, 0.1),))


def test_normal_chain() -> None:
    settings = SamplerConfig(chains=4, warmup=500, draws=4000)

    def normal(v: Vector) -> tuple[float, float]:
        val = -float(v @ v) / 2
        return val, val

    sampler = Metropolis()
    chains = np.array(
        [
            sampler.run(
                normal, np.array([i * 1.0, -i * 1.0]), np.eye(2), settings, seed
            ).draws
            for i, seed in enumerate(np.random.SeedSequence(1).spawn(4))
        ]
    )
    for v in chains.T:
        assert abs(v.mean()) < 0.1
        assert abs(v.std() - 1) < 0.1
        assert diagnose(v.T, settings).passed
    assert not diagnose(np.ones((4, 128)), settings).passed
    assert not diagnose(chains[:, :, 0] + np.arange(4)[:, None] * 4, settings).passed
    with pytest.raises(InvalidInput):
        sampler.run(
            lambda v: (0.0, -np.inf),
            np.zeros(2),
            np.eye(2),
            settings,
            np.random.SeedSequence(1),
        )


def test_change_of_variables() -> None:
    for b in (0.1, 1.02):
        y = np.array([3.0, 0.0, 0.1, b, 0.09])
        step = np.array([0, 0, 0, 0, 1e-7])
        derivative = (_axis(y + step)[0][4] - _axis(y - step)[0][4]) / 2e-7
        assert np.exp(_axis(y)[1]) == pytest.approx(abs(derivative), rel=1e-7)
    assert _axis(np.zeros(5))[1] == -np.inf


def test_likelihood_and_ar_reset() -> None:
    curve, box, truth, cfg = inputs(8)
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    law = ObservationNoise(p, LikelihoodConfig(NoiseLaw.AR1))
    assert np.all(law.rho[np.diff(p.group) != 0] == 0)
    z = np.random.default_rng(44).normal(size=len(p.y))
    expected = 0.0
    for group in np.unique(p.group):
        rows = np.flatnonzero(p.group == group)
        corr = 0.5 ** abs(np.subtract.outer(rows, rows))
        expected -= 0.5 * (
            z[rows] @ np.linalg.solve(corr, z[rows]) + np.linalg.slogdet(corr)[1]
        )
    expected -= np.sum(np.log(p.dy)) + 0.5 * len(z) * log(2 * pi)
    assert law.log_density(z * p.dy, 0.0) == pytest.approx(expected, abs=0.001)
    assert np.isfinite(law.replicate(np.random.default_rng(1), 0)).all()
    normal = ObservationNoise(p, LikelihoodConfig())
    assert normal.log_density(z * p.dy, 0) == pytest.approx(
        -0.5 * (z @ z + len(z) * log(2 * pi)) - np.log(p.dy).sum()
    )


@pytest.mark.parametrize("law", list(NoiseLaw))
def test_inference(law: NoiseLaw) -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    settings = InferenceConfig(
        SMALL,
        LikelihoodConfig(law, unit_baseline=True),
        (
            PhysicalPrior("dilution", 0, 0.2, (0.05, 0.05)),
            PhysicalPrior("u1", 0.2, 0.4),
            PhysicalPrior("u2", 0.1, 0.3),
        ),
        density=(1500.0, 500.0),
    )
    result = infer_transit(curve, a, settings)
    assert result.source is a and result.status == InferenceStatus.UNCONVERGED
    post = result.posterior
    assert post and not any(b.eligible for s in post.summaries for b in s.intervals)
    assert 0 <= post.grazing_probability <= 1
    assert ("jitter" in post.names) == (law == NoiseLaw.JITTER)
    assert len(post.predictive.mean_flux) == a.fit.samples
    assert np.all(np.array(post.predictive.lower) <= np.array(post.predictive.upper))
    assert (
        len(post.maximum_likelihood) == len(post.maximum_posterior) == len(post.names)
    )
    assert post.names[-3:] == ("inclination_degrees", "duration_hours", "ingress_hours")
    assert all(
        b.equal_tail[0] <= b.equal_tail[1] and b.shortest[0] <= b.shortest[1]
        for s in post.summaries
        for b in s.intervals
    )


def test_checkpoints_and_recovery() -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(
        curve, box, truth.duration_hours, replace(cfg, max_evaluations=1), FAST
    )
    assert a.fit.status == FitStatus.LIMIT
    settings = InferenceConfig(SMALL)
    cache: dict[str, Chain] = {}
    result = infer_transit(curve, a, settings, checkpoints=cache)
    assert result.recovery and result.recovery.fit.solution and result.posterior
    assert len(cache) == 2
    cache.popitem()
    assert infer_transit(curve, a, settings, checkpoints=cache) == result
    cache[next(iter(cache))].draws[0, 2] = -1
    assert (
        infer_transit(curve, a, settings, checkpoints=cache).status
        == InferenceStatus.FAILED
    )
    fallback = infer_transit(curve, a, replace(settings, recovery_evaluations=0))
    assert fallback.posterior and fallback.geometry_status == "numerically_unresolved"
    bad = replace(settings, priors=(PhysicalPrior("impact", 2, 3),))
    assert infer_transit(curve, a, bad).status == InferenceStatus.FAILED
    with pytest.raises(InvalidInput):
        infer_transit(curve, replace(a, fit=replace(a.fit, backend="other")), settings)


def test_support_and_physical_bounds() -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, 50.0, cfg, FAST)
    assert infer_transit(curve, a).status == InferenceStatus.SUPPORT
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    target = TransitDensity(p, InferenceConfig(SMALL))
    assert target(target.upper + 1) == (-np.inf, -np.inf)
    assert all(target.valid(x) for x in target.prior_sample(np.random.default_rng(12)))


def test_reject_outside_chord_domain() -> None:
    from heimdall.engine import ContactMetropolis

    start = np.array([2.0, 2457001.0, 0.1, 0.5, 8.0])
    run = ContactMetropolis().run(
        lambda x: (0.0, 0.0), start, np.eye(5) * 1e8, SMALL, np.random.SeedSequence(8)
    )
    assert run.acceptance == 0 and np.allclose(run.draws, start)


def test_interval_eligibility_by_level() -> None:
    from heimdall.core import (
        ConstraintState,
        ParameterAssessment,
        ParameterInterval,
        PhysicalUncertainty,
    )

    p = ParameterAssessment(
        "impact",
        ConstraintState.WELL_CONSTRAINED,
        PhysicalUncertainty.UNCALIBRATED,
        (
            ParameterInterval("envelope", 0.68, ((0.2, 0.5),), True),
            ParameterInterval("envelope", 0.95, ((None, 0.9),), False),
        ),
        (),
        None,
    )
    assert p.eligible(0.68) and not p.eligible(0.95)
    assert not replace(p, state=ConstraintState.WEAK).eligible(0.68)


def test_unresolved_classification() -> None:
    from heimdall.core import GeometryState

    curve, box, truth, cfg = inputs(8)
    assessment = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    assert assessment.geometry
    for correlations, expected in [
        ((), "numerically_unresolved"),
        (assessment.geometry.correlations, "observationally_unresolved"),
    ]:
        geometry = replace(
            assessment.geometry,
            state=GeometryState.UNRESOLVED,
            correlations=correlations,
        )
        result = infer_transit(
            curve, replace(assessment, geometry=geometry), InferenceConfig(SMALL)
        )
        assert result.geometry_status == expected
