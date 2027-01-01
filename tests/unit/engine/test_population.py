"""Numerical checks independent of the fit summaries."""

from dataclasses import astuple, replace

import numpy as np
import pytest

from benchmarks.physical_injections import inputs
from benchmarks.posterior import FAST
from heimdall.core import (
    Coordinates,
    InferenceConfig,
    InvalidInput,
    LikelihoodConfig,
    NoiseLaw,
    PhysicalBaseline,
    PopulationConfig,
    SamplerConfig,
)
from heimdall.engine import Chain, assess_transit, robust_infer_transit
from heimdall.engine.inference import regions, robust
from heimdall.engine.inference.continuum import LocalDensity
from heimdall.engine.inference.coordinates import decode, encode
from heimdall.engine.inference.population import Population, mixing
from heimdall.engine.modeling.fitting import _Problem, prepare

BUDGET = SamplerConfig(chains=2, draws=24, warmup=6, predictive_draws=40)
SMALL = PopulationConfig(InferenceConfig(BUDGET), walkers=3, evaluations=5)


@pytest.mark.parametrize("kind", list(Coordinates))
def test_jacobian(kind: Coordinates) -> None:
    for b in (0.25, 1.01):
        x = np.array([3.0, 0.0, 0.1, b, 8.0])
        y = encode(x, kind)
        point, jac = decode(y, kind)
        np.testing.assert_allclose(point, x)
        numerical = np.array(
            [
                (decode(y + h, kind)[0] - decode(y - h, kind)[0]) / 2e-6
                for h in np.eye(5) * 1e-6
            ]
        )
        assert np.linalg.slogdet(numerical)[1] == pytest.approx(jac, abs=1e-6)


def test_invalid() -> None:
    with pytest.raises(InvalidInput):
        replace(SMALL, temperatures=(1.0, 0.1))
    with pytest.raises(ValueError):
        decode(np.zeros(5), Coordinates.CONTACT)
    with pytest.raises(ValueError):
        decode(np.array([1.0, 0.0, -1.0, 2.0, 0.0]), Coordinates.DURATION)


@pytest.mark.parametrize(
    "settings",
    [
        SMALL,
        replace(SMALL, moving_average=True),
        replace(
            SMALL,
            inference=InferenceConfig(BUDGET, LikelihoodConfig(NoiseLaw.AR1)),
            infer_ar=True,
        ),
        replace(SMALL, baseline=PhysicalBaseline.CONSTANT),
        replace(
            SMALL,
            baseline=PhysicalBaseline.FIXED,
            inference=InferenceConfig(BUDGET, LikelihoodConfig(NoiseLaw.STUDENT)),
        ),
    ],
)
def test_marginal_density(settings: PopulationConfig) -> None:
    curve, box, truth, cfg = inputs(8)
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    target = LocalDensity(p, settings)
    point = np.array(astuple(truth))
    if settings.infer_ar:
        point = np.append(point, 0.38)
    ll, model, noise = target.evaluate(point, np.random.default_rng(5))
    assert np.all(np.isfinite(model + noise))
    assert target(point)[0] == ll
    m = target.predict(point)[0]
    if not target.joint:
        assert ll == target.noise.log_density(p.y - m, 0.0)
        return
    expected = 0.0
    for g in np.unique(p.group):
        ix = np.flatnonzero(p.group == g)
        lag = abs(np.subtract.outer(ix, ix))
        corr = np.eye(len(ix))
        if settings.infer_ar:
            corr = 0.38 ** (abs(np.subtract.outer(p.t[ix], p.t[ix])) / target.cadence)
        if settings.moving_average:
            corr = np.maximum(0.0, 1 - lag / 4)
        cov = corr * np.outer(p.dy[ix], p.dy[ix])
        level = settings.continuum_sd * m[ix]
        cov += np.outer(level, level)
        if settings.baseline == PhysicalBaseline.LINEAR:
            slope = level * p.t[ix] / p.d
            cov += np.outer(slope, slope)
        r = p.y[ix] - m[ix]
        expected -= 0.5 * (
            r @ np.linalg.solve(cov, r)
            + np.linalg.slogdet(cov)[1]
            + len(ix) * np.log(2 * np.pi)
        )
    assert ll == pytest.approx(expected, abs=1e-6)


def test_exploration() -> None:
    draws = np.zeros((24, 5))
    chain = Chain(draws, np.zeros(24), np.zeros(24), 0.5)
    pop = Population(chain, (), 0)
    assert mixing([pop, pop], BUDGET, False, True).grazing_mass == 0.0
    assert mixing([pop, pop], BUDGET, True, True).grazing_mass is None
    draws[::2, 3] = 1.0
    cfg = replace(BUDGET, min_bulk=1)
    assert mixing([pop, pop], cfg, True, True).grazing_mass == 0.5
    hot = Population(chain, (0.3,), 0)
    assert mixing([hot, hot], cfg, True, True).grazing_mass is None


def test_checkpoints_and_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    with pytest.raises(InvalidInput):
        robust_infer_transit(
            curve, replace(a, fit=replace(a.fit, backend="unknown")), SMALL
        )
    cache: dict[str, Population] = {}
    settings = replace(SMALL, temperatures=(1.0, 3.0), extra_draws=16)
    result = robust_infer_transit(curve, a, settings, checkpoints=cache)
    assert result.posterior and result.extended and result.mixing and len(cache) == 4
    assert result == robust_infer_transit(curve, a, settings, checkpoints=cache)
    assert len(result.mixing.swap_rates[0]) == 1
    assert not result.quality.exploration and result.mixing.grazing_mass is None
    key = next(iter(cache))
    cache[key] = replace(cache[key], trips=-1)
    assert (
        robust_infer_transit(curve, a, settings, checkpoints=cache).reason
        == "Invalid population checkpoint"
    )
    variant = replace(SMALL.inference, density=(1300.0, 300.0))
    alt = replace(SMALL, alternatives=(variant,))
    assert robust_infer_transit(curve, a, alt).shifts == (None,)
    passed = replace(result, quality=replace(result.quality, exploration=True))
    monkeypatch.setattr(robust, "_stage", lambda *args: passed)
    assert robust_infer_transit(curve, a, alt).quality.prior_stable


def test_failure_record(monkeypatch: pytest.MonkeyPatch) -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)

    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError("failure")

    monkeypatch.setattr(regions, "least_squares", fail)
    result = robust_infer_transit(curve, a, SMALL)
    assert len(result.starts) >= 5 and all(
        s.message == "failure" for s in result.starts
    )


def test_no_adjacent_cadence() -> None:
    from heimdall.engine.inference.predictive import predictive_checks

    curve, box, truth, cfg = inputs(8)
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    target = LocalDensity(p, SMALL)
    target.steps.fill(2.0)
    _, checks = predictive_checks(
        target, np.array([astuple(truth)]), np.random.default_rng(2)
    )
    assert "lag" not in dict(checks)


def test_tempered_cold_marginal(monkeypatch: pytest.MonkeyPatch) -> None:
    """An analytic target checks both swap direction and untempered priors."""
    from numpy.typing import NDArray

    from heimdall.engine.inference.population import run_population

    curve, box, truth, cfg = inputs(8)
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    budget = replace(BUDGET, warmup=500, draws=5000)
    target = LocalDensity(
        p,
        replace(
            SMALL,
            inference=InferenceConfig(budget),
            coordinates=Coordinates.PHYSICAL,
            walkers=5,
            temperatures=(1.0, 3.0),
        ),
    )

    def gaussian(self: LocalDensity, x: NDArray[np.float64]) -> tuple[float, float]:
        # Likelihood N(2,1), prior N(0,1), cold posterior N(1,1/2).
        ll = -0.5 * float((x - 2) @ (x - 2))
        return ll, ll - 0.5 * float(x @ x)

    monkeypatch.setattr(LocalDensity, "__call__", gaussian)
    monkeypatch.setattr(target, "proposal", lambda x: np.eye(5) * 0.7)
    starts = np.random.default_rng(42).normal(size=(8, 5))
    run = run_population(target, starts, 0, np.random.SeedSequence(99))
    assert run.trips > 0 and 0 < run.swaps[0] < 1
    np.testing.assert_allclose(run.chain.draws.mean(axis=0), 1.0, atol=0.13)
    np.testing.assert_allclose(run.chain.draws.var(axis=0), 0.5, atol=0.13)
