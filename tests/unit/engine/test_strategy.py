"""Traceability, conservative fallback, recovery of known posterior moments."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks.physical_injections import inputs
from benchmarks.posterior import FAST
from benchmarks.strategy_analytical import analytic
from heimdall.core import (
    ChainProfile,
    GeometryState,
    InferenceConfig,
    InvalidInput,
    NestedRun,
    OrbitMode,
    PhysicalPrior,
    PopulationConfig,
    SamplerConfig,
    StrategyConfig,
    StrategyWindow,
    UmbrellaConfig,
    WeightedEstimate,
)
from heimdall.core import InferenceStrategy as Method
from heimdall.engine import assess_transit, infer_strategy
from heimdall.engine.inference.continuum import LocalDensity
from heimdall.engine.inference.strategies import route
from heimdall.engine.inference.strategy_diagnostics import (
    diagnostic,
    failures,
    label,
    sensitivity,
)
from heimdall.engine.inference.strategy_kernel import run_chain
from heimdall.engine.modeling.fitting import _Problem, prepare
from heimdall.engine.modeling.transit import Vector

SMALL = SamplerConfig(chains=2, draws=24, warmup=64, predictive_draws=4)
SETTINGS = StrategyConfig(
    windows=UmbrellaConfig(
        PopulationConfig(InferenceConfig(SMALL), evaluations=4),
        centers=(0.25, 1.25),
        bandwidth=1.5,
    )
)


def test_routes() -> None:
    with pytest.raises(InvalidInput):
        replace(SETTINGS, temperature=1.0)
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    assert a.geometry
    assert (
        route(
            replace(
                a, modes=(), geometry=replace(a.geometry, state=GeometryState.RESOLVED)
            )
        )[0]
        == Method.METROPOLIS
    )
    assert (
        route(replace(a, geometry=replace(a.geometry, state=GeometryState.GRAZING)))[0]
        == Method.UMBRELLA
    )
    assert route(replace(a, geometry=None, modes=()))[0] == Method.DIFFERENTIAL
    modes = (
        OrbitMode(truth, 0.0, "full"),
        OrbitMode(replace(truth, impact=1.01), 1.0, "grazing"),
    )
    assert route(replace(a, geometry=None, modes=modes))[0] == Method.TEMPERED
    with pytest.raises(InvalidInput):
        infer_strategy(
            curve, replace(a, fit=replace(a.fit, backend="unknown")), SETTINGS
        )


def test_sticking() -> None:
    d = diagnostic("impact", np.ones((2, 24)), SMALL, 0.3)
    p = ChainProfile(0.0, 1, (), 1.0, (), 0, 0.0)
    w = StrategyWindow(None, (p,), (d,), None)
    assert set(failures((w,), Method.TEMPERED)) >= {
        "stuck_chain",
        "poor_proposal_scaling",
        "no_temperature_exchange",
        "boundary_sticking",
        "excessive_rhat",
        "budget_exhausted",
    }
    assert "window_exploration_failure" in failures((w,), Method.UMBRELLA)


def test_checkpoints(tmp_path: Path) -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    c = replace(SETTINGS, strategy=Method.METROPOLIS)
    r = infer_strategy(curve, a, c, checkpoint_dir=tmp_path)
    assert r == infer_strategy(curve, a, c, checkpoint_dir=tmp_path)
    assert r.source is a and r.attempts[0].setup_calls > 0
    assert all(p.estimate is None for p in r.parameters)
    for path in tmp_path.glob("*.npz"):
        with np.load(path) as z:
            profile = z["profile"]
            draws = z["samples"]
        np.savez(path, key="bad", samples=draws, profile=profile)
    assert (
        "numerical_failure"
        in infer_strategy(curve, a, c, checkpoint_dir=tmp_path).attempts[0].failures
    )


def test_nuisance_and_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    curve, box, truth, cfg = inputs(8)
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    inf = InferenceConfig(SMALL, priors=(PhysicalPrior("dilution", 0.0, 0.3),))
    c = replace(
        SETTINGS,
        windows=replace(SETTINGS.windows, model=PopulationConfig(inf)),
        block_probability=0.95,
    )
    target = LocalDensity(p, c.windows.model)
    starts = target.prior_sample(np.random.default_rng(42))[:6]
    run = run_chain(target, starts, 0, 0, Method.DIFFERENTIAL, c)
    assert run.samples.shape == (24, 6) and run.profile.warmup
    monkeypatch.setattr(
        target, "proposal", lambda x: np.diag([200.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    run = run_chain(target, starts, 0, 0, Method.METROPOLIS, c)
    assert dict(run.profile.rejected)["bounds"] > 0


def backend(target: LocalDensity, seed: int) -> tuple[Vector, Vector, NestedRun]:
    x = target.prior_sample(np.random.default_rng(14))
    w = np.full(len(x), 1 / len(x))
    return x, w, NestedRun(800, 2000, float(len(x)), 2.0, 0.1)


def test_nested_and_sensitivity() -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    alt = InferenceConfig(SMALL, density=(1300.0, 200.0))
    c = replace(
        SETTINGS,
        strategy=Method.METROPOLIS,
        fallback=Method.NESTED,
        windows=replace(SETTINGS.windows, refits=(alt,)),
    )
    result = infer_strategy(curve, a, c, nested=backend)
    first, second = result.attempts
    assert first.failures and second.grazing_mass is not None
    assert (
        len(result.alternatives) == 1 and result.parameters[0].prior_shift is not None
    )
    assert len(second.eigenvalues) == 3 and len(second.nested) == 2
    assert all(v.estimate and not v.estimate.eligible for v in result.parameters)
    assert sensitivity(second, (first,))[0].state == "sensitivity_unknown"
    assert sensitivity(second, (second,))[0].prior_shift == 0.0
    direct = replace(SETTINGS, strategy=Method.NESTED)
    assert infer_strategy(curve, a, direct).attempts[0].failures == (
        "backend_unavailable",
    )

    def bad(target: LocalDensity, seed: int) -> tuple[Vector, Vector, NestedRun]:
        x, w, r = backend(target, seed)
        return x, w * 2, r

    assert (
        "numerical_failure"
        in infer_strategy(curve, a, direct, nested=bad).attempts[0].failures
    )

    def unstable(target: LocalDensity, seed: int) -> tuple[Vector, Vector, NestedRun]:
        x, w, r = backend(target, seed)
        return x, w, replace(r, limit=10, log_evidence=seed * 10.0, evidence_error=0.8)

    assert set(
        infer_strategy(curve, a, direct, nested=unstable).attempts[0].failures
    ) == {"nested_disagreement", "nested_budget", "nested_precision"}


def test_labels() -> None:
    x = WeightedEstimate("impact", 0.3, (), 0.8)
    assert label(x, 0.5, False) == "constrained"
    assert label(x, 0.5, True) == "multimodal"
    assert label(x, 0.999, False) == "degenerate"
    assert label(replace(x, contraction=0.05), 0.1, False) == "prior_dominated"


@pytest.mark.parametrize(
    "method", [Method.METROPOLIS, Method.DIFFERENTIAL, Method.TEMPERED]
)
def test_known_moments(method: Method) -> None:
    row = analytic(0, method)
    assert row["mean_error"] < 0.25 and row["variance_error"] < 0.35


def test_mixing_guards() -> None:
    assert failures((), Method.METROPOLIS) == ()
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    model = PopulationConfig(InferenceConfig(replace(SMALL, min_bulk=1)), evaluations=4)
    c = replace(
        SETTINGS,
        strategy=Method.UMBRELLA,
        windows=replace(SETTINGS.windows, model=model, max_mass_error=0.5),
    )
    result = infer_strategy(curve, a, c)
    primary = result.attempts[0]
    assert primary.reconstruction and primary.reconstruction.stable
    assert all(w.mass is not None for w in primary.windows)
    assert primary.grazing_mass is None and primary.failures
    modes = (
        OrbitMode(truth, 0.0, "full"),
        OrbitMode(replace(truth, impact=1.01), 1.0, "grazing"),
    )
    competing = replace(a, geometry=None, modes=modes)
    attempt = infer_strategy(curve, competing, SETTINGS).attempts[0]
    assert "mode_disagreement" in attempt.failures
