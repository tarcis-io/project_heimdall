"""Invariant checks for biased chains, reconstruction and stage continuation."""

from dataclasses import astuple, replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks.physical_injections import inputs
from benchmarks.posterior import FAST
from heimdall.core import (
    ChainDiagnostics,
    GeometryChart,
    GeometryOutcome,
    InferenceConfig,
    InvalidInput,
    PopulationConfig,
    SamplerConfig,
    UmbrellaConfig,
    WeightedEstimate,
)
from heimdall.engine import assess_transit, infer_umbrella
from heimdall.engine.inference import umbrella
from heimdall.engine.inference.adaptation import advance, initialize, restore, save
from heimdall.engine.inference.continuum import LocalDensity
from heimdall.engine.inference.geometry import forward, inverse
from heimdall.engine.inference.reconstruction import membership, reconstruct, stationary
from heimdall.engine.modeling.fitting import _Problem, prepare

BUDGET = SamplerConfig(chains=2, warmup=64, draws=16, predictive_draws=4)
SMALL = UmbrellaConfig(
    PopulationConfig(InferenceConfig(BUDGET), evaluations=4),
    centers=(0.3, 1.5),
    bandwidth=1.5,
    stages=(32,),
    min_growth=10.0,
)


@pytest.mark.parametrize("chart", list(GeometryChart))
def test_contact_jacobian(chart: GeometryChart) -> None:
    for b in (0.3, 0.9, 1.05):
        x = np.array([2.0, 0.0, 0.1, b, 7.0, 0.3])
        y = forward(x, chart)
        value, jac = inverse(y, chart)
        np.testing.assert_allclose(value, x)
        diff = np.array(
            [
                (inverse(y + h, chart)[0] - inverse(y - h, chart)[0]) / 2e-6
                for h in np.eye(len(x)) * 1e-6
            ]
        )
        assert np.linalg.slogdet(diff)[1] == pytest.approx(jac, abs=1e-6)


def test_chart_domain() -> None:
    with pytest.raises(InvalidInput):
        replace(SMALL, centers=(1.0, 1.0))
    with pytest.raises(ValueError):
        inverse(np.ones(5), GeometryChart.GAMMA)
    with pytest.raises(ValueError):
        inverse(np.array([2.0, 0.0, -2.0, 2.0, 1.0]), GeometryChart.CHORD)


def test_partition_identity() -> None:
    x = np.array([[2.0, 0.0, 0.1, b, 7.0] for b in (0.2, 0.6, 0.8, 0.9, 1.0, 1.07)])
    pi = np.array([0.1, 0.3, 0.1, 0.2, 0.25, 0.05])
    psi = membership(x, SMALL)
    np.testing.assert_allclose(psi.sum(axis=1), 1)
    z = pi @ psi
    biased = (pi[:, None] * psi / z).T
    mass = stationary(biased @ psi, 0.001)
    assert mass is not None
    np.testing.assert_allclose(mass, z)
    np.testing.assert_allclose(mass @ biased, pi)
    assert stationary(np.eye(2), 0.001) is None
    samples = np.broadcast_to(x, (2, 2, *x.shape))
    audit, w = reconstruct(samples, SMALL)
    assert (
        audit.connected
        and not audit.stable
        and w is not None
        and w.sum() == pytest.approx(1)
    )
    audit, w = reconstruct(samples, replace(SMALL, min_overlap=0.99))
    assert not audit.connected and w is None


def test_resume(tmp_path: Path) -> None:
    curve, box, truth, cfg = inputs(8)
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    target = LocalDensity(p, SMALL.model)
    state = initialize(target, SMALL, np.array([astuple(truth)]), 0, 0)
    advance(state, target, SMALL, 0, 16, True)
    path = tmp_path / "seed.npz"
    save(path, state)
    recovered = restore(path, target, 16)
    advance(state, target, SMALL, 0, 32, False)
    advance(recovered, target, SMALL, 0, 32, False)
    np.testing.assert_array_equal(state.draws, recovered.draws)
    assert state.accepted == recovered.accepted
    with pytest.raises(InvalidInput):
        restore(path, target, 17)


def test_budget_and_failure(tmp_path: Path) -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    with pytest.raises(InvalidInput):
        infer_umbrella(curve, replace(a, fit=replace(a.fit, backend="other")), SMALL)
    r = infer_umbrella(curve, a, SMALL, checkpoint_dir=tmp_path)
    assert r.budgets == (16, 32) and r.reason == "Effective sample size stalled"
    assert r == infer_umbrella(curve, a, SMALL, checkpoint_dir=tmp_path)
    assert (
        r.outcome == GeometryOutcome.EXPLORATION
        and r.grazing_mass is None
        and not r.estimates
    )
    assert umbrella.compare(r, r).shift is None
    for path in tmp_path.glob("*.npz"):
        path.write_bytes(b"broken")
    assert (
        infer_umbrella(curve, a, SMALL, checkpoint_dir=tmp_path).outcome
        == GeometryOutcome.FAILURE
    )
    assert infer_umbrella(curve, a, replace(SMALL, stages=())).reason is None


def test_classification() -> None:
    v = WeightedEstimate("radius", 0.1, (), 0.01)
    assert umbrella.classify((v,) * 5, True) == GeometryOutcome.MULTIMODAL
    assert umbrella.classify((v,) * 5, False) == GeometryOutcome.PRIOR
    assert (
        umbrella.classify((replace(v, contraction=0.3),) * 5, False)
        == GeometryOutcome.DEGENERATE
    )
    assert (
        umbrella.classify((replace(v, contraction=0.7),) * 5, False)
        == GeometryOutcome.IDENTIFIED
    )


def test_reconstruction_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    curve, box, truth, cfg = inputs(8)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    # Isolate downstream reporting from the deliberately short chain budget.
    passed = ChainDiagnostics(1.0, 500.0, 500.0, 1.0, 0.0, 0.01, 0.0, True)
    monkeypatch.setattr(umbrella, "diagnose", lambda *args: passed)
    reject = infer_umbrella(curve, a, replace(SMALL, stages=()))
    assert reject.outcome == GeometryOutcome.NORMALIZATION and not reject.estimates
    inf = InferenceConfig(replace(BUDGET, min_bulk=1))
    c = replace(
        SMALL,
        model=replace(SMALL.model, inference=inf),
        max_mass_error=0.5,
        refits=(replace(inf, density=(1050.0, 200.0)),),
    )
    result = infer_umbrella(curve, a, c)
    assert result.estimates and result.grazing_mass is not None
    assert result.predictive and result.correlations and len(result.rank_draws) == 2
    assert (
        result.prior_stable is not None and result.comparisons[0].distance is not None
    )
    assert not any(v.eligible for v in result.estimates)


def test_invalid_proposals_are_rejections() -> None:
    curve, box, truth, cfg = inputs(8)
    p = prepare(curve, box, truth.duration_hours, cfg)
    assert isinstance(p, _Problem)
    target = LocalDensity(p, SMALL.model)
    x = np.array(astuple(truth))
    for column in (1, 2):
        state = initialize(target, SMALL, x[None, :], 0, 0)
        state.proposal.fill(0.0)
        state.proposal[0, column] = 1e6
        advance(state, target, SMALL, 0, 16, True)
        assert state.accepted == 0
