"""Analytic shapes, event support and calibration are independent of injections."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.discovery_data import prepare
from heimdall.core import (
    CombinedCalibration,
    InvalidInput,
    LightCurve,
    MorphologySearchConfig,
    TransitCandidate,
    TransitShape,
)
from heimdall.engine import (
    IntegratedTemplates,
    JointDepthCorrection,
    MaximumFusion,
    MorphologyDetector,
    discover_transits,
    measure_transfer,
)


@pytest.mark.parametrize("shape", tuple(TransitShape))
def test_integrated_shape(shape: TransitShape) -> None:
    x = np.linspace(-2, 2, 401)
    h = IntegratedTemplates().evaluate(shape, x, 2.0, np.full(len(x), 0.4))
    np.testing.assert_allclose(h, h[::-1], atol=1e-10)
    assert h[0] == h[-1] == 0 and 0.85 <= h[200] <= 1.00001
    assert np.all(h >= -1e-10)
    if shape == TransitShape.TRIANGLE:
        assert h[200] == pytest.approx(0.9)
    if shape == TransitShape.BOX:
        assert h[100] == pytest.approx(0.5)


def test_templates_search() -> None:
    t = np.arange(0, 15, 1 / 72)
    offset = ((t - 0.37 + 1.25) % 2.5 - 1.25) * 24
    y = (
        1
        - 0.004 * np.maximum(1 - abs(offset), 0)
        + np.random.default_rng(10).normal(0, 0.0001, len(t))
    )
    curve = LightCurve(tuple(t + 2457000), tuple(y))
    settings = MorphologySearchConfig(
        period_min=2.0, period_max=3.0, grid_size=300, peaks=4
    )
    detector = MorphologyDetector(settings)
    result = detector.search(curve, 600)
    peak = result.peaks[0]
    assert peak.candidate.period_days == pytest.approx(2.5, rel=0.002)
    assert peak.events == 6 and peak.positive == 6
    assert peak.score > 10 and peak.beta >= 1
    assert len(result.periodogram.power) == 300
    with pytest.raises(InvalidInput):
        detector.search(curve)
    with pytest.raises(InvalidInput):
        replace(settings, peaks=0)
    with pytest.raises(InvalidInput):
        CombinedCalibration(settings, ())
    assert CombinedCalibration(settings, (2.0, 3.0, 4.0)).tail(3.0) == 0.75
    flat = replace(curve, fluxes=(1.0,) * len(t))
    assert not detector.search(flat, 600).peaks
    dense = MorphologyDetector(
        replace(settings, period_max=2.01, minimum_events=100, peaks=50)
    )
    assert not dense.search(curve, 600).peaks


def test_joint_and_fusion() -> None:
    _, source, _, _ = prepare(("pair", 4))
    base = source.baseline
    primary = base.signals[0]
    other = base.signals[1]
    fit = JointDepthCorrection()
    factors = fit.factors(
        base.original, primary, ((other.candidate, other.duration_hours),)
    )
    assert factors and 0.8 <= min(factors) < 1
    assert (
        fit.factors(
            base.original, primary, ((primary.candidate, primary.duration_hours),)
        )
        is None
    )
    assert fit.factors(base.original, replace(primary, supported_cycles=1)) is None
    residual = fit.correct(base.original, primary, (), base.settings)
    assert residual and residual.uncertainties and base.original.uncertainties
    assert residual.times == base.original.times
    np.testing.assert_allclose(
        np.asarray(residual.fluxes) / residual.uncertainties,
        np.asarray(base.original.fluxes) / base.original.uncertainties,
    )
    for config in (
        replace(base.settings, minimum_improvement=1.0),
        replace(base.settings, minimum_samples=100000),
    ):
        assert fit.correct(base.original, primary, (), config) is None
    t = np.arange(12) * primary.candidate.period_days + primary.candidate.epoch_bjd_tdb
    empty = LightCurve(
        tuple(np.r_[t, t[-1] + 1.8 * primary.duration_hours / 24]),
        (0.991,) * 12 + (1.0,),
    )
    assert (
        fit.correct(empty, primary, (), replace(base.settings, minimum_samples=10))
        is None
    )
    result = discover_transits(source)
    assert result.candidates == tuple(a.candidate for a in source.signals)
    assert len(result.searches) == 2 and result.searches[1].residual
    assert any("bls" in g.sources for g in result.groups)
    with pytest.raises(InvalidInput):
        MaximumFusion().fuse(
            source,
            result.searches,
            CombinedCalibration(MorphologySearchConfig(grid_size=80), (1.0,)),
        )


def test_paired_transfer() -> None:
    box = TransitCandidate(2, 2457000, 0.01)
    t = 2457000 + np.arange(-0.5, 6.5, 1 / 96)
    inside = abs((t - 2457000 + 1) % 2 - 1) < 0.025
    control = np.ones(len(t))
    before = (control - 0.01 * inside, control)
    after = (control - 0.008 * inside, control)
    grid = tuple(range(len(t)))
    out = measure_transfer(t, before, after, grid, box, 3.0)
    assert out.events == 4 and out.coefficient == pytest.approx(0.8)
    assert out.jackknife_error == pytest.approx(0.0)
    assert (
        measure_transfer(t, before, after, (), box, 3.0).reason
        == "insufficient_support"
    )
    assert (
        measure_transfer(t, (control, control), after, grid, box, 3.0).coefficient
        is None
    )
    with pytest.raises(InvalidInput):
        measure_transfer(t, before, after, (-1,), box, 3.0)
