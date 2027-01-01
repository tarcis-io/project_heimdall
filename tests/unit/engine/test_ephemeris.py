"""Signed O-C, covariance, exclusions and independent interval development."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.physical_injections import inputs
from benchmarks.posterior import FAST
from heimdall.core import (
    CircularTransit,
    EphemerisState,
    EventTiming,
    InvalidInput,
    LightCurve,
    PhysicalFitConfig,
    TimingConfig,
)
from heimdall.engine import (
    NumericalCurve,
    assess_transit,
    characterize_transit,
    fit_ephemeris,
    fit_timing_scale,
    measure_events,
    refine_ephemeris,
    timing_width,
)
from heimdall.engine.ephemeris.timing import _event, block_error


def events(count: int = 7) -> tuple[EventTiming, ...]:
    return tuple(
        EventTiming(
            i,
            2457000.0 + 2 * i,
            10,
            6,
            6,
            None,
            2457000.0 + 2 * i + (12 + 3 * i) / 86400,
            1.0,
        )
        for i in range(count)
    )


def test_regression() -> None:
    series = events()
    fit, d = fit_ephemeris(series)
    assert fit.reference_cycle == 3
    assert fit.period_days == pytest.approx(2 + 3 / 86400, abs=1e-9)
    assert d.drift_seconds_per_cycle == pytest.approx(3, abs=1e-4)
    assert not d.outliers and d.rms_seconds < 0.0001
    assert series[0].oc_seconds == pytest.approx(12, abs=0.0001)
    center, sigma = fit.predict(10)
    assert center == pytest.approx(2457020.0 + 42 / 86400, abs=1e-8)
    assert sigma == pytest.approx((1 / 7 + 49 / 28) ** 0.5)
    assert fit_ephemeris(events(3))[1].residuals[0].holdout_z is None
    missing = replace(series[0], observed=None)
    assert missing.oc_seconds is None
    for invalid in (
        series[:2],
        (missing, *series[1:]),
        series[::-1],
        (replace(series[0], predicted=2456999.99), *series[1:]),
        (replace(series[0], observed=2457001.5), *series[1:]),
    ):
        with pytest.raises(InvalidInput):
            fit_ephemeris(invalid)


def test_robust() -> None:
    series = list(events())
    series[3] = replace(series[3], observed=2457006.0 + 321 / 86400)
    fit, d = fit_ephemeris(tuple(series))
    assert d.outliers == (3,)
    assert d.residuals[3].weight_fraction < 0.01
    assert fit.epoch_bjd_tdb == pytest.approx(2457006.0 + 21 / 86400, abs=1 / 86400)


def test_custom_events() -> None:
    c, b, t, cfg = inputs(8)
    source = characterize_transit(assess_transit(c, b, t.duration_hours, cfg, FAST))
    series = list(events())

    def timing(
        curve: NumericalCurve,
        orbit: CircularTransit,
        config: PhysicalFitConfig,
        settings: TimingConfig,
    ) -> tuple[EventTiming, ...]:
        return tuple(series)

    series[3] = replace(
        series[3], observed=2457006.0 + 321 / 86400, baseline_shift_seconds=10
    )
    r = refine_ephemeris(c, source, timing=timing)
    assert r.state == EphemerisState.UNSTABLE
    assert {"timing_outlier", "possible_variability", "baseline_sensitive"} <= set(
        r.flags
    )
    series[:] = events()
    r = refine_ephemeris(c, source, ambiguous=True, timing=timing)
    assert r.state == EphemerisState.AMBIGUOUS and "period_disagreement" in r.flags
    series.reverse()
    assert refine_ephemeris(c, source, timing=timing).flags == ("cycle_assignment",)
    assert (
        refine_ephemeris(c, replace(source, prediction=None)).state
        == EphemerisState.UNRESOLVED
    )


def test_event_support() -> None:
    with pytest.raises(InvalidInput):
        TimingConfig(block_size=0)
    c, _, t, cfg = inputs(8)
    settings = TimingConfig()
    with pytest.raises(InvalidInput):
        measure_events(c, t, replace(cfg, exposure_seconds=None), settings)
    sparse = NumericalCurve(LightCurve((1.0, 50001.0), (1.0, 1.0), (0.01, 0.01)))
    with pytest.raises(InvalidInput):
        measure_events(sparse, t, cfg, settings)
    a = measure_events(c, t, cfg, settings)
    assert a == measure_events(c, t, cfg, settings)
    assert a[0].bootstrap_seconds and a[0].snr and a[0].snr > 4
    weak = measure_events(c, t, cfg, replace(settings, min_snr=10000))
    assert weak[0].reason == "weak_or_unbounded"
    flat = c.with_fluxes((1.0,) * len(c.times))
    assert all(e.reason for e in measure_events(flat, t, cfg, settings))


def test_profile_limits() -> None:
    # A symmetric unresolved line on a single pixel has zero local derivative.
    grid = np.linspace(-1, 1, 801)
    x = np.linspace(-1, 1, 7)
    e = EventTiming(0, 0, 3, 2, 2, None)
    for k, reason in ((0, "flat_profile"), (0.25, "shift_limit")):
        y = np.zeros(7)
        y[3] = -1
        flux = np.where(abs(grid - k) < 0.001, -1.0, 0.0)
        result = _event(
            e, x, y, np.ones(7), grid, flux, 0.1, TimingConfig(), block_error
        )
        assert result.reason == reason


def test_scale() -> None:
    with pytest.raises(InvalidInput):
        fit_timing_scale("c1", {})
    p = fit_timing_scale("c1", {str(i): 1.35 for i in range(50)})
    assert p.scale == pytest.approx(2, rel=0.002)
    assert timing_width(p, "fresh", "c1", 10, 0.95) == pytest.approx(39.2, rel=0.002)
    for name, horizon in (("0", "c1"), ("fresh", "c5")):
        with pytest.raises(InvalidInput):
            timing_width(p, name, horizon, 1, 0.95)


def test_ephemeris_preserves_bayesian_evidence() -> None:
    from heimdall.core import (
        InferenceStrategy,
        StrategyAttempt,
        StrategyConfig,
        StrategyResult,
    )

    c, box, truth, cfg = inputs(9)
    source = assess_transit(c, box, truth.duration_hours, cfg, FAST)
    failed = StrategyResult(
        source,
        StrategyConfig(),
        (
            StrategyAttempt(
                InferenceStrategy.METROPOLIS, "primary", ("budget_exhausted",)
            ),
        ),
        (),
        (),
    )
    plain = refine_ephemeris(c, characterize_transit(source))
    linked = refine_ephemeris(c, characterize_transit(source, inference=failed))
    assert linked.source.inference is failed
    assert linked.ephemeris and linked.ephemeris == plain.ephemeris
    assert linked.events == plain.events and linked.diagnostics == plain.diagnostics
    assert linked.state == plain.state == EphemerisState.UNCALIBRATED


def test_iteration_budget() -> None:
    from heimdall.engine.ephemeris.regression import _fit

    # A large endpoint contamination can still be reweighting at the budget limit.
    x = np.arange(5, dtype=float)
    y = np.array([0.0, 0.0, 0.0, 0.0, 100.0])
    beta, cov, weights = _fit(x, y, np.ones_like(x))
    design = np.column_stack((np.ones_like(x), x))
    np.testing.assert_allclose(beta, cov @ (design.T * weights) @ y)
    assert weights[-1] < 1
