"""Time-aware estimators, numerical fallbacks and duration families."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from heimdall.core import AnalysisConfig, InvalidInput, LightCurve
from heimdall.engine import (
    DEFAULT_FAMILIES,
    Detrender,
    DurationFamily,
    FitWindow,
    IterativeBiweight,
    NumericalCurve,
    ProvisionalMask,
    RobustLocalRegression,
    WindowFit,
    detrend_scales,
)


def test_fit_context() -> None:
    times = np.arange(10, dtype=float)
    window = FitWindow(times, times + 1, None, 2.0, 5)
    times[0] = 10
    assert window.times[0] == 0
    with pytest.raises(ValueError):
        window.fluxes.setflags(write=True)
    with pytest.raises(InvalidInput):
        replace(window, min_samples=11)
    with pytest.raises(InvalidInput):
        replace(window, uncertainties=np.ones(5))
    with pytest.raises(InvalidInput):
        replace(window, times=times)
    with pytest.raises(InvalidInput):
        replace(window, uncertainties=np.zeros(10))
    with pytest.raises(InvalidInput):
        RobustLocalRegression(3)
    with pytest.raises(InvalidInput):
        RobustLocalRegression(max_condition=1)


def test_custom_time_estimator_sees_aligned_masks() -> None:
    seen = []

    class Probe:
        config = AnalysisConfig("probe", "1")

        def fit_window(self, window: FitWindow) -> WindowFit:
            assert window.uncertainties is not None
            assert window.min_samples == 5
            assert np.all(window.times != 3)
            assert np.all(window.times != window.center_time)
            np.testing.assert_array_equal(window.fluxes, window.times + 1)
            np.testing.assert_array_equal(window.uncertainties, window.times + 2)
            seen.append(window.center_time)
            return WindowFit(1.0, float(len(window.times)))

    curve = NumericalCurve(
        LightCurve(tuple(range(10)), tuple(range(1, 11)), tuple(range(2, 12)))
    )
    Detrender(30, estimator=Probe(), transit_windows=((3.0, 3.0),), protected_days=1)(
        curve
    )
    assert 3.0 in seen


@pytest.mark.parametrize("degree", [1, 2])
def test_exact_polynomial_and_masked_transit(degree: int) -> None:
    t = 2457000.0 + np.linspace(0.0, 2.0, 101) ** 1.3
    x = t - t[50]
    baseline = 1 + 0.04 * x + (0.01 * x * x if degree == 2 else 0.0)
    inside = abs(x) < 0.04
    flux = baseline * np.where(inside, 0.997, 1.0)
    curve = NumericalCurve(
        LightCurve(tuple(t.tolist()), tuple(flux.tolist()), (0.002,) * len(t))
    )
    stage = Detrender(
        1.0,
        estimator=RobustLocalRegression(degree),
        transit_windows=((t[50] - 0.04, t[50] + 0.04),),
    )
    result = stage(curve)
    fit = result.detrending[0]
    assert not fit.fallbacks and all(fit.converged)
    assert set(fit.degrees) == {degree}
    assert all(c is not None and 1 <= c < 100 for c in fit.conditions)
    np.testing.assert_allclose(result.fluxes, np.where(inside, 0.997, 1.0), rtol=1e-12)
    assert result.uncertainties is not None
    np.testing.assert_allclose(result.uncertainties, 0.002 / baseline, rtol=1e-12)
    assert dict(fit.config.parameters)["degree"] == str(degree)


def test_fallback_chain() -> None:
    estimator = RobustLocalRegression(2)
    t = np.arange(11.0)

    def fit(n: int) -> WindowFit:
        return estimator.fit_window(FitWindow(t[:n], 1 + t[:n] / 100, None, 3, 5))

    assert fit(8).degree == 1 and len(fit(8).fallbacks) == 1
    assert fit(6).degree == 0 and len(fit(6).fallbacks) == 2
    with patch("numpy.linalg.lstsq", side_effect=np.linalg.LinAlgError):
        assert "solver failure" in fit(11).fallbacks[0]
    window = FitWindow(t, np.ones_like(t), None, 5.0, 5)
    poor = replace(estimator, max_condition=1.01).fit_window(window)
    assert poor.degree == 0 and "ill-conditioned" in poor.fallbacks[0]
    negative = estimator.fit_window(replace(window, fluxes=-window.fluxes))
    assert "invalid baseline" in negative.fallbacks[0]
    sparse = RobustLocalRegression().fit_window(
        FitWindow(t[:7], np.array([1.0, 1, 1, 2, 1, 1, 1]), None, 3.0, 5)
    )
    assert "weighted support" in sparse.fallbacks[0]


@pytest.mark.parametrize("outlier", [0.9, 1.1])
def test_isolated_excursions_and_segments(outlier: float) -> None:
    t = np.r_[np.arange(31), 100 + np.arange(31)]
    y = np.repeat([1.0, 2.0], 31)
    y[15] = outlier
    curve = NumericalCurve(LightCurve(tuple(t.tolist()), tuple(y.tolist())))
    for degree in (1, 2):
        stage = Detrender(300, estimator=RobustLocalRegression(degree))
        result = stage(curve)
        expected = np.ones_like(y)
        expected[15] = outlier
        np.testing.assert_allclose(result.fluxes, expected, atol=1e-10, rtol=0)
        assert not result.detrending[0].fallbacks


def test_multiscale_and_nonconvergence() -> None:
    times = np.linspace(0, 5, 101)
    flux = 1 + 0.03 * np.sin(times * 10)
    curve = NumericalCurve(LightCurve(tuple(times.tolist()), tuple(flux.tolist())))
    robust = IterativeBiweight(max_iterations=1, protection=ProvisionalMask(0.7))
    stage = Detrender(1.0, estimator=RobustLocalRegression(robust=robust))
    runs = detrend_scales(curve, stage)
    assert runs.original is curve and not curve.detrending
    assert tuple(s.window_days for s in runs.scales) == (0.3, 0.5, 1, 1.5, 2, 3, 4)
    assert runs.scales[4].families == DEFAULT_FAMILIES[2:]
    for scale in runs.scales:
        assert scale.curve.detrending == (
            replace(stage, window_days=scale.window_days).estimate(curve),
        )
    assert not all(runs.scales[4].curve.detrending[0].converged)
    assert runs.scales[4].curve.detrending[0].excluded_by_fit
    with pytest.raises(InvalidInput):
        detrend_scales(curve, stage, ())
    with pytest.raises(InvalidInput):
        DurationFamily(1, 2, (0.5, 0.5))


@pytest.mark.parametrize("degree", [1, 2])
def test_transit_free_control(degree: int) -> None:
    # Smooth variability plus reproducible measurement scatter. No injected dips.
    t = np.arange(501) / 100
    y = 1 + 0.015 * np.sin(t) + np.random.default_rng(52).normal(0, 1e-4, len(t))
    curve = NumericalCurve(LightCurve(tuple(t.tolist()), tuple(y.tolist())))
    stage = Detrender(0.4, estimator=RobustLocalRegression(degree))
    output = stage(curve)
    assert np.max(abs(output.fluxes - 1)) < 0.001
    assert abs(np.median(output.fluxes) - 1) < 0.0001
    assert not output.detrending[0].fallbacks
