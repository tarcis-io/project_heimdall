"""Blind fit safeguards, configuration provenance and independent window sweeps."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from heimdall.core import InvalidInput, LightCurve
from heimdall.engine import (
    AsymmetricWeighting,
    Detrender,
    DetrendMethod,
    IterativeBiweight,
    NumericalCurve,
    ProvisionalMask,
)


def sample() -> NumericalCurve:
    return NumericalCurve(
        LightCurve(
            tuple(range(11)),
            (1, 1.01, 1.02, 1.03, 0.96, 0.97, 0.98, 1.005, 1.015, 1.025, 1.035),
        )
    )


def test_blind_protection_and_limits() -> None:
    curve = sample()
    mask = IterativeBiweight(protection=ProvisionalMask(0.8))
    stage = Detrender(30, estimator=mask, transit_windows=((0, 0),))
    masked = stage.estimate(curve)
    soft = replace(
        stage, estimator=replace(mask, protection=AsymmetricWeighting(0.8))
    ).estimate(curve)
    plain = replace(stage, estimator=IterativeBiweight()).estimate(curve)
    assert masked.masked_indices == soft.masked_indices == (0,)
    assert (
        masked.excluded_by_fit
        == soft.downweighted_by_fit
        == tuple((i, (4, 5)) for i in range(11))
    )
    assert not soft.excluded_by_fit and not masked.downweighted_by_fit
    assert plain.trend[0] < soft.trend[0] < masked.trend[0]
    assert masked.config != soft.config != plain.config
    assert masked.converged[0] and masked.iterations[0] == 5
    assert masked.effective_support[0] <= 8
    assert not replace(stage, min_samples=10).estimate(curve).excluded_by_fit
    assert (
        not replace(stage, estimator=replace(mask, max_fraction=0))
        .estimate(curve)
        .excluded_by_fit
    )


def test_single_iteration_matches_reference() -> None:
    curve = sample()
    stage = Detrender(30)
    fit = replace(stage, estimator=IterativeBiweight(max_iterations=1)).estimate(curve)
    np.testing.assert_allclose(fit.trend, stage.estimate(curve).trend, rtol=1e-14)
    assert not any(fit.converged)
    assert fit.iterations == (1,) * 11


def test_guard_and_independent_widths() -> None:
    curve = sample()
    stage = Detrender(10, protected_days=2, min_per_side=2)
    first, second = stage.evaluate_windows(curve, (10, 20))
    assert first.detrending == (stage.estimate(curve),)
    assert second.detrending == (replace(stage, window_days=20).estimate(curve),)
    fit = first.detrending[0]
    assert fit.support[5] == 8
    assert fit.skipped_indices == (0, 1, 2, 8, 9, 10)
    np.testing.assert_array_equal(
        first.fluxes[list(fit.skipped_indices)], curve.fluxes[list(fit.skipped_indices)]
    )
    changed = curve.with_fluxes(
        tuple(0.5 if 4 <= i <= 6 else v for i, v in enumerate(curve.fluxes))
    )
    assert stage.estimate(changed).trend[5] == fit.trend[5]
    assert replace(stage, window_days=3).estimate(curve).support == (0,) * 11


def test_invalid_settings() -> None:
    with pytest.raises(InvalidInput):
        Detrender(1, protected_days=1)
    with pytest.raises(InvalidInput):
        Detrender(1, min_per_side=0)
    with pytest.raises(InvalidInput):
        Detrender(1, DetrendMethod.MEDIAN, estimator=IterativeBiweight())
    with pytest.raises(InvalidInput):
        IterativeBiweight(max_iterations=0)
    with pytest.raises(InvalidInput):
        IterativeBiweight(tolerance=0)
    with pytest.raises(InvalidInput):
        IterativeBiweight(tuning=1)
    with pytest.raises(InvalidInput):
        IterativeBiweight(max_fraction=1)
    with pytest.raises(InvalidInput):
        AsymmetricWeighting(float("nan"))
    protection = Mock()
    protection.weights.return_value = np.full(11, -1.0)
    with pytest.raises(InvalidInput, match="weights"):
        IterativeBiweight(protection=protection).fit(sample().fluxes, 5)


@pytest.mark.parametrize("protection", [ProvisionalMask(), AsymmetricWeighting(), None])
def test_blind_gap_independence(
    protection: ProvisionalMask | AsymmetricWeighting | None,
) -> None:
    stage = Detrender(80, estimator=IterativeBiweight(protection=protection))
    original = sample()
    pair = NumericalCurve(
        LightCurve(
            tuple(original.times) + tuple(original.times + 20),
            tuple(original.fluxes) + tuple(3 * original.fluxes),
        )
    )
    reference = stage(original)
    fitted = stage(pair)
    np.testing.assert_allclose(fitted.fluxes[:11], reference.fluxes)
    assert fitted.detrending[0].support == (11,) * 22
