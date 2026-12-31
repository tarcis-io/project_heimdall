"""Reusable scientific strategy contracts with small, deterministic inputs."""

from dataclasses import replace
from statistics import mean

import numpy as np
import pytest
from numpy.typing import NDArray

from heimdall.core import (
    AnalysisConfig,
    Cadence,
    DataProvenance,
    FluxColumn,
    InvalidInput,
    LightCurve,
    Mission,
    RawObservation,
    Target,
)
from heimdall.engine import (
    AsymmetricWeighting,
    BiweightEstimator,
    Detrender,
    IterativeBiweight,
    MedianEstimator,
    MedianNormalization,
    NormalizationStrategy,
    NumericalCurve,
    ProvisionalMask,
    TrendEstimator,
    WindowFit,
    normalize,
    preprocess,
)


class MeanScale:
    config = AnalysisConfig("sample-mean", "2", seed=17, parameters=(("mode", "test"),))

    def estimate_scale(self, fluxes: tuple[float, ...]) -> float:
        return mean(fluxes)


@pytest.mark.parametrize("strategy", [MedianNormalization(), MeanScale()])
def test_scale_contract(strategy: NormalizationStrategy) -> None:
    raw = RawObservation(
        Target(Mission.TESS, "42"),
        DataProvenance("test", "1"),
        1,
        42,
        "spoc",
        FluxColumn.SAP,
        120.0,
        95.0,
        tuple(
            Cadence(t, f, 2.0, 0)
            for t, f in [(0.0, 2.0), (0.001, 3.0), (0.002, 7.0), (1.0, 8.0)]
        ),
    )
    report = preprocess(raw)
    result = normalize(report, strategy=strategy)
    assert result == normalize(report, strategy=strategy)
    config = result.metadata.config
    assert config.identity == strategy.config.identity
    assert config.seed == strategy.config.seed
    assert set(strategy.config.parameters) <= set(config.parameters)
    assert result.curve.uncertainties is not None
    first, last = result.segments
    assert first.median_flux == 3.0
    assert replace(first, applied_scale=None).normalization_scale == 3.0
    assert last.normalization_scale == 8.0
    assert first.normalization_scale == strategy.estimate_scale((2.0, 3.0, 7.0))
    for s in result.segments:
        for i, row in enumerate(report.rows(s.source), s.start):
            assert result.curve.fluxes[i] * s.normalization_scale == pytest.approx(
                row.flux
            )
            assert result.curve.uncertainties[
                i
            ] * s.normalization_scale == pytest.approx(row.error)


class LocalMean:
    config = AnalysisConfig("local-mean", "1")

    def fit(self, values: NDArray[np.float64], min_samples: int) -> WindowFit:
        assert not values.flags.writeable
        return WindowFit(float(values.mean()), float(values.size))


@pytest.mark.parametrize(
    "strategy",
    [
        MedianEstimator(),
        BiweightEstimator(),
        IterativeBiweight(),
        IterativeBiweight(protection=ProvisionalMask()),
        IterativeBiweight(protection=AsymmetricWeighting()),
        LocalMean(),
    ],
)
def test_estimator_contract(strategy: TrendEstimator) -> None:
    stage = Detrender(10, estimator=strategy)
    curve = NumericalCurve(
        LightCurve(tuple(range(12)), (1.0,) * 6 + (1.1,) * 6, (0.01,) * 12)
    )
    fit = stage.estimate(curve)
    assert fit == stage.estimate(curve)
    assert fit.config.identity == strategy.config.identity
    assert fit.trend_range == pytest.approx(0.1)
    assert all(fit.converged)
    assert fit.edge_indices == (0, 1, 2, 3, 4, 7, 8, 9, 10, 11)
    assert all(
        0 < eff <= n + 1e-10
        for eff, n in zip(fit.effective_support, fit.support, strict=True)
    )
    assert not fit.skipped_indices
    assert not curve.detrending
    flat = NumericalCurve(LightCurve(tuple(range(12)), (1.0,) * 12))
    np.testing.assert_array_equal(stage(flat).fluxes, flat.fluxes)


def test_bad_strategy_diagnostics() -> None:
    class Broken(LocalMean):
        def fit(self, values: NDArray[np.float64], min_samples: int) -> WindowFit:
            return WindowFit(1.0, 3.0, excluded=(-1,))

    with pytest.raises(InvalidInput, match="diagnostics"):
        Detrender(10, estimator=Broken())(
            NumericalCurve(LightCurve(tuple(range(5)), (1.0,) * 5))
        )
