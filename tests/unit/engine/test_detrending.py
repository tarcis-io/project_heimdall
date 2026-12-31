"""Physical time windows, transit preservation and numerical safeguards."""

from dataclasses import replace
from math import inf, nan
from unittest.mock import Mock

import numpy as np
import pytest
from astropy.stats import biweight_location  # type: ignore[import-untyped]

from heimdall.core import (
    AnalysisConfig,
    AnalysisRequest,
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
    Detrender,
    DetrendMethod,
    NumericalCurve,
    Pipeline,
    normalize,
    preprocess,
)


def series(*flux: float) -> NumericalCurve:
    return NumericalCurve(LightCurve(tuple(range(len(flux))), flux))


@pytest.mark.parametrize("method", list(DetrendMethod))
def test_irregular_sampling_edges_and_errors(method: DetrendMethod) -> None:
    curve = NumericalCurve(
        LightCurve(
            (0.0, 0.125, 0.25, 0.375, 0.75, 1.5),
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
            (0.1,) * 6,
            (0,) * 6,
        )
    )
    stage = Detrender(1.0, method, min_samples=3)
    result = stage(curve)
    (estimate,) = result.detrending
    assert estimate.support == (4, 4, 5, 5, 3, 1)
    assert estimate.skipped_indices == (5,)
    assert estimate.trend == pytest.approx((2.5, 2.5, 3.0, 3.0, 4.0, 1.0))
    assert curve.uncertainties is not None and result.uncertainties is not None
    np.testing.assert_allclose(
        result.uncertainties, curve.uncertainties / estimate.trend
    )
    np.testing.assert_allclose(result.fluxes * estimate.trend, curve.fluxes)
    assert np.shares_memory(curve.times, result.times)
    assert result.quality is not None and not result.quality.flags.writeable
    assert not curve.detrending


def test_robust_location() -> None:
    original = series(1.0, 1.01, 1.01, 1.005, 1.02, 1.04, 1000.0)
    result = Detrender(20)(original)
    assert result.detrending[0].trend == pytest.approx(
        [biweight_location(original.fluxes)] * 7
    )
    assert result.uncertainties is None
    assert (
        Detrender(20)(series(2.0, 2.0, 2.0, 2.0, 9.0)).detrending[0].trend == (2.0,) * 5
    )


@pytest.mark.parametrize("method", list(DetrendMethod))
def test_gaps_and_product_boundaries(method: DetrendMethod) -> None:
    curve = NumericalCurve(
        LightCurve((0.0, 1.0, 2.0, 12.0, 13.0, 14.0), (1.0, 1.0, 1.0, 2.0, 2.0, 2.0))
    )
    stage = Detrender(60.0, method, min_samples=3)
    np.testing.assert_array_equal(stage(curve).fluxes, 1.0)
    assert stage.estimate(curve).support == (3,) * 6
    assert replace(stage, max_gap_days=20.0).estimate(curve).support == (6,) * 6

    # Neighboring products must remain independent even with no temporal gap.
    raw = RawObservation(
        Target(Mission.TESS, "1"),
        DataProvenance("s1", "1"),
        1,
        42,
        "spoc",
        FluxColumn.SAP,
        120.0,
        95.0,
        tuple(Cadence(i / 720, 1.0, None, 0) for i in range(3)),
    )
    other = replace(
        raw,
        sector_or_quarter=2,
        rows=tuple(Cadence(i / 720, 2.0, None, 0) for i in range(3, 6)),
    )
    combined = normalize(preprocess(raw), preprocess(other))
    split = NumericalCurve(combined.curve).with_fluxes((1.0, 1.0, 1.0, 2.0, 2.0, 2.0))
    output = stage(split)
    assert output.detrending[0].support == (3,) * 6
    assert output.normalization is combined.metadata
    np.testing.assert_array_equal(output.fluxes, 1.0)


@pytest.mark.parametrize("method", list(DetrendMethod))
@pytest.mark.parametrize("width", [0.5, 1.0])
def test_variability_and_transit_depth(method: DetrendMethod, width: float) -> None:
    times = np.arange(1001) / 100
    baseline = 1 + 0.02 * np.sin(np.pi * times / 5)
    times_in_transit = (times >= 4.95) & (times <= 5.05)
    depth = 0.003
    flux = baseline.copy()
    flux[times_in_transit] *= 1 - depth
    curve = NumericalCurve(LightCurve(tuple(times.tolist()), tuple(flux.tolist())))
    stage = Detrender(width, method, transit_windows=((4.95, 5.05),))
    result = stage(curve)
    (estimate,) = result.detrending
    assert estimate.masked_indices == tuple(np.flatnonzero(times_in_transit))
    assert not estimate.skipped_indices
    assert np.std(result.fluxes[~times_in_transit]) < 0.1 * np.std(
        flux[~times_in_transit]
    )
    measured = 1 - np.median(result.fluxes[times_in_transit])
    assert measured == pytest.approx(depth, abs=1e-6)
    assert np.array_equal(curve.fluxes, flux)


def test_masked_refit_and_sparse_windows() -> None:
    curve = series(1.0, 1.0, 0.99, 0.99, 0.99, 1.0, 1.0)
    stage = Detrender(4.0, DetrendMethod.MEDIAN, min_samples=3)
    assert stage(curve).fluxes[3] == 1.0
    masked = replace(stage, transit_windows=((2.0, 4.0),))
    estimate = masked.estimate(curve)
    assert estimate.support[3] == 2
    assert estimate.skipped_indices == tuple(range(7))
    assert estimate.masked_indices == (2, 3, 4)
    assert masked(curve).fluxes[3] == 0.99
    wide = replace(masked, window_days=12.0)
    assert wide.estimate(curve).support == (4,) * 7
    np.testing.assert_array_equal(wide(curve).fluxes, curve.fluxes)
    assert wide.config != stage.config


def test_invalid_parameters_and_output() -> None:
    with pytest.raises(InvalidInput):
        Detrender(nan)
    with pytest.raises(InvalidInput):
        Detrender(1, min_samples=2)
    with pytest.raises(InvalidInput):
        Detrender(1, max_gap_days=0)
    with pytest.raises(InvalidInput):
        Detrender(1, method=Mock())
    for start, end in [(1.0, 0.0), (0.0, inf)]:
        with pytest.raises(InvalidInput):
            Detrender(1, transit_windows=((start, end),))
    with pytest.raises(InvalidInput, match="positive finite"):
        Detrender(20)(series(-1.0, -1.0, -1.0, -1.0, -1.0))
    tiny = 1e-300
    with pytest.raises(InvalidInput, match="flux"):
        Detrender(20, DetrendMethod.MEDIAN)(series(tiny, tiny, tiny, tiny, 1e200))
    with pytest.raises(InvalidInput, match="uncertainty"):
        Detrender(20)(
            NumericalCurve(LightCurve(tuple(range(5)), (tiny,) * 5, (1e200,) * 5))
        )


def test_diagnostics_survive_pipeline(analysis: AnalysisRequest) -> None:
    stage = Detrender(1)
    detector = Mock(config=analysis.config)
    detector.detect.return_value = ()
    result = Pipeline(detector, (stage,)).run(analysis)
    assert result.execution.pipeline.stages == (stage.config,)
    assert result.detrending == detector.detect.call_args.args[0].detrending
    assert result.detrending[0].skipped_indices == (0,)
    lossy = Mock(
        config=AnalysisConfig("lossy", "1"), return_value=NumericalCurve(analysis.curve)
    )
    with pytest.raises(InvalidInput, match="detrending"):
        Pipeline(detector, (stage, lossy)).run(analysis)
    detector.detect.assert_called_once()
