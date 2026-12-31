"""Check time averaging, support and correlation on signals with known behavior."""

from dataclasses import replace
from math import sqrt
from statistics import stdev
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray

from heimdall.core import AnalysisRequest, InvalidInput, LightCurve
from heimdall.engine import Detrender, NoiseCharacterizer, NumericalCurve, Pipeline


def sampled(
    ppm: NDArray[np.float64], hours: NDArray[np.float64] | None = None
) -> NumericalCurve:
    t = np.arange(len(ppm)) if hours is None else hours
    return NumericalCurve(
        LightCurve(tuple((2457000 + t / 24).tolist()), tuple((1 + ppm * 1e-6).tolist()))
    )


def test_hand_computed_statistics_and_errors() -> None:
    ppm = np.array([-3.0, -1.0, 1.0, 3.0, 5.0, 7.0, 9.0])
    times = tuple((2457000 + np.arange(7) / 24).tolist())
    curve = NumericalCurve(
        LightCurve(times, tuple((1 + ppm * 1e-6).tolist()), (3e-6, 4e-6) * 3 + (5e-6,))
    )
    noise = NoiseCharacterizer((2.0,), min_bins=3)
    report = noise(curve)
    assert noise(curve) == report
    assert report.samples == 7 and not report.excluded_indices
    (segment,) = report.segments
    assert segment.rms_ppm == pytest.approx(sqrt(175 / 7))
    assert segment.scatter_ppm == pytest.approx(stdev(ppm))
    assert segment.robust_ppm == pytest.approx(4 * 1.48260222)
    assert segment.lag_one == pytest.approx(1.0)
    assert segment.difference_ppm == pytest.approx(0, abs=1e-8)
    assert segment.measurement_ppm == pytest.approx(sqrt(100 / 7))
    (duration,) = report.durations
    assert duration.bins == 3 and duration.samples == 6
    assert duration.precision_ppm == pytest.approx(4.0)
    assert duration.white_ppm == pytest.approx(sqrt(7))
    assert duration.excess_ppm == pytest.approx(3.0)
    assert duration.beta == pytest.approx(4 / sqrt(7))
    assert duration.measurement_ppm == pytest.approx(2.5)
    assert not curve.detrending


def test_white_and_correlated_controls() -> None:
    rng = np.random.default_rng(6)
    noise = NoiseCharacterizer((6.0,))
    white = noise(sampled(rng.normal(0, 100, 30000)))
    segment = white.segments[0]
    assert segment.robust_ppm == pytest.approx(100, rel=0.03)
    assert segment.difference_ppm == pytest.approx(100, rel=0.03)
    assert segment.lag_one == pytest.approx(0, abs=0.03)
    assert white.durations[0].precision_ppm == pytest.approx(100 / sqrt(6), rel=0.04)
    assert white.durations[0].beta == pytest.approx(1, abs=0.04)
    red = noise(sampled(np.repeat(rng.normal(0, 100, 5000), 6)))
    assert red.durations[0].beta == pytest.approx(sqrt(6), rel=0.001)
    assert red.segments[0].lag_one == pytest.approx(5 / 6, abs=0.02)
    assert red.segments[0].difference_ppm == 0
    assert red.durations[0].measurement_ppm is None


def test_unequal_occupancy_and_missing_pairs() -> None:
    t = np.array([0.0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
    curve = sampled(t, t)
    strict = NoiseCharacterizer((4.0,), min_bins=3)
    segment = strict(curve).segments[0]
    assert segment.pairs == 10
    assert segment.durations[0].bins == 2
    assert segment.durations[0].precision_ppm is None
    loose = replace(strict, min_coverage=0.75)(curve).durations[0]
    assert loose.samples == 11
    assert loose.precision_ppm == pytest.approx(stdev([1.5, 16 / 3, 9.5]))
    assert loose.white_ppm == pytest.approx(
        stdev(t[:-1]) * sqrt((0.25 + 1 / 3 + 0.25) / 3)
    )


def test_segments_pooled_by_degrees_of_freedom() -> None:
    t = np.r_[0.0:6.0, 20.0:28.0]
    curve = sampled(np.r_[0.0:6.0, 100.0:108.0], t)
    report = NoiseCharacterizer((2.0,), min_bins=3)(curve)
    assert [(s.start, s.stop, s.pairs) for s in report.segments] == [
        (0, 6, 5),
        (6, 14, 7),
    ]
    assert report.durations[0].precision_ppm == pytest.approx(
        sqrt((2 * 4 + 3 * (20 / 3)) / 5)
    )
    assert report.durations[0].bins == 7
    # Noise analysis must inherit even stricter, manually chosen stage boundaries.
    times = np.r_[0.0:6.0, 8.0:16.0]
    split = Detrender(4, max_gap_days=1.5 / 24)(sampled(times, times))
    assert len(NoiseCharacterizer(max_gap_days=10)(split).segments) == 2


def test_flat_sparse_and_excluded_rows() -> None:
    noise = NoiseCharacterizer((0.25, 2.0), min_bins=2)
    flat = noise(sampled(np.zeros(12)))
    assert flat.durations[0].precision_ppm is None
    assert flat.durations[1].precision_ppm == 0
    assert flat.durations[1].beta is flat.segments[0].lag_one is None
    single = noise(sampled(np.zeros(1))).segments[0]
    assert single.cadence_seconds is single.scatter_ppm is single.robust_ppm is None
    curve = sampled(np.arange(12.0))
    filtered = Detrender(2, transit_windows=((curve.times[2], curve.times[3]),))(curve)
    assert noise(filtered).excluded_indices == (2, 3)
    assert noise(filtered).segments[0].pairs == 8
    skipped = noise(Detrender(0.01)(curve))
    assert skipped.samples == 0 and skipped.segments[0].rms_ppm is None
    estimate = replace(filtered.detrending[0], converged=(False,) + (True,) * 11)
    assert replace(noise, exclude_nonconverged=True)(
        curve.remove_trend(estimate)
    ).excluded_indices == (0, 2, 3)


def test_pipeline_reports_final_curve_without_modification(
    analysis: AnalysisRequest,
) -> None:
    detector = Mock(config=analysis.config)
    detector.detect.return_value = ()
    noise = NoiseCharacterizer()
    stage = Detrender(1.0)
    result = Pipeline(detector, (stage,), noise=noise).run(analysis)
    snapshot = detector.detect.call_args.args[0]
    assert result.noise == noise(snapshot)
    assert result.noise is not None and result.noise.detrending == (stage.config,)
    assert result.execution.pipeline.noise == noise.config
    assert Pipeline(detector).run(analysis).noise is None


def test_invalid_config() -> None:
    for widths in ((), (1.0, 1.0), (float("inf"),), (-1.0,)):
        with pytest.raises(InvalidInput):
            NoiseCharacterizer(widths)
    with pytest.raises(InvalidInput):
        NoiseCharacterizer(min_bins=1)
    with pytest.raises(InvalidInput):
        NoiseCharacterizer(min_coverage=0)
    with pytest.raises(InvalidInput):
        NoiseCharacterizer(max_gap_days=0)


def test_robust_duration_scatter_resists_single_dip() -> None:
    flux = np.ones(120)
    flux[50:54] = 0.99
    curve = NumericalCurve(
        LightCurve(tuple((np.arange(120) / 24).tolist()), tuple(flux.tolist()))
    )
    (duration,) = NoiseCharacterizer((6.0,))(curve).durations
    assert duration.precision_ppm is not None and duration.precision_ppm > 1000
    assert duration.robust_ppm == 0
    with pytest.raises(InvalidInput, match="numerical range"):
        NoiseCharacterizer()(NumericalCurve(LightCurve((1.0,), (1e308,))))
