"""Duration alignment, support, drift and time-lag controls."""

from dataclasses import replace
from statistics import median, pstdev, stdev

import numpy as np
import pytest
from numpy.typing import NDArray

from heimdall.core import InvalidInput, LightCurve, NoiseReliability
from heimdall.engine import (
    Detrender,
    DetrendMethod,
    DurationFamily,
    NoiseCharacterizer,
    NumericalCurve,
    evaluate_detrending,
)


def series(
    values: NDArray[np.float64], t: NDArray[np.float64] | None = None
) -> NumericalCurve:
    hours = np.arange(len(values)) if t is None else t
    return NumericalCurve(
        LightCurve(
            tuple((hours / 24).tolist()),
            tuple((1 + values * 1e-6).tolist()),
            (1e-5,) * len(values),
        )
    )


def test_phase_sensitivity() -> None:
    values = np.tile([10.0, 10.0, 10.0, 10.0, -10.0, -10.0, -10.0, -10.0], 12)
    measure = NoiseCharacterizer((4.0,))
    curve = series(values)
    report = measure(curve)
    (aligned,) = report.alignments
    expected = []
    for index, estimate in enumerate(aligned.estimates):
        means = [
            float(values[i : i + 4].mean()) for i in range(index, len(values) - 3, 4)
        ]
        assert estimate.bins == len(means)
        expected.append(stdev(means))
        assert estimate.precision_ppm == pytest.approx(expected[-1], abs=1e-8)
    assert report.durations == replace(measure, offsets=(0.0,))(curve).durations
    assert aligned.precision_ppm == pytest.approx(median(expected))
    assert aligned.dispersion_ppm == pytest.approx(pstdev(expected))
    assert (
        aligned.support_bins == 23 and aligned.reliability == NoiseReliability.MODERATE
    )
    assert aligned.warnings == ("alignment_sensitive",)


@pytest.mark.parametrize(
    ("bins", "rating"),
    [(4, "insufficient"), (5, "very_low"), (10, "low"), (20, "moderate"), (50, "high")],
)
def test_support(bins: int, rating: str) -> None:
    result = NoiseCharacterizer((1.0,), offsets=(0.0,))(series(np.ones(bins)))
    (item,) = result.alignments
    assert item.reliability == rating
    assert item.dispersion_ppm is None
    assert ("missing_offsets" in item.warnings) == (bins < 5)


def test_drift_and_gaps() -> None:
    values = np.tile([1.0, 0.0, -1.0, 0.0], 10)
    curve = series(np.r_[values, values * 10, values], np.r_[0.0:80.0, 100.0:140.0])
    measure = NoiseCharacterizer(
        (2.0,), local_bins=20, lags_hours=(1.0, 2.0, 4.0, 100.0)
    )
    first, last = measure(curve).segments
    assert [(w.start, w.stop) for w in first.local] == [(0, 40), (40, 80)]
    assert last.local[0].start == 80
    assert first.coverage == pytest.approx(1.0)
    assert first.local[0].robust_ppm is not None
    assert first.local[1].robust_ppm == pytest.approx(10 * first.local[0].robust_ppm)
    assert first.local[0].alignment.estimates[0].measurement_ppm == pytest.approx(
        10 / np.sqrt(2)
    )
    assert [c.pairs for c in last.correlations] == [39, 38, 36, 0]
    assert last.correlations[1].coefficient == pytest.approx(-1.0)
    assert last.correlations[2].coefficient == pytest.approx(1.0)
    assert last.correlations[-1].coefficient is None


def test_irregular_lags_and_exclusions() -> None:
    t = np.array([0.0, 1.0, 2.1, 3.0, 4.0, 5.0, 6.0, 7.0])
    curve = series(t, t)
    analyze = NoiseCharacterizer(
        (1.0,), lags_hours=(1.0,), lag_tolerance=0.05, local_bins=6
    )
    masked = Detrender(1, transit_windows=((4 / 24, 4 / 24),))(curve)
    (segment,) = analyze(masked).segments
    assert segment.correlations[0].pairs == 3
    assert segment.coverage == pytest.approx(7 / 8)
    assert "missing_offsets" in segment.local[0].alignment.warnings
    skipped = analyze(Detrender(0.01)(curve))
    assert skipped.segments[0].correlations[0].pairs == 0
    assert skipped.segments[0].local[-1].robust_ppm is None


def test_evaluation_independent() -> None:
    curve = series(np.arange(60.0))
    strategies = (Detrender(1.0), Detrender(1.0, DetrendMethod.MEDIAN))
    families = (DurationFamily(1, 3, (0.5, 1.0)), DurationFamily(3, 6, (1.0, 2.0)))
    noise = NoiseCharacterizer((2.0,))
    result = evaluate_detrending(curve, strategies, noise, families)
    assert result.original is curve and result.original_noise == noise(curve)
    assert len(result.configurations) == 6
    for i, item in enumerate(result.configurations):
        expected = replace(strategies[i // 3], window_days=item.scale.window_days)(
            curve
        )
        assert item.noise == noise(expected)
        assert item.edge_fraction > 0
        assert (
            item.excluded_fraction
            == item.unconverged_fraction
            == item.skipped_fraction
            == item.fallback_fraction
            == 0
        )
    with pytest.raises(InvalidInput):
        evaluate_detrending(curve, ())


def test_gaussian_alignment_and_short_tail() -> None:
    curve = series(np.random.default_rng(61).normal(0, 100, 12001))
    result = NoiseCharacterizer((4.0,), local_bins=50, lags_hours=(1.0, 4.0))(curve)
    aligned = result.alignments[0]
    assert aligned.robust_ppm == pytest.approx(50.0, rel=0.05)
    assert aligned.precision_ppm == pytest.approx(50.0, rel=0.05)
    assert (
        result.segments[0].local[-1].alignment.reliability
        == NoiseReliability.INSUFFICIENT
    )
    for lag in result.segments[0].correlations:
        assert lag.coefficient == pytest.approx(0.0, abs=0.04)


def test_invalid_settings() -> None:
    for offsets in [(), (0.5,), (0.0, 0.0), (0.0, 1.0)]:
        with pytest.raises(InvalidInput):
            NoiseCharacterizer(offsets=offsets)
    with pytest.raises(InvalidInput):
        NoiseCharacterizer(lags_hours=(-1.0,))
    with pytest.raises(InvalidInput):
        NoiseCharacterizer(lag_tolerance=1.0)
    with pytest.raises(InvalidInput):
        NoiseCharacterizer(local_bins=4)


def test_segment_variation_and_partial_local_offset() -> None:
    # A final observed cadence extends beyond the block. A shifted bin
    # cannot borrow that overshoot to claim a sixth complete bin.
    hours = np.r_[np.arange(30) * 0.85, 50 + np.arange(30) * 0.85]
    curve = series(np.sin(hours) * np.repeat([10.0, 50.0], 30), hours)
    noise = NoiseCharacterizer((2.0,), local_bins=6, offsets=(0.0, 0.1))
    report = evaluate_detrending(
        curve, (Detrender(1.0),), noise, (DurationFamily(1, 3, (1.0,)),)
    )
    config = report.configurations[0]
    first = config.noise.segments[0].local[0]
    assert first.alignment.estimates[1].bins == 5
    assert (
        config.segment_dispersion_ppm[0] is not None
        and config.segment_dispersion_ppm[0] > 0
    )
