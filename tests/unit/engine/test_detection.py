"""Period sampling, uncertainty weighting and single-signal diagnostics."""

from dataclasses import replace

import numpy as np
import pytest

from heimdall.core import (
    AnalysisRequest,
    BLSConfig,
    GridSpacing,
    InvalidInput,
    LightCurve,
)
from heimdall.engine import (
    BLSDetector,
    DetectionContext,
    Detrender,
    DurationFamily,
    NoiseCharacterizer,
    NumericalCurve,
    Pipeline,
    evaluate_detrending,
    harmonic_ratio,
    period_grid,
    search_scales,
)
from heimdall.engine.detection.bls import _peaks


@pytest.mark.parametrize(
    "options",
    [
        {"max_period_days": 0.1},
        {"durations_hours": ()},
        {"durations_hours": (1, 1)},
        {"durations_hours": (float("nan"),)},
        {"durations_hours": (90,)},
        {"grid_size": 2},
        {"min_events": 1},
        {"phase_oversample": 0},
        {"min_snr": float("inf")},
        {"spacing": "bad"},
    ],
)
def test_invalid_settings(options: dict[str, object]) -> None:
    with pytest.raises(InvalidInput):
        BLSConfig(**options)  # type: ignore[arg-type]


def test_grids() -> None:
    config = BLSConfig(
        min_period_days=1, max_period_days=10, min_events=3, durations_hours=(6, 3)
    )
    assert config.durations_hours == (3, 6)
    for spacing in GridSpacing:
        p = period_grid(replace(config, spacing=spacing), 12.0)
        assert p[0] == 1 and p[-1] == 6
        assert np.max(np.diff(p) / p[:-1]) * 12 <= 3 / 24 / 3 * 1.01
        x = (
            1 / p
            if spacing == GridSpacing.FREQUENCY
            else np.log(p)
            if spacing == GridSpacing.LOG_PERIOD
            else p
        )
        assert np.allclose(np.diff(x), x[1] - x[0])
    assert period_grid(config, 12, 12)[0] == 2.5
    for baseline, width in ((0, 1), (1, 1), (12, 0), (12, 1e-5), (1e6, 1)):
        with pytest.raises(InvalidInput):
            period_grid(config, baseline, width)
    with pytest.raises(InvalidInput):
        period_grid(replace(config, grid_size=1000001), 12)


def signal() -> LightCurve:
    t = np.arange(0, 12, 1 / 96)
    t = t[(t < 4) | (t >= 6)]
    y = np.where(abs(t % 2 - 0.5) < 0.06, 0.99, 1.0)
    return LightCurve(tuple(t + 2457000), tuple(y), (0.001,) * len(y))


def test_search(analysis: AnalysisRequest) -> None:
    curve = signal()
    detector = BLSDetector(
        BLSConfig(
            min_period_days=1,
            max_period_days=3,
            spacing=GridSpacing.PERIOD,
            grid_size=601,
        )
    )
    request = replace(analysis, curve=curve, config=detector.config)
    pipeline = Pipeline(detector, noise=NoiseCharacterizer())
    result = pipeline.run(request)
    assert result == pipeline.run(request)
    report = result.detection
    assert report and report.weighted and report.sources == (analysis.provenance,)
    assert result.noise and report.noise == result.noise.config
    peak = report.peaks[0]
    assert peak.event_count == 5 and peak.in_transit_samples >= 50
    assert peak.snr == pytest.approx(peak.candidate.fractional_depth / peak.depth_error)
    assert report.periodogram.power[peak.index] == peak.snr
    assert (
        result.candidates == detector.detect(NumericalCurve(curve)) == (peak.candidate,)
    )
    assert peak.candidate.period_days == pytest.approx(2, abs=0.005)
    assert peak.candidate.epoch_bjd_tdb == pytest.approx(2457000.5, abs=0.02)
    assert peak.candidate.fractional_depth == pytest.approx(0.01, abs=0.001)
    assert not BLSDetector(replace(detector.settings, min_snr=1000)).detect(
        NumericalCurve(curve)
    )
    unweighted = NumericalCurve(replace(curve, uncertainties=None))
    equal = detector.search(DetectionContext(unweighted))
    assert not equal.weighted and equal.empirical_sigma == pytest.approx(
        np.std(curve.fluxes)
    )
    with pytest.raises(InvalidInput, match="Uncertainty"):
        detector.detect(
            NumericalCurve(replace(curve, uncertainties=(1e-200,) * len(curve.times)))
        )
    flat = NumericalCurve(replace(curve, fluxes=(1.0,) * len(curve.times)))
    assert not detector.detect(flat)
    # Downweight all the dips. Detector must use the supplied per-sample errors.
    large = tuple(1.0 if f < 1 else 0.001 for f in curve.fluxes)
    assert not detector.detect(NumericalCurve(replace(curve, uncertainties=large)))


def test_invalid_context() -> None:
    detector = BLSDetector()
    curve = NumericalCurve(signal())
    noise = NoiseCharacterizer()(curve)
    for ctx in (
        DetectionContext(NumericalCurve(LightCurve((1.0,), (1.0,)))),
        DetectionContext(curve, families=(DurationFamily(13, 14, (1.0,)),)),
        DetectionContext(curve, replace(noise, segments=())),
        DetectionContext(curve, replace(noise, excluded_indices=(-1,))),
    ):
        with pytest.raises(InvalidInput):
            detector.search(ctx)


def test_independent_scales() -> None:
    curve = NumericalCurve(signal())
    evaluation = evaluate_detrending(
        curve,
        (Detrender(1),),
        families=(DurationFamily(1, 2, (1.0,)), DurationFamily(6, 12, (4.0,))),
    )
    a, b = search_scales(evaluation, BLSDetector(BLSConfig(grid_size=201)))
    assert a.durations_hours == (1, 1.5, 2) and b.durations_hours == (6, 8, 10, 12)
    assert a.detrending != b.detrending and len(b.detrending) == 1
    assert b.periodogram.periods_days[0] == 1.25


def test_ranked_peaks() -> None:
    periods = np.array([1.0, 1.001, 1.002, 1.5, 2.0, 2.5, 4.0])
    values = np.zeros((5, 7))
    values[0] = [10, 1, 9, 1, 8, 1, 11]
    values[2:] = np.array([[0.1], [0.01], [0.001]])
    # Sampling only integer days leaves no baseline for a one-day box.
    aliased = _peaks(BLSConfig(max_peaks=2), np.arange(4.0), 0.0, periods, values)
    assert [p.index for p in aliased] == [4]
    peaks = _peaks(
        BLSConfig(max_peaks=2), np.arange(0.0, 4.0, 0.5), 0.0, periods, values
    )
    # Period four samples only one event. Suppress the neighbor at 1.002.
    assert [p.index for p in peaks] == [0, 4]
    assert peaks[1].harmonic_of_primary == "2:1"
    assert harmonic_ratio(0.5, 2.0, 0.001) == "1:4"
    assert harmonic_ratio(0.8, 2.0, 0.001) is None
