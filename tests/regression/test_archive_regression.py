"""Offline regression checks against complete, unmodified MAST products."""

import json
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from astropy.stats import biweight_location  # type: ignore[import-untyped]

from benchmarks.recovery import score, strategies
from heimdall.core import (
    AlgorithmIdentity,
    AnalysisConfig,
    FluxColumn,
    LightCurve,
    Mission,
    QualityReport,
    Rejection,
    SegmentPolicy,
    SegmentWarning,
    Target,
)
from heimdall.engine import (
    Detrender,
    DetrendMethod,
    NoiseCharacterizer,
    NumericalCurve,
    Pipeline,
    RobustLocalRegression,
    normalize,
    preprocess,
)
from heimdall.service import create_request
from heimdall.worker import Job, read_fits

ROOT = Path(__file__).resolve().parents[1] / "fixtures"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
# One full BJD double has about 40 microseconds between adjacent values.
TIME_ABS_DAYS = 50e-6 / 86400
INTERVAL_ABS_DAYS = 2 * TIME_ABS_DAYS
SECONDS_ABS = 1e-4
# Binary table v1. Read all six columns without Astropy or the application.
RECORD = struct.Struct(">d8x2f8x2fi56x")


@dataclass(frozen=True)
class Product:
    target: str
    mission: str
    catalog_id: str
    sector_or_quarter: int
    data_release: int
    pipeline_version: str
    cadence_seconds: float
    exposure_seconds: float
    rows: int
    path: str
    source: str
    sha256: str
    reference: str


@dataclass(frozen=True)
class Reference:
    noise: dict[str, float]
    trend_anchors: list[dict[str, float]]
    mask: int
    retained: int
    rejected_ranges: list[tuple[int, int, str]]
    segment_lengths: list[int]
    segment_medians: list[float]
    segment_durations_seconds: list[float]
    gaps_days: list[float]
    median_cadence_seconds: float
    baseline_days: float
    coverage_days: float


PRODUCTS = [Product(**entry) for entry in MANIFEST["fixtures"]]


def test_fixture_provenance() -> None:
    assert MANIFEST["version"] == 1
    assert MANIFEST["split"] == "development"
    benchmark = ROOT.parents[1] / "benchmarks/v1/products.json"
    development = {
        row["filename"]: row
        for row in json.loads(benchmark.read_text())
        if row["split"] == "development"
    }
    assert {product.mission for product in PRODUCTS} == {"TESS", "Kepler"}
    assert len({product.catalog_id for product in PRODUCTS}) == len(PRODUCTS)
    for product in PRODUCTS:
        name = Path(product.path).name
        original = development[name]
        assert product.sha256 == original["sha256"]
        assert product.target == original["target"]
        assert product.source.endswith("/" + name)
        assert sha256((ROOT / product.path).read_bytes()).hexdigest() == product.sha256


@pytest.fixture(scope="module", params=PRODUCTS, ids=[p.target for p in PRODUCTS])
def product(request: pytest.FixtureRequest) -> Product:
    assert isinstance(request.param, Product)
    return request.param


@pytest.fixture(scope="module", params=list(FluxColumn))
def column(request: pytest.FixtureRequest) -> FluxColumn:
    return FluxColumn(request.param)


@pytest.fixture(scope="module")
def report(product: Product, column: FluxColumn) -> QualityReport:
    return preprocess(read_fits(ROOT / product.path, flux=column))


@pytest.fixture(scope="module")
def expected(product: Product, column: FluxColumn) -> Reference:
    data = json.loads((ROOT / product.reference).read_text())
    return Reference(**data[column.name.lower()])


def test_real_ingestion(
    product: Product, report: QualityReport, column: FluxColumn
) -> None:
    raw = report.observation
    path = ROOT / product.path
    assert raw.flux_column == column
    assert raw.target == Target(Mission(product.mission), product.catalog_id)
    assert raw.sector_or_quarter == product.sector_or_quarter
    assert raw.pipeline_version == product.pipeline_version
    assert raw.data_release == product.data_release
    assert raw.provenance.source == path.name
    assert raw.provenance.revision == product.sha256
    assert raw.cadence_seconds == pytest.approx(
        product.cadence_seconds, abs=SECONDS_ABS, rel=0
    )
    assert raw.exposure_seconds == pytest.approx(
        product.exposure_seconds, abs=SECONDS_ABS, rel=0
    )
    assert len(raw.rows) == product.rows

    data = path.read_bytes()[20160 : 20160 + product.rows * RECORD.size]
    time, sap, sap_err, pdc, pdc_err, quality = zip(
        *RECORD.iter_unpack(data), strict=True
    )
    flux, errors = (sap, sap_err) if column == FluxColumn.SAP else (pdc, pdc_err)
    offset = 2457000 if product.mission == "TESS" else 2454833
    np.testing.assert_allclose(
        [r.time_bjd_tdb for r in raw.rows],
        np.array(time) + offset,
        atol=TIME_ABS_DAYS,
        rtol=0,
        equal_nan=True,
    )
    np.testing.assert_array_equal([r.quality for r in raw.rows], quality)
    # Binary32 measurements widen losslessly to Python floats.
    np.testing.assert_array_equal([r.flux for r in raw.rows], flux)
    np.testing.assert_array_equal([r.error for r in raw.rows], errors)


def test_real_selection(
    product: Product, report: QualityReport, expected: Reference
) -> None:
    reasons: list[Rejection | None] = [None] * product.rows
    for start, stop, reason in expected.rejected_ranges:
        reasons[start:stop] = [Rejection(reason)] * (stop - start)
    assert report.quality_mask == expected.mask
    assert report.rejections == tuple(reasons)
    assert report.retained == expected.retained
    assert report.exposure_days == pytest.approx(
        expected.retained * product.exposure_seconds / 86400,
        abs=INTERVAL_ABS_DAYS,
        rel=0,
    )
    assert report.retained + sum(report.rejected_by_reason.values()) == product.rows
    assert report.rejected_by_reason == {r: reasons.count(r) for r in Rejection}


def test_real_segments(report: QualityReport, expected: Reference) -> None:
    # Retained rows are strictly chronological in the v1 files. Together with
    # the frozen rejection ranges, each length specifies exact membership.
    assert [len(s.indices) for s in report.segments] == expected.segment_lengths
    rejected = {
        i for start, stop, _ in expected.rejected_ranges for i in range(start, stop)
    }
    assert [i for s in report.segments for i in s.indices] == [
        i for i in range(len(report.observation.rows)) if i not in rejected
    ]
    assert report.gap_factor == 5.0
    assert report.gaps_days == pytest.approx(
        expected.gaps_days, abs=INTERVAL_ABS_DAYS, rel=0
    )
    assert report.baseline_days == pytest.approx(
        expected.baseline_days, abs=INTERVAL_ABS_DAYS, rel=0
    )
    assert report.coverage_days == pytest.approx(
        expected.coverage_days, abs=INTERVAL_ABS_DAYS, rel=0
    )
    assert report.median_cadence_seconds == pytest.approx(
        expected.median_cadence_seconds, abs=SECONDS_ABS, rel=0
    )


def test_real_replay(product: Product, report: QualityReport) -> None:
    raw = report.observation
    before = raw.rows
    preprocess(raw, quality_mask=0)
    assert preprocess(raw) == report
    assert raw.rows is before
    assert sha256((ROOT / product.path).read_bytes()).hexdigest() == product.sha256


def test_real_normalization(
    product: Product, column: FluxColumn, report: QualityReport, expected: Reference
) -> None:
    """Cross-check every scaled sample using frozen medians and raw archive bytes."""
    result = normalize(report)
    curve = result.curve
    data = (ROOT / product.path).read_bytes()[
        20160 : 20160 + product.rows * RECORD.size
    ]
    records = np.array(list(RECORD.iter_unpack(data)), dtype=np.float64)
    keep = np.ones(product.rows, dtype=bool)
    for start, stop, _ in expected.rejected_ranges:
        keep[start:stop] = False
    indices = np.flatnonzero(keep)
    selected = records[keep]
    flux_index = 1 if column == FluxColumn.SAP else 3
    scales = np.repeat(expected.segment_medians, expected.segment_lengths)
    np.testing.assert_array_equal(curve.quality, selected[:, 5])
    np.testing.assert_array_equal(
        curve.times,
        selected[:, 0] + (2457000 if product.mission == "TESS" else 2454833),
    )
    assert curve.uncertainties is not None
    np.testing.assert_allclose(
        curve.fluxes, selected[:, flux_index] / scales, rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        curve.uncertainties, selected[:, flux_index + 1] / scales, rtol=1e-14, atol=0
    )
    offset = 0
    for segment, length, scale in zip(
        result.segments, expected.segment_lengths, expected.segment_medians, strict=True
    ):
        assert segment.report is report
        assert (segment.start, segment.stop) == (offset, offset + length)
        assert segment.median_flux == scale
        assert segment.source.indices == tuple(indices[offset : offset + length])
        assert np.median(curve.fluxes[segment.start : segment.stop]) == pytest.approx(
            1.0, rel=1e-14, abs=0
        )
        offset += length
    assert offset == expected.retained
    assert result == normalize(report)


def test_real_segment_pipeline(report: QualityReport, expected: Reference) -> None:
    """Carry both missions' row mappings through two replacement stages."""
    raw = report.observation
    normalized = normalize(report)
    config = AnalysisConfig("fixture", "1")
    request = create_request(raw.target, normalized.curve, config, raw.provenance)

    def snapshot(curve: NumericalCurve) -> NumericalCurve:
        assert curve.normalization is normalized.metadata
        assert curve.segments is normalized.segments
        return curve.with_fluxes(tuple(map(float, curve.fluxes)))

    stage = Mock(config=AnalysisConfig("snapshot", "1"), side_effect=snapshot)
    detector = Mock(config=config)
    detector.detect.return_value = ()
    result = Job(request).run(Pipeline(detector, (stage, stage)))
    assert stage.call_count == 2
    received = detector.detect.call_args.args[0]
    assert received.normalization is normalized.metadata
    assert result.execution.sources == (raw.provenance,)
    assert result.execution.pipeline.normalization == normalized.metadata.config
    assert normalized.metadata.config.identity == AlgorithmIdentity(
        "segment-median", "1.0.0"
    )
    np.testing.assert_array_equal(received.quality, normalized.curve.quality)
    np.testing.assert_array_equal(
        received.uncertainties, normalized.curve.uncertainties
    )
    np.testing.assert_array_equal(received.fluxes, normalized.curve.fluxes)

    for segment, count, duration in zip(
        normalized.segments,
        expected.segment_lengths,
        expected.segment_durations_seconds,
        strict=True,
    ):
        assert segment.sample_count == count
        assert segment.duration_seconds == pytest.approx(
            duration, abs=SECONDS_ABS, rel=0
        )
        assert segment.warnings == (
            (SegmentWarning.INSUFFICIENT_SAMPLES,) if count < 3 else ()
        )


def test_real_short_segments_are_advisory(
    report: QualityReport, expected: Reference
) -> None:
    default = normalize(report)
    flagged = normalize(
        report, policy=SegmentPolicy(min_samples=6, min_duration_seconds=3600)
    )
    assert flagged.curve.fluxes == default.curve.fluxes
    assert flagged.curve.times == default.curve.times
    assert flagged.curve.uncertainties == default.curve.uncertainties
    assert flagged.curve.quality == default.curve.quality
    for segment, count, duration in zip(
        flagged.segments,
        expected.segment_lengths,
        expected.segment_durations_seconds,
        strict=True,
    ):
        assert (SegmentWarning.INSUFFICIENT_SAMPLES in segment.warnings) == (count < 6)
        assert (SegmentWarning.INSUFFICIENT_DURATION in segment.warnings) == (
            duration < 3600
        )
        if count == 1:
            assert flagged.curve.fluxes[segment.start] == 1.0
            assert (
                segment.median_flux
                == report.observation.rows[segment.source.indices[0]].flux
            )


@pytest.mark.parametrize("method", list(DetrendMethod))
def test_real_detrending(
    report: QualityReport, expected: Reference, method: DetrendMethod
) -> None:
    normalized = normalize(report)
    curve = NumericalCurve(normalized.curve)
    output = Detrender(window_days=0.5, method=method)(curve)
    (estimate,) = output.detrending
    assert output.normalization is normalized.metadata
    assert output.uncertainties is not None and curve.uncertainties is not None
    np.testing.assert_array_equal(output.times, curve.times)
    np.testing.assert_array_equal(output.quality, curve.quality)
    np.testing.assert_allclose(
        output.fluxes * estimate.trend, curve.fluxes, rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        output.uncertainties * estimate.trend, curve.uncertainties, rtol=1e-14, atol=0
    )
    for anchor in expected.trend_anchors:
        i = int(anchor["index"])
        assert estimate.support[i] == anchor["support"]
        assert estimate.trend[i] == pytest.approx(
            anchor[method.value], rel=1e-13, abs=0
        )
    for segment in normalized.segments:
        if segment.sample_count < 5:
            for i in range(segment.start, segment.stop):
                assert i in estimate.skipped_indices
                assert output.fluxes[i] == curve.fluxes[i]


@pytest.mark.parametrize("method", list(DetrendMethod))
def test_real_injected_depth(report: QualityReport, method: DetrendMethod) -> None:
    """Pair each injection with its unmodified control to isolate filter attenuation."""
    result = normalize(report)
    segment = max(result.segments, key=lambda s: s.sample_count)
    times = np.asarray(result.curve.times[segment.start : segment.stop])
    flux = np.asarray(result.curve.fluxes[segment.start : segment.stop])
    center = float(times[len(times) // 2])
    local = np.abs(times - center) <= 0.5
    times, flux = times[local], flux[local]
    inside = np.abs(times - center) <= 0.05
    control = NumericalCurve(LightCurve(tuple(times.tolist()), tuple(flux.tolist())))
    dipped = flux * np.where(inside, 0.997, 1.0)
    injected = control.with_fluxes(tuple(dipped.tolist()))

    def depth(stage: Detrender) -> float:
        original = stage(control)
        filtered = stage(injected)
        assert not filtered.detrending[0].skipped_indices
        return 1 - float(np.median(filtered.fluxes[inside] / original.fluxes[inside]))

    masked = depth(
        Detrender(0.5, method, transit_windows=((center - 0.05, center + 0.05),))
    )
    assert masked == pytest.approx(0.003, abs=1e-12)
    # Compute the expected unmasked loss directly on the in-transit windows.
    ratios = []
    for t in times[inside]:
        fit = np.abs(times - t) <= 0.25
        if method == DetrendMethod.MEDIAN:
            ratios.append(np.median(flux[fit]) / np.median(dipped[fit]))
        else:
            ratios.append(biweight_location(flux[fit]) / biweight_location(dipped[fit]))
    unmasked = depth(Detrender(0.5, method))
    assert unmasked == pytest.approx(1 - 0.997 * np.median(ratios), abs=1e-12)


def test_blind_recovery_snapshot(
    report: QualityReport, product: Product, column: FluxColumn
) -> None:
    """Freeze development-only paired injections separately from physical targets."""
    reference = json.loads((ROOT / "blind-recovery.json").read_text())[product.target][
        column.name
    ]
    normalized = normalize(report)
    segment = max(normalized.segments, key=lambda s: s.sample_count)
    times = np.asarray(normalized.curve.times[segment.start : segment.stop])
    flux = np.asarray(normalized.curve.fluxes[segment.start : segment.stop])
    center = times[round((len(times) - 1) / 2)]
    keep = abs(times - center) <= 1 + 1 / 24 + 0.05
    curve = NumericalCurve(
        LightCurve(tuple(times[keep].tolist()), tuple(flux[keep].tolist()))
    )
    profile = np.where(abs(curve.times - center) <= 1 / 24, 0.003, 0.0)
    for name, expected in reference.items():
        stage = strategies()[name]
        assert not stage.transit_windows
        metrics = score(stage, curve, profile)
        assert metrics["unsupported"] == 0
        for key, value in expected.items():
            assert metrics[key] == pytest.approx(value, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("degree", [1, 2])
def test_real_regression_response(
    product: Product, report: QualityReport, column: FluxColumn, degree: int
) -> None:
    """A 61-cadence cutout keeps both missions in the offline CI budget."""
    result = normalize(report)
    segment = max(result.segments, key=lambda s: s.sample_count)
    center = (segment.start + segment.stop) // 2
    section = slice(center - 30, center + 31)
    curve = NumericalCurve(
        LightCurve(result.curve.times[section], result.curve.fluxes[section])
    )
    window = 40 * report.observation.cadence_seconds / 86400
    stage = Detrender(window, estimator=RobustLocalRegression(degree))
    profile = np.zeros(61)
    profile[28:33] = 0.003
    metrics = score(stage, curve, profile)
    expected = json.loads((ROOT / "local-regression.json").read_text())[product.target][
        column.name
    ][str(degree)]
    assert metrics["unsupported"] == 0
    for key, value in expected.items():
        assert metrics[key] == pytest.approx(value, rel=1e-7, abs=1e-6)


def test_real_noise(report: QualityReport, expected: Reference) -> None:
    normalized = normalize(report)
    stage = Detrender(0.5, DetrendMethod.MEDIAN)
    curve = stage(NumericalCurve(normalized.curve))
    noise = NoiseCharacterizer((3.0,))(curve)
    assert noise.normalization == normalized.metadata.config
    assert noise.detrending == (stage.config,)
    assert noise.excluded_indices == curve.detrending[0].skipped_indices
    assert noise.samples + len(noise.excluded_indices) == report.retained
    assert [(s.start, s.stop) for s in noise.segments] == [
        (s.start, s.stop) for s in normalized.segments
    ]
    longest = max(noise.segments, key=lambda s: s.stop - s.start)
    (three,) = longest.durations
    reference = expected.noise
    assert three.bins == reference["bins"] and three.samples == reference["samples"]
    for key, value in (
        ("scatter", longest.scatter_ppm),
        ("robust", longest.robust_ppm),
        ("precision", three.precision_ppm),
        ("robust_precision", three.robust_ppm),
        ("white", three.white_ppm),
        ("measurement", three.measurement_ppm),
    ):
        assert value == pytest.approx(reference[key], abs=1e-8, rel=1e-10)
    assert three.beta == pytest.approx(
        reference["precision"] / reference["white"], abs=1e-9
    )
    assert noise.durations[0].bins == sum(
        s.durations[0].bins
        for s in noise.segments
        if s.durations[0].precision_ppm is not None
    )
