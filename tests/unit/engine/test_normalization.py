"""Normalization is local to each product and each continuous interval."""

from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from heimdall.core import (
    Cadence,
    DataProvenance,
    FluxColumn,
    InvalidInput,
    LightCurve,
    Mission,
    NormalizedLightCurve,
    RawObservation,
    SegmentPolicy,
    SegmentWarning,
    Target,
)
from heimdall.engine import NumericalCurve, normalize, preprocess


def observation(*rows: Cadence) -> RawObservation:
    return RawObservation(
        Target(Mission.TESS, "123"),
        DataProvenance("sector-1", "v1"),
        1,
        42,
        "spoc",
        FluxColumn.PDCSAP,
        120.0,
        95.0,
        rows,
    )


def test_filtered_gapped_curve() -> None:
    raw = observation(
        Cadence(1.0, 300.0, 6.0, 0),
        Cadence(0.0, 90.0, 1.0, 64),
        Cadence(1 / 720, 1e6, 1.0, 1),
        Cadence(2 / 720, 110.0, 2.0, 0),
        Cadence(1 + 1 / 720, -15.0, 3.0, 0),
        Cadence(1 + 2 / 720, 600.0, 9.0, 0),
    )
    report = preprocess(raw)
    result = normalize(report)
    assert result.curve.times == (0.0, 2 / 720, 1.0, 1 + 1 / 720, 1 + 2 / 720)
    assert result.curve.quality == (64, 0, 0, 0, 0)
    assert result.curve.fluxes == (0.9, 1.1, 1.0, -0.05, 2.0)
    assert result.curve.uncertainties == (0.01, 0.02, 0.02, 0.01, 0.03)
    assert [
        (s.start, s.stop, s.median_flux, s.source.indices) for s in result.segments
    ] == [(0, 2, 100.0, (1, 3)), (2, 5, 300.0, (0, 4, 5))]
    assert result.segments[1].report is report
    assert tuple(NumericalCurve(result.curve).fluxes) == result.curve.fluxes
    # A caller-supplied gap policy is authoritative.
    assert len(normalize(preprocess(raw, gap_factor=1000)).segments) == 1


@pytest.mark.parametrize("mission", list(Mission))
def test_adjacent_products_stay_separate(mission: Mission) -> None:
    raw = replace(
        observation(Cadence(0.0, 30.0, None, 0)), target=Target(mission, "123")
    )
    later = replace(
        raw,
        sector_or_quarter=2,
        provenance=DataProvenance("later", "v2"),
        rows=(Cadence(1 / 720, 90.0, None, 0), Cadence(2 / 720, 110.0, None, 0)),
    )
    first, second = preprocess(raw), preprocess(later)
    result = normalize(second, first)
    assert result == normalize(first, second)
    assert result.curve.fluxes == (1.0, 0.9, 1.1)
    assert result.curve.uncertainties is None
    assert [s.median_flux for s in result.segments] == [30.0, 100.0]
    assert [s.report.observation.provenance for s in result.segments] == [
        raw.provenance,
        later.provenance,
    ]


@pytest.mark.parametrize("flux", [0.0, -1.0])
def test_invalid_baseline(flux: float) -> None:
    raw = observation(Cadence(0.0, 50.0, 1.0, 0), Cadence(1.0, flux, 1.0, 0))
    with pytest.raises(InvalidInput, match="median.*row 1"):
        normalize(preprocess(raw))


def test_invalid_combinations() -> None:
    raw = observation(Cadence(0.0, 50.0, 1.0, 0))
    report = preprocess(raw)
    with pytest.raises(InvalidInput, match="No usable"):
        normalize(report, preprocess(observation(Cadence(1.0, 50.0, 1.0, 1))))
    with pytest.raises(InvalidInput, match="Overlapping"):
        normalize(report, report)
    with pytest.raises(InvalidInput, match="Uncertainties"):
        normalize(report, preprocess(observation(Cadence(1.0, 1.0, None, 0))))
    for other in (
        replace(raw, target=Target(Mission.TESS, "456")),
        replace(raw, flux_column=FluxColumn.SAP),
    ):
        with pytest.raises(InvalidInput, match="different"):
            normalize(report, preprocess(other))


@given(st.lists(st.integers(1, 100000), min_size=1, max_size=40), st.integers(1, 1000))
def test_scale_invariance(fluxes: list[int], factor: int) -> None:
    rows = tuple(Cadence(i / 720, value, 2.0, 0) for i, value in enumerate(fluxes))
    scaled = tuple(replace(r, flux=r.flux * factor, error=2.0 * factor) for r in rows)
    original = normalize(preprocess(observation(*rows)))
    rescaled = normalize(preprocess(observation(*scaled)))
    # The physical scales differ, while all relative measurements must agree.
    assert replace(original.curve, normalization=None) == replace(
        rescaled.curve, normalization=None
    )
    assert original.segments[0].median_flux * factor == rescaled.segments[0].median_flux


@pytest.mark.parametrize("depth", [0.0001, 0.01, 0.1])
def test_injected_depth_across_baseline_changes(depth: float) -> None:
    rows = tuple(
        Cadence(
            day + i / 720,
            baseline * (1 - depth if i in (3, 4) else 1),
            baseline * 0.001,
            0,
        )
        for day, baseline in enumerate((1000.0, 4800.0))
        for i in range(9)
    )
    result = normalize(preprocess(observation(*rows)))
    assert len(result.segments) == 2
    for segment in result.segments:
        flux = result.curve.fluxes[segment.start : segment.stop]
        assert not segment.warnings
        assert flux[:3] + flux[5:] == (1.0,) * 7
        assert [1 - f / flux[0] for f in flux[3:5]] == pytest.approx(
            [depth, depth], abs=1e-14
        )
    assert result.curve.uncertainties == pytest.approx([0.001] * 18)


def test_short_segments_are_flagged_and_retained() -> None:
    # A fully in-transit segment lacks an independent out-of-transit baseline.
    raw = observation(
        Cadence(0.0, 990.0, None, 0),
        Cadence(1.0, 990.0, None, 0),
        Cadence(1 + 1 / 720, 990.0, None, 0),
        Cadence(1 + 2 / 720, 990.0, None, 0),
    )
    report = preprocess(raw)
    normalized = normalize(
        report, policy=SegmentPolicy(min_samples=3, min_duration_seconds=300)
    )
    singleton, short = normalized.segments
    assert singleton.duration_seconds == 0
    assert singleton.warnings == (
        SegmentWarning.INSUFFICIENT_SAMPLES,
        SegmentWarning.INSUFFICIENT_DURATION,
    )
    assert short.sample_count == 3
    assert short.duration_seconds == pytest.approx(240)
    assert short.warnings == (SegmentWarning.INSUFFICIENT_DURATION,)
    assert normalized.curve.fluxes == (1.0,) * 4
    assert short.report.rows(short.source)[0].flux == 990.0
    assert dict(normalized.metadata.config.parameters) == {
        "min_samples": "3",
        "min_duration_seconds": "300.0",
    }
    assert normalize(report).segments[0].warnings == (
        SegmentWarning.INSUFFICIENT_SAMPLES,
    )


def test_metadata_validation() -> None:
    with pytest.raises(InvalidInput):
        SegmentPolicy(min_samples=0)
    with pytest.raises(InvalidInput):
        SegmentPolicy(min_duration_seconds=float("nan"))
    with pytest.raises(InvalidInput):
        NormalizedLightCurve(LightCurve((0.0,), (1.0,)))
    result = normalize(preprocess(observation(Cadence(0.0, 1.0, None, 0))))
    with pytest.raises(InvalidInput, match="rows"):
        replace(result.curve, times=(1.0,))
    with pytest.raises(InvalidInput, match="rows"):
        replace(result.curve, quality=(64,))
    with pytest.raises(InvalidInput, match="coverage"):
        replace(result.curve, normalization=replace(result.metadata, segments=()))
    with pytest.raises(InvalidInput, match="bounds"):
        replace(
            result.curve,
            normalization=replace(result.metadata, segments=result.segments * 2),
        )
