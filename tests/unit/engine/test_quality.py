from dataclasses import replace
from math import inf, nan

import pytest

from heimdall.core import (
    Cadence,
    DataProvenance,
    FluxColumn,
    InvalidInput,
    Mission,
    RawObservation,
    Rejection,
    Target,
)
from heimdall.engine import preprocess


def observation(*rows: Cadence) -> RawObservation:
    return RawObservation(
        Target(Mission.TESS, "123"),
        DataProvenance("synthetic", "1"),
        1,
        42,
        "spoc",
        FluxColumn.PDCSAP,
        120,
        95.0,
        rows,
    )


def test_contaminated_series() -> None:
    raw = observation(
        Cadence(1.0, 4.0, 1.0, 0),
        Cadence(nan, nan, nan, 1),
        Cadence(0.0, inf, 1.0, 0),
        Cadence(0.0, 3.0, 0.0, 0),
        Cadence(0.0, 3.0, nan, 0),
        Cadence(0.0, 3.0, 1.0, 1),
        Cadence(0.0, 5.0, 1.0, 0),
        Cadence(0.0, 9.0, 1.0, 0),
        Cadence(1 / 720, -12.0, 1.0, 64),
    )
    report = preprocess(raw)
    assert report.rejections == (
        None,
        Rejection.TIME,
        Rejection.FLUX,
        Rejection.ERROR,
        Rejection.ERROR,
        Rejection.QUALITY,
        None,
        Rejection.DUPLICATE,
        None,
    )
    assert report.retained == 3
    assert report.rejected_by_reason[Rejection.ERROR] == 2
    assert [s.indices for s in report.segments] == [(6, 8), (0,)]
    assert [r.flux for r in report.rows(report.segments[0])] == [5.0, -12.0]
    assert report.baseline_days == 1
    assert report.coverage_days == pytest.approx(3 / 720)
    assert report.exposure_days == pytest.approx(285 / 86400)
    assert report.gaps_days == pytest.approx((1 - 1 / 720,))
    assert report.median_cadence_seconds == pytest.approx(43200)


def test_mission_masks_and_empty_result() -> None:
    raw = observation(Cadence(1.0, 1.0, None, 16))
    rejected = preprocess(raw)
    assert rejected.retained == 0
    assert rejected.segments == ()
    assert rejected.baseline_days == rejected.coverage_days == 0
    assert preprocess(raw, quality_mask=0).retained == 1
    other = preprocess(replace(raw, target=Target(Mission.KEPLER, "1")))
    assert other.retained == 1
    assert other.median_cadence_seconds is None


def test_invalid_configuration() -> None:
    with pytest.raises(InvalidInput):
        preprocess(observation(), quality_mask=-1)
    with pytest.raises(InvalidInput):
        preprocess(observation(), gap_factor=1)
    with pytest.raises(InvalidInput):
        replace(observation(), exposure_seconds=inf)
    with pytest.raises(InvalidInput):
        replace(observation(), pipeline_version="")
