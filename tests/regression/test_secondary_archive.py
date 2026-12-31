"""TESS binary controls outside the sampling domains used to fit synthetic nulls."""

import json
from dataclasses import replace

import pytest

from benchmarks.noise_aware import normalized
from benchmarks.recovery import ROOT
from benchmarks.secondary_archive import archive
from benchmarks.secondary_report import domain
from heimdall.core import (
    AssessmentState,
    EmpiricalNull,
    ErrorModel,
    ScanKind,
    TransitCandidate,
    VettingCalibrationProfile,
    VettingConfig,
)
from heimdall.engine import secondary_scan, significance
from heimdall.worker import read_fits


@pytest.mark.parametrize("index", [0, 1, 2])
def test_tess_eclipse_support(index: int) -> None:
    item = json.loads((ROOT / "v9_1" / "products.json").read_text())[index]
    record = archive(item)
    raw = read_fits(ROOT.parent / "tests" / "fixtures" / "vetting" / item["filename"])
    data = secondary_scan(
        normalized(raw),
        TransitCandidate(item["period_days"], item["epoch"], 0.03),
        item["hours"],
        VettingConfig(),
    )
    spec = domain("TESS", ScanKind.FREE, ErrorModel.REGULARIZED)
    profile = VettingCalibrationProfile(spec, EmpiricalNull((1.0,) * 100))
    assert significance(data, spec, profile).state == AssessmentState.OUTSIDE
    matching = replace(spec, template=(raw.target.catalog_id, raw.sector_or_quarter))
    status = significance(data, matching, replace(profile, domain=matching)).state
    best = record["winners"]["unrestricted"]
    if index == 2:
        assert record["primary"] == 6 and status == AssessmentState.EXPERIMENTAL
        assert best["signal"]["events"] == 4 and best["support"] == "moderate"
        assert best["signal"]["depth_ppm"] == pytest.approx(1063.6, abs=1)
        assert record["winners"]["targeted"]["signal"]["phase"] == 0.5
        return
    assert best["signal"]["events"] == 2
    assert best["support"] == "very_limited" and best["duration_floor_ppm"] > 0
    if index == 0:
        assert record["primary"] == 3 and record["support"] == "measured"
        assert best["signal"]["phase"] == 0.5
        assert best["signal"]["depth_ppm"] == pytest.approx(14222.5, abs=1)
        assert status == AssessmentState.EXPERIMENTAL
    else:
        assert record["primary"] == 1 and record["support"] == "inconclusive"
        assert record["winners"]["targeted"] is None
        assert status == AssessmentState.INCONCLUSIVE
