"""Scan-level calibration, evidence provenance and conditional event diagnostics."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from benchmarks.secondary_report import load_profile
from heimdall.core import (
    AssessmentState,
    CalibrationDomain,
    EmpiricalNull,
    ErrorModel,
    InvalidInput,
    LightCurve,
    ScanKind,
    SecondarySupport,
    TransitCandidate,
    VettingCalibrationProfile,
    VettingConfig,
)
from heimdall.engine import (
    NumericalCurve,
    interval_coverage,
    secondary_scan,
    significance,
)
from heimdall.engine.vetting.phase import support_level

CONFIG = VettingConfig()
C = TransitCandidate(2, 2457001, 0.015)


def curve() -> NumericalCurve:
    times = np.arange(0, 16, 1 / 120)
    phase = (times - 1) / 2
    y = 1 - 0.015 * (abs(phase - np.rint(phase)) < 0.04)
    offset = phase - 0.35
    y -= np.where(abs(offset - np.rint(offset)) < 0.035, 0.005 + 0.0001 * times, 0)
    y += 0.002 * (abs(phase - np.floor(phase) - 0.75) < 0.035)
    return NumericalCurve(
        LightCurve(tuple(times + 2457000), tuple(y), (0.0001,) * len(y))
    )


def test_competing_phases_and_omissions() -> None:
    data = secondary_scan(curve(), C, 4, CONFIG)
    assert data.primary_events == 8
    assert {s.kind for s in data.scans} == set(ScanKind)
    free = data.scan(ScanKind.FREE)
    target = data.scan(ScanKind.TARGETED)
    assert free.attempted > target.attempted == 6
    assert free.attempted >= free.eligible >= len(free.hypotheses) > 1
    assert all(abs(h.signal.phase - 0.5) < 0.026 for h in target.hypotheses)
    best = free.best(ErrorModel.EVENT)
    assert best and abs(best.signal.phase - 0.35) < 0.04
    assert best.split_depths_ppm and best.split_depths_ppm[1] > best.split_depths_ppm[0]
    assert any(e.band_error_ppm > 0 for e in best.events)
    assert best.support == SecondarySupport.EXTENDED
    assert 1 <= best.effective_events <= best.signal.events
    assert sum(e.contribution for e in best.events) == pytest.approx(1.0)
    for e in best.events:
        others = [v.depth_ppm for v in best.events if v.cycle != e.cycle]
        assert e.omitted_depth_ppm == pytest.approx(np.mean(others))
        assert e.measurement_ppm > 0 and e.samples >= 2
    for model in ErrorModel:
        inv = data.scan(ScanKind.INVERTED).best(model)
        joint = data.scan(ScanKind.JOINT).best(model)
        dip = free.best(model)
        assert inv and joint and dip
        assert joint.statistic(model) == max(dip.statistic(model), inv.statistic(model))
    assert best.statistic(ErrorModel.DURATION) <= best.statistic(ErrorModel.EVENT)
    assert data.scan(ScanKind.MATCHED).best(ErrorModel.EVENT)
    assert data.scan(ScanKind.WIDE).attempted < free.attempted


def test_domain_validation_and_ties() -> None:
    data = secondary_scan(curve(), C, 4, CONFIG)
    domain = CalibrationDomain(
        "test", 720, "blind-1", CONFIG, ScanKind.FREE, ErrorModel.REGULARIZED
    )
    best = data.scan(domain.kind).best(domain.estimator)
    assert best
    value = best.statistic(domain.estimator)
    profile = VettingCalibrationProfile(domain, EmpiricalNull((0.0,) * 98 + (value,)))
    assert load_profile(json.loads(json.dumps(asdict(profile)))) == profile
    result = significance(data, domain, profile)
    assert result.state == AssessmentState.EXPERIMENTAL and result.probability == 0.02
    for other in (
        replace(domain, mission="other"),
        replace(domain, selection="five"),
        replace(domain, template=("123", 1)),
        replace(domain, settings=replace(CONFIG, phase_bins=20)),
    ):
        assert significance(data, other, profile).state == AssessmentState.OUTSIDE
    assert (
        significance(replace(data, primary_events=1), domain, profile).state
        == AssessmentState.INCONCLUSIVE
    )
    assert (
        replace(profile, null=EmpiricalNull((1.0,))).evaluate(domain, 2.0, True).state
        == AssessmentState.INSUFFICIENT
    )
    with pytest.raises(InvalidInput):
        replace(domain, cadence_seconds=0)
    with pytest.raises(InvalidInput):
        replace(profile, null=EmpiricalNull((-1.0,)))
    with pytest.raises(InvalidInput):
        profile.evaluate(domain, float("nan"), True)
    with pytest.raises(InvalidInput):
        secondary_scan(curve(), C, 50, CONFIG)


def test_coverage_and_support() -> None:
    assert [support_level(n) for n in (0, 2, 3, 4, 6)] == list(SecondarySupport)
    interval = interval_coverage(5, 10)
    assert interval.lower == pytest.approx(0.23659, abs=0.0001)
    assert interval.upper == pytest.approx(1 - interval.lower)
    with pytest.raises(InvalidInput):
        interval_coverage(0, 0)
