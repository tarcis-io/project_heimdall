"""Loss stages, partial transits and isolated calibration populations."""

import json

import numpy as np
import pytest

from benchmarks.calibration import blocks, generate
from benchmarks.detection import Truth
from benchmarks.detection_losses import Row, classify
from benchmarks.observability import observability, retention
from benchmarks.readiness import summarize
from benchmarks.recovery import ROOT
from heimdall.core import InvalidInput, LightCurve
from heimdall.engine import NumericalCurve


def test_partial_events() -> None:
    curve = NumericalCurve(LightCurve((0.0, 1.0, 2.0, 3.0), (1.0,) * 4, (0.001,) * 4))
    truth = Truth("test", 2.0, 0.0, 2.0, 0.1)
    loss = np.array([0.001, 0, 0.0005, 0])
    obs = observability(curve, loss, truth, 3600, 1000)
    assert (obs.events, obs.samples) == (2, 2)
    assert obs.effective_events == 0.75
    assert obs.duration_snr == pytest.approx(0.75**0.5)
    assert obs.white_snr == pytest.approx(np.linalg.norm(loss - loss.mean()) / 0.001)
    missing = observability(curve, loss, truth, 3600, None, (0, 2))
    assert missing.duration_snr is None and missing.events == 0
    assert retention(curve, curve, loss) == 0
    assert retention(curve, curve, loss, (0, 2)) is None


def test_resampling() -> None:
    raw = generate("Kepler", 487, "correlated")
    sample = blocks(raw, 500)
    assert sample.rows == blocks(raw, 500).rows
    assert any(
        a.flux != b.flux
        for a, b in zip(sample.rows, raw.rows, strict=True)
        if np.isfinite(a.flux)
    )
    # Missing archive rows contain NaNs. Compare the unmodified columns explicitly.
    for column in ("time_bjd_tdb", "quality", "error"):
        np.testing.assert_equal(
            np.array([getattr(a, column) for a in sample.rows]),
            np.array([getattr(b, column) for b in raw.rows]),
        )
    assert all(
        a is b
        for a, b in zip(sample.rows, raw.rows, strict=True)
        if b.quality or not np.isfinite(b.flux)
    )


def test_outcomes() -> None:
    stage: Row = dict(
        observability=dict(events=1),
        matched_power=None,
        local_rank=None,
        peak_rank=None,
    )
    row: Row = dict(
        stages=[stage],
        member=True,
        representative=False,
        rank=None,
        selected=False,
        retained=False,
    )
    assert classify(row, True) == "sampling"
    stage["observability"]["events"] = 2
    assert classify(row, True) == "periodogram"
    stage["matched_power"] = 3.0
    assert classify(row, True) == "local_maximum"
    stage["local_rank"] = 80
    assert classify(row, True) == "peak_extraction"
    stage["peak_rank"] = 2
    assert classify(row, True) == "association"
    row["representative"] = True
    assert classify(row, True) == "unscored"
    row["rank"] = 2
    assert classify(row, True) == "group_budget"
    row["retained"] = True
    assert classify(row, True) == "selection_budget"
    row["selected"] = True
    assert classify(row, True) == "ranking"
    row["rank"] = 1
    assert classify(row, False) == "threshold"
    assert classify(row, True) == "recovered"


def test_disjoint_validation_and_profiles() -> None:
    def targets(v: int) -> set[tuple[str, str]]:
        return {
            (r["mission"], r["catalog_id"])
            for r in json.loads((ROOT / f"v{v}" / "products.json").read_text())
        }

    assert len(targets(6)) == 2 and all(
        targets(6).isdisjoint(targets(v)) for v in range(1, 6)
    )
    controls = [
        dict(
            seed=i,
            mission="TESS",
            kind="block" if i % 2 else "correlated",
            maximum=float(i),
            spec={"version": "test"},
            seconds=1.0,
            split="calibration" if i < 4 else "validation",
        )
        for i in range(6)
    ]
    stage = dict(
        observability=dict(events=4, duration_snr=6.0),
        matched_power=5.0,
        local_rank=1,
        peak_rank=1,
    )
    injection: Row = dict(
        controls[-1],
        seed=10,
        rank=1,
        representative=True,
        selected=True,
        retained=True,
        stages=[stage],
        budget=dict(selected=1),
        truth=dict(duration_hours=8.0, depth_percent=0.01),
    )
    profile, report, outcomes = summarize(controls, [injection], 0.2)
    assert profile.seeds == (0, 1, 2, 3)
    assert report["held_out"]["all"]["count"] == 2
    assert outcomes[0]["outcome"] == "recovered"
    assert report["completeness"]["significance"]["5-7"]["count"] == 1
    with pytest.raises(ValueError):
        summarize(controls, [dict(injection, seed=5)], 0.2)
    with pytest.raises(InvalidInput):
        summarize(controls, [dict(injection, spec={})], 0.2)
