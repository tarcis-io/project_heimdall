"""Exercise benchmark metadata and synthetic controls without archive access."""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.recovery import cases, score, strategies
from benchmarks.sensitivity import probes
from heimdall.core import (
    Cadence,
    DataProvenance,
    FluxColumn,
    LightCurve,
    Mission,
    RawObservation,
    Target,
)
from heimdall.engine import NumericalCurve, preprocess
from heimdall.worker import Product

ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "v1"


def test_manifest() -> None:
    targets: set[Target] = set()
    splits: dict[str, set[Mission]] = {"development": set(), "evaluation": set()}
    for item in json.loads((ROOT / "products.json").read_text()):
        target = Target(Mission(item["mission"]), item["catalog_id"])
        assert target not in targets
        targets.add(target)
        splits[item["split"]].add(target.mission)
        sector = item["sector_or_quarter"] if target.mission == Mission.TESS else None
        assert Product(target, item["filename"], sector).url.endswith(item["filename"])
        assert len(bytes.fromhex(item["sha256"])) == 32
        assert 0 < item["expected"]["retained"] <= item["expected"]["rows"]
    assert all(missions == set(Mission) for missions in splits.values())


def test_synthetic_controls() -> None:
    for item in json.loads((ROOT / "controls.json").read_text()):
        cadence = item["cadence_seconds"]
        rows = tuple(
            Cadence(2457000 + n * cadence / 86400, f, None, q)
            for n, f, q in zip(
                item["cadence_numbers"], item["flux"], item["quality"], strict=True
            )
        )
        raw = RawObservation(
            Target(Mission(item["mission"]), "synthetic"),
            DataProvenance(item["name"], "v1"),
            1,
            1,
            "fixture",
            FluxColumn.SAP,
            cadence,
            cadence,
            rows,
        )
        result = preprocess(raw)
        assert [list(segment.indices) for segment in result.segments] == item[
            "expected_segments"
        ]


def test_blind_score_and_edges() -> None:
    t = np.arange(101) / 100
    curve = NumericalCurve(LightCurve(tuple(t.tolist()), (1.0,) * len(t)))
    for stage in strategies().values():
        assert not stage.transit_windows
        metrics = score(stage, curve, np.where(abs(t - 0.5) < 0.03, 0.003, 0.0))
        assert metrics["retention"] == pytest.approx(1.0)
        assert metrics["area"] == pytest.approx(1.0)
        assert metrics["duration"] == 1
        assert metrics["timing_minutes"] == 0
        assert metrics["outside_dip_ppm"] == metrics["control_bias_ppm"] == 0
    edge = score(strategies()["central"], curve, np.where(t < 0.03, 0.003, 0.0))
    assert edge["unsupported"] == 1
    assert edge["retention"] is edge["area"] is edge["duration"] is None


def test_injection_grid() -> None:
    full = set(cases(True))
    compact = list(cases(False))
    assert len(compact) == 7 and len(full) == 420 and set(compact) <= full
    times = np.arange(501) / 100
    for case in compact:
        curve, profile, center = case.prepare(times, np.ones_like(times))
        assert center == times[round(500 * case.fraction)]
        assert profile.max() == pytest.approx(case.ppm / 1e6)
        assert len(profile) == len(curve.times)
        assert np.all(profile[abs(curve.times - center) > case.hours / 48] == 0)
        assert bool(np.any((profile > 0) & (profile < profile.max()))) == (
            case.shape == "trapezoid"
        )


def test_independent_validation_manifest() -> None:
    known = {
        (r["mission"], r["catalog_id"])
        for r in json.loads((ROOT / "products.json").read_text())
    }
    sample = json.loads((ROOT.parent / "v2/products.json").read_text())
    assert {item["mission"] for item in sample} == set(Mission)
    for item in sample:
        assert item["split"] == "validation"
        assert (item["mission"], item["catalog_id"]) not in known
        assert len(bytes.fromhex(item["sha256"])) == 32
        target = Target(Mission(item["mission"]), item["catalog_id"])
        sector = item["sector_or_quarter"] if target.mission == Mission.TESS else None
        assert Product(target, item["filename"], sector).url.endswith(item["filename"])


def test_controlled_sweep() -> None:
    t = np.arange(1001) / 100
    y = 1 + 0.02 * np.sin(t)
    sweep = list(probes(t, y))
    assert len(sweep) == 36
    assert sweep == list(probes(t, y))
    assert {case.axis for case in sweep} == {
        "duration",
        "depth",
        "start",
        "end",
        "between",
        "maximum",
        "minimum",
        "rising",
        "falling",
    }
    for case in sweep:
        curve, profile = case.prepare(t, y)
        assert profile.max() == pytest.approx(case.ppm / 1e6)
        assert np.any(profile == 0)
        if case.axis == "duration":
            assert case.ppm == 1000 and case.center == 5
        if case.axis == "between":
            assert case.center not in curve.times
        if case.axis == "depth":
            assert case.shape == "box" and case.center == 5
