"""Only matched control observations supply benchmark noise denominators."""

import json
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.noise_aware import (
    Assessment,
    Response,
    Trial,
    assess,
    frontier,
    response,
)
from benchmarks.recovery import ROOT
from heimdall.core import LightCurve, Mission, Target
from heimdall.engine import Detrender, NumericalCurve
from heimdall.worker import Product


def test_fresh_sample() -> None:
    prior = {
        (item["mission"], item["catalog_id"])
        for version in ("v1", "v2")
        for item in json.loads((ROOT / version / "products.json").read_text())
    }
    fresh = json.loads((ROOT / "v3/products.json").read_text())
    assert {item["mission"] for item in fresh} == set(Mission)
    for item in fresh:
        target = Target(Mission(item["mission"]), item["catalog_id"])
        assert (target.mission, target.catalog_id) not in prior
        sector = item["sector_or_quarter"] if target.mission == Mission.TESS else None
        assert Product(target, item["filename"], sector).url.endswith(item["filename"])
        assert len(bytes.fromhex(item["sha256"])) == 32


def test_repeated_recovery_and_missing_noise() -> None:
    t = np.arange(1001) / 100
    y = NumericalCurve(LightCurve(tuple(t.tolist()), (1.0,) * len(t)))
    profile = Trial(2.0, 100, 3, 0.5).profile(t)
    assert np.count_nonzero(np.diff(profile > 0)) == 6
    dipped = y.with_fluxes(tuple((1 - profile).tolist()))
    stage = Detrender(0.5)
    original, injected = stage(y), stage(dipped)
    out = response(original, injected, profile, 50.0, 20.0)
    assert out.retention == pytest.approx(1.0)
    assert out.ordinary_ratio == pytest.approx(2.0)
    assert out.robust_ratio == pytest.approx(5.0)
    assert out.artifact == 0.0
    empty = response(original, injected, profile, 0.0, None)
    assert assess(0.5, [empty], 20, 0.0, 0.0).rejected == ("unsupported",)
    skipped = Detrender(0.001)(dipped)
    assert response(original, skipped, profile, 50.0, 20.0).retention is None
    with pytest.raises(ValueError):
        response(original, injected, np.zeros_like(profile), 50.0, 20.0)


def test_constrained_pareto() -> None:
    good = Response(1.0, 1.0, 0.01, 2.0, 5.0)
    results = [good] * 8
    a = assess(0.5, results, 20, 0.0, 0.0)
    assert not a.rejected
    dominated = assess(1.0, [replace(good, ordinary_ratio=1.0)] * 8, 20, 0.0, 0.0)
    alternative = assess(
        2.0, [replace(good, ordinary_ratio=3.0, robust_ratio=4.0)] * 8, 20, 0.0, 0.0
    )
    rejected = assess(
        3.0, [replace(good, retention=0.5, ordinary_ratio=100.0)] * 8, 4, 51.0, 0.1
    )
    assert set(rejected.rejected) == {
        "depth",
        "lower_tail",
        "support",
        "bias",
        "unreliable",
    }
    assert frontier([rejected]) == []
    assert frontier([a, rejected, dominated, alternative]) == [0.5, 2.0]
    assert frontier([a, Assessment(4.0, (), a.objectives)]) == [0.5, 4.0]
