"""Safeguards and independent checks of the opt-in weak search."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.weak_data import sample
from heimdall.core import (
    InvalidInput,
    LightCurve,
    TransitCandidate,
    WeakCalibration,
    WeakSearchConfig,
)
from heimdall.engine import (
    NumericalCurve,
    innovations,
    local_depth,
    screen_weak,
    search_weak,
)
from heimdall.engine.weak import _scan


def test_config() -> None:
    with pytest.raises(InvalidInput):
        WeakSearchConfig(rounds=0)
    with pytest.raises(InvalidInput):
        WeakCalibration(WeakSearchConfig(), (float("nan"),))
    cal = WeakCalibration(WeakSearchConfig(), (1.0, 2.0, 3.0))
    assert cal.tail(2.0) == 0.75
    assert cal.tail(100.0, True) == 1.0


def test_unavailable() -> None:
    t = tuple(float(i) for i in range(20))
    curve = NumericalCurve(LightCurve(t, (1.0,) * 20))
    with pytest.raises(InvalidInput):
        innovations(curve, 0.0)
    with pytest.raises(InvalidInput):
        innovations(curve.with_fluxes((-1.0,) * 20), 60.0)
    x = innovations(curve, 60.0)
    assert x.rho == 0
    c = TransitCandidate(20.0, 0.0, 0.001)
    with pytest.raises(InvalidInput):
        local_depth(x, (c, 0.0))
    assert local_depth(x, (c, 2.0)) is None
    assert local_depth(x, (replace(c, period_days=3.0), 2.0)) is None


def test_depth() -> None:
    s = sample(("secondary", 3))
    x = innovations(s.curve, s.seconds)
    assert x.rho > 0 and innovations(s.curve, s.seconds, False).rho == 0
    r = s.refs[0]
    box = TransitCandidate(r.period_days, r.epoch_bjd_tdb, 0.001)
    signal = (box, r.duration_hours)
    assert local_depth(x, signal, (signal, signal)) is None
    assert local_depth(x, signal, (signal,)) is None
    fit = local_depth(x, signal, bootstrap=200)
    assert fit and fit.depth > 0 and fit.interval[0] < fit.depth < fit.interval[1]
    assert fit.events >= 3


def test_controls() -> None:
    s = sample(("secondary", 3))
    cfg = WeakSearchConfig()
    cal = WeakCalibration(cfg, (0.0,) * 120, (0.0,) * 120)
    original = s.curve.fluxes.copy()
    raw = search_weak(s.curve, s.seconds)
    assert not raw.review and raw.models and raw.maximum >= cfg.strong_score
    assert {p.branch for p in raw.peaks} >= {"mask", "model"}
    with pytest.raises(InvalidInput):
        screen_weak(raw, replace(cal, settings=replace(cfg, rounds=1)))
    p = raw.models[0]
    duplicate = replace(raw, peaks=(p, p))
    assert [a.reason for a in screen_weak(duplicate, cal).peaks] == ["review", "alias"]
    limited = replace(cfg, rounds=1)
    other = replace(p, candidate=replace(p.candidate, period_days=1.36))
    assert (
        len(
            screen_weak(
                replace(raw, settings=limited, peaks=(p, other)),
                replace(cal, settings=limited),
            ).review
        )
        == 1
    )
    x = innovations(s.curve, s.seconds)
    assert not _scan(x, [replace(p, hours=200.0)], cfg, True)
    assert np.array_equal(s.curve.fluxes, original)


def test_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    s = sample(("secondary", 3))
    raw = search_weak(s.curve, s.seconds)
    p = raw.models[0]
    unstable = replace(p, fit=replace(p.fit, depth=0.19))
    monkeypatch.setattr("heimdall.engine.weak._scan", lambda *_: [unstable])
    assert not search_weak(s.curve, s.seconds).models


def test_null_and_multi_round() -> None:
    cfg = WeakSearchConfig()
    cal = WeakCalibration(cfg, (6.0,) * 120, (6.0,) * 120)
    for job in (("noise", 0), ("four", 1), ("four", 3), ("tertiary", 6)):
        s = sample(job)
        r = search_weak(s.curve, s.seconds, cfg, cal)
        assert len(r.review) <= cfg.rounds
        assert len(r.models) < cfg.rounds
    # On a short span the independent-seed spacing exhausts the period grid.
    short = NumericalCurve(
        LightCurve(
            tuple(i * 0.0001 for i in range(20)),
            tuple(1 + i * 0.00001 for i in range(20)),
        )
    )
    assert not search_weak(short, 8.0).peaks
