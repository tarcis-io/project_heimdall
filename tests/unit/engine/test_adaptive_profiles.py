"""Conservation, signed depth, robust weighting, missing support and reproducibility."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.physical_injections import inputs
from benchmarks.posterior import FAST
from heimdall.core import (
    AdaptiveEvent,
    AdaptiveProfileConfig,
    EventWeighting,
    ExposureMode,
    InvalidInput,
    LightCurve,
    ProfileBaseline,
    ProfileState,
    ProfileWindow,
    TransitProfile,
)
from heimdall.engine import (
    NumericalCurve,
    adaptive_profile,
    assess_transit,
    characterize_transit,
    profile_transit,
    refine_ephemeris,
)
from heimdall.engine.profiles.adaptive import warnings
from heimdall.engine.profiles.estimators import (
    Array,
    event_weights,
    local_baseline,
    overlap_weights,
    window_limit,
)
from heimdall.engine.profiles.uncertainty import depth_intervals, residual_draws

CFG = AdaptiveProfileConfig(draws=64)


@pytest.fixture(scope="module")
def pair() -> tuple[NumericalCurve, TransitProfile]:
    c, b, t, cfg = inputs(16)
    s = characterize_transit(assess_transit(c, b, t.duration_hours, cfg, FAST))
    return c, profile_transit(c, s, timing=refine_ephemeris(c, s))


def test_adaptive_recovery(pair: tuple[NumericalCurve, TransitProfile]) -> None:
    c, p = pair
    assert p.primary.depth.deficit_ppm is None
    q = adaptive_profile(c, p, CFG)
    assert q == adaptive_profile(c, p, CFG)
    assert (
        q.reference is p and q.depth_ppm and q.depth_ppm > 0 and len(q.intervals) == 12
    )
    assert sum(e.weight or 0 for e in q.events) == pytest.approx(1.0)
    assert q.measurement_covariance
    cov = np.array(q.measurement_covariance, float)
    assert np.nanmax(np.triu(cov, 1)) > 0
    np.testing.assert_allclose(cov, cov.T, equal_nan=True)
    assert q.effective_events == pytest.approx(6)
    assert not adaptive_profile(
        c, p, replace(CFG, window=ProfileWindow.FIXED)
    ).intervals
    flat = adaptive_profile(
        c.with_fluxes((1.0,) * len(c.times)),
        p,
        replace(CFG, baseline=ProfileBaseline.CONSTANT),
    )
    assert flat.depth_ppm == 0 and flat.sem_ppm is None and not flat.intervals
    assert "missing_scatter" in flat.flags
    for mode in EventWeighting:
        alternative = adaptive_profile(
            c,
            p,
            replace(
                CFG,
                aggregation=mode,
                window=ProfileWindow.CADENCE,
                exposure=ExposureMode.CENTER,
            ),
        )
        assert alternative.depth_ppm is not None


def test_support(pair: tuple[NumericalCurve, TransitProfile]) -> None:
    c, p = pair
    for bad in (dict(draws=1), dict(masks=((2.0, 1.0),))):
        with pytest.raises(InvalidInput):
            replace(CFG, **bad)
    bare = NumericalCurve(LightCurve(tuple(c.times), tuple(c.fluxes)))
    assert adaptive_profile(bare, p, CFG).measurement_covariance is None
    masked = adaptive_profile(
        c, p, replace(CFG, masks=((float(c.times[0]), float(c.times[-1])),))
    )
    assert masked.state == ProfileState.UNAVAILABLE and not masked.intervals
    assert masked.events[0].exclusion == "gap_or_mask"
    assert (
        adaptive_profile(c.with_fluxes((-1.0,) * len(c.times)), p, CFG)
        .events[0]
        .exclusion
        == "invalid_baseline"
    )
    one = NumericalCurve(LightCurve((1.0,), (1.0,)))
    with pytest.raises(InvalidInput):
        adaptive_profile(one, p, CFG)
    gap = NumericalCurve(LightCurve((1.0, 2.0), (1.0, 1.0)))
    assert adaptive_profile(gap, p, CFG).events[0].exclusion == "window_support"
    # Leave the shoulders populated but remove the central exposures.
    mask = np.ones(len(c.times), bool)
    for event in p.primary.events:
        mask &= abs(c.times - event.center_bjd_tdb) > p.primary.duration_hours / 48
    hole = NumericalCurve(LightCurve(tuple(c.times[mask]), tuple(c.fluxes[mask])))
    assert (
        adaptive_profile(hole, p, replace(CFG, gap_factor=10)).events[0].exclusion
        == "missing_center"
    )


def test_overlap_and_windows() -> None:
    x = np.array([0.0])
    h = np.array([0.5])
    edges = np.array([-0.5, -0.25, 0.25, 0.5])
    np.testing.assert_allclose(
        overlap_weights(x, h, edges, ExposureMode.OVERLAP)[:, 0], [0.25, 0.5, 0.25]
    )
    assert window_limit(x, h, 0.1, CFG) == 1.5
    assert window_limit(x, h, 1.0, replace(CFG, window=ProfileWindow.CADENCE)) == 4.0
    assert window_limit(x, h, 1.0, replace(CFG, window=ProfileWindow.FIXED)) == 1.5


def test_aggregation() -> None:
    data = np.array([[0.0, 1.0, 2.0, 100.0]])
    precision = np.array([[1.0, 1.0, 1.0, 1000.0]])
    estimates = {
        m: float(np.sum(data * event_weights(data, precision, m)))
        for m in EventWeighting
    }
    assert estimates[EventWeighting.MEDIAN] == 1.5
    assert estimates[EventWeighting.HUBER] < 4
    assert estimates[EventWeighting.CAPPED] == pytest.approx(40.6)
    x = np.arange(-6.0, 7.0)
    y = 2.0 + 0.1 * x
    y[1] += 10
    assert abs(local_baseline(x, y[None, :], ProfileBaseline.ROBUST)[0, 0] - 2) < 0.1


def test_student_and_block_failure() -> None:
    values = np.arange(6.0)

    def negative(x: Array, y: Array, mode: ProfileBaseline) -> Array:
        return -np.ones((len(y), 2))

    x = np.arange(-2.0, 3.0)
    bad = residual_draws(
        x,
        np.ones(5),
        x != 0,
        x == 0,
        np.ones(1),
        np.array([1.0, 0.0]),
        negative,
        CFG,
        0,
    )
    assert np.isnan(bad).all()
    sem, intervals = depth_intervals(
        values, np.ones(6), np.tile(bad[:, None], (1, 6)), event_weights, CFG
    )
    assert sem and len(intervals) == 6
    student = next(i for i in intervals if i.method == "student" and i.level == 0.95)
    assert (student.high_ppm - 2.5) / sem == pytest.approx(2.5705818356)
    e = AdaptiveEvent(0, None, baseline_shift_ppm=5, omission_shift_ppm=3)
    assert set(warnings((e,), 1.0, 3)) == {
        "baseline_sensitive",
        "influential_event",
        "timing_sensitive",
    }


def test_timing_abstention_and_trend(
    pair: tuple[NumericalCurve, TransitProfile],
) -> None:
    from heimdall.core import AnalysisConfig, TrendEstimate

    c, p = pair
    trend = TrendEstimate(
        AnalysisConfig("unit", "1"), (1.0,) * len(c.times), (), (), ()
    )
    with pytest.raises(InvalidInput):
        adaptive_profile(c.remove_trend(trend), p)
    shifted = replace(p.primary, events=p.primary.events[:1])
    q = adaptive_profile(c, replace(p, refined=shifted), CFG)
    assert q.depth_ppm is not None and q.timing_shift_ppm is None
