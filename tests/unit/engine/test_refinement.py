"""Coverage, masking, finite budgets and isolation of competing candidates."""

from dataclasses import replace

import numpy as np
import pytest

from heimdall.core import (
    Baseline,
    BLSConfig,
    CandidateHandoff,
    DetectionPeak,
    FitStatus,
    InvalidInput,
    LightCurve,
    RefinementConfig,
    RefinementQuality,
    Reliability,
    Stability,
    TransitCandidate,
)
from heimdall.engine import (
    BLSDetector,
    BoxRefiner,
    Detrender,
    DurationFamily,
    NumericalCurve,
    RefinementContext,
    evaluate_detrending,
    predict_windows,
    rank_scales,
    reconstructed_curve,
    refine_candidates,
    refine_path,
)
from heimdall.engine.refinement.baseline import reconstruct
from heimdall.engine.refinement.reliability import assess, diagnose, stability
from heimdall.engine.refinement.validation import (
    event_diagnostics,
    subset,
    uncertainty,
    validate,
)

SETTINGS = RefinementConfig()
PEAK = DetectionPeak(
    0, TransitCandidate(2.0, 2457001.0, 0.01), 3.0, 0.001, 10.0, 5, 60, None
)


def example(error: float | None = 0.001) -> NumericalCurve:
    t = np.arange(960) / 96
    y = (1 + 0.001 * t) * np.where(abs(t % 2 - 1) <= 0.0625, 0.99, 1.0)
    return NumericalCurve(
        LightCurve(
            tuple(2457000 + t), tuple(y), None if error is None else (error,) * len(y)
        )
    )


def context() -> RefinementContext:
    c = example()
    evaluation = evaluate_detrending(
        c, (Detrender(1.0),), families=(DurationFamily(1, 6, (1.0,)),)
    )
    result = rank_scales(evaluation, BLSDetector(BLSConfig(grid_size=1001)))
    return RefinementContext(c, CandidateHandoff(result))


def test_window_validation_and_gaps() -> None:
    c = example()
    with pytest.raises(InvalidInput):
        RefinementConfig(masks=(1.0, 1.0))
    with pytest.raises(InvalidInput):
        RefinementConfig(iterations=11)
    with pytest.raises(InvalidInput):
        predict_windows(c, PEAK.candidate, 100.0, 1.0, SETTINGS)
    keep = abs(c.times - 2457003) > 0.4
    gap = NumericalCurve(LightCurve(tuple(c.times[keep]), tuple(c.fluxes[keep])))
    windows = predict_windows(gap, PEAK.candidate, 3.0, 1.5, SETTINGS)
    assert len(windows) == 5 and windows[1].reason == "gap_or_edge"
    assert windows[0].coverage == 1
    near = replace(PEAK.candidate, epoch_bjd_tdb=2457002.5)
    assert predict_windows(gap, near, 3.0, 2.0, SETTINGS)[1].reason == "side_support"
    sparse = abs(c.times - 2457001) > 0.04
    partial = NumericalCurve(
        LightCurve(tuple(c.times[sparse]), tuple(c.fluxes[sparse]))
    )
    assert (
        predict_windows(
            partial, PEAK.candidate, 3.0, 1.5, replace(SETTINGS, max_gap_days=0.2)
        )[0].reason
        == "partial"
    )
    local = reconstruct(gap, windows, Baseline.LINEAR)
    assert 1 not in local.cycles and np.allclose(local.flux[~local.masked], 1.0)
    assert local.windows[0].slope_per_day == pytest.approx(0.001)


def test_masks_and_uncertainties() -> None:
    c = example()
    windows = predict_windows(c, PEAK.candidate, 3.0, 1.5, SETTINGS)
    local = reconstruct(c, windows, Baseline.LINEAR)
    assert local.errors is not None
    expected = 1 + 0.001 * (c.times[local.indices] - 2457000)
    np.testing.assert_allclose(local.errors, 0.001 / expected)
    distorted = c.fluxes.copy()
    distorted[local.indices[local.masked]] *= 0.5
    other = reconstruct(c.with_fluxes(tuple(distorted)), windows, Baseline.LINEAR)
    assert local.windows == other.windows
    path = refine_path(example(None), PEAK, SETTINGS, 1.5, Baseline.LINEAR)
    assert path.status == FitStatus.CONVERGED and path.final
    assert path.final.candidate.fractional_depth == pytest.approx(0.01)
    assert len(path.final.noise.event_depths) == 5


def test_failures() -> None:
    c = example()
    with pytest.raises(InvalidInput):
        refine_path(Detrender(1)(c), PEAK, SETTINGS, 1.0, Baseline.LINEAR)
    for original, config, status in (
        (c, replace(SETTINGS, max_windows=3), FitStatus.TOO_MANY),
        (c, replace(SETTINGS, min_events=6), FitStatus.SUPPORT),
        (c.with_fluxes((-1.0,) * 960), SETTINGS, FitStatus.INVALID),
        (c.with_fluxes((1.0,) * 960), SETTINGS, FitStatus.NO_DIP),
        (example(1e-200), SETTINGS, FitStatus.NUMERICAL),
    ):
        path = refine_path(original, PEAK, config, 1.0, Baseline.CONSTANT)
        assert path.status == status and path.final is None


def test_independence_and_context() -> None:
    ctx = context()
    before = ctx.original.fluxes.copy()
    with pytest.raises(InvalidInput):
        RefinementContext(Detrender(1)(ctx.original), ctx.handoff)
    with pytest.raises(InvalidInput):
        RefinementContext(NumericalCurve(LightCurve((1.0,), (1.0,))), ctx.handoff)
    with pytest.raises(InvalidInput):
        RefinementContext(
            NumericalCurve(LightCurve(tuple(ctx.original.times + 1), tuple(before))),
            ctx.handoff,
        )
    refiner = BoxRefiner(replace(SETTINGS, max_candidates=2))
    result = refine_candidates(ctx, refiner)
    assert result == refine_candidates(ctx, refiner)
    assert len(result.candidates) == 2 and result.handoff is ctx.handoff
    first = result.candidates[0]
    assert first.initial is ctx.handoff.selected[0].members[0].peak
    assert first.changes and first.changes.depth_ppm == pytest.approx(
        first.depth_change_ppm
    )
    assert (
        len(first.paths) == 6
        and first.mask_depth_span_ppm is not None
        and first.baseline_depth_span_ppm is not None
    )
    reverse = replace(
        ctx.handoff.search, groups=tuple(reversed(ctx.handoff.selected[:2]))
    )
    assert refine_candidates(
        replace(ctx, handoff=CandidateHandoff(reverse)), refiner
    ).candidates == (result.candidates[1], first)
    failed = refine_candidates(
        ctx, BoxRefiner(replace(SETTINGS, max_candidates=1, min_events=500))
    ).candidates[0]
    assert (
        failed.changes is None
        and failed.depth_change_ppm is None
        and failed.mask_depth_span_ppm is None
    )
    assert np.array_equal(before, ctx.original.fluxes) and not ctx.original.detrending


def test_sparse_grid_requires_repeated_events() -> None:
    # Contacts land exactly halfway between cadences. Narrower trials sample
    # no dip and must not be promoted on the strength of a single point.
    t = np.arange(0.0625, 6, 0.125)
    flux = np.where(abs(t % 2 - 1) <= 0.0625, 0.99, 1.0)
    curve = NumericalCurve(LightCurve(tuple(t + 2457000), tuple(flux)))
    path = refine_path(
        curve,
        PEAK,
        replace(SETTINGS, radius_durations=4, min_side=2),
        1.0,
        Baseline.CONSTANT,
    )
    assert path.final and len(path.final.noise.event_depths) == 3
    assert path.final.noise.inside == 6


def test_single_event_does_not_establish_repeatability() -> None:
    curve = example()
    # A single defect can drive a positive box even when all five cycles
    # are sampled. The result must expose the individual event evidence.
    y = np.where(abs(curve.times - 2457005) < 0.06, 0.98, 1.0)
    path = refine_path(
        curve.with_fluxes(tuple(y)), PEAK, SETTINGS, 1.5, Baseline.LINEAR
    )
    assert path.final
    noise = path.final.noise
    assert sum(d > 1e-6 for d in noise.event_depths) == 1
    assert noise.sideband_bins >= 5 and noise.duration_precision_ppm == pytest.approx(
        0.0
    )
    assert noise.event_scatter_ppm > 1000


def test_replay_preserves_unprocessed_rows_and_masks() -> None:
    curve = example()
    path = refine_path(curve, PEAK, SETTINGS, 1.5, Baseline.LINEAR)
    replay = reconstructed_curve(curve, path)
    (trend,) = replay.detrending
    assert trend.masked_indices and trend.skipped_indices
    skipped = list(trend.skipped_indices)
    assert np.array_equal(curve.fluxes[skipped], replay.fluxes[skipped])
    assert replay.uncertainties is not None and curve.uncertainties is not None
    np.testing.assert_allclose(replay.uncertainties, curve.uncertainties / trend.trend)
    assert replay.fluxes[96] == pytest.approx(0.99)
    with pytest.raises(InvalidInput):
        reconstructed_curve(replay, path)
    failed = refine_path(
        curve, PEAK, replace(SETTINGS, min_side=200), 1.5, Baseline.CONSTANT
    )
    assert len(reconstructed_curve(curve, failed).detrending[0].skipped_indices) == len(
        curve.times
    )


def test_conditional_validation_and_support() -> None:
    curve = example()

    def quality(
        c: NumericalCurve, settings: RefinementConfig = SETTINGS
    ) -> RefinementQuality:
        paths = tuple(
            refine_path(c, PEAK, settings, 1.5, b) for b in settings.baselines
        )
        return diagnose(c, PEAK, paths, settings)

    q = quality(curve)
    assert q.reliability == Reliability.RELIABLE
    assert q.fixed and q.once and q.iterative
    assert q.fixed.depth_ppm == pytest.approx(10000)
    assert q.validation == "complete" and q.drift_durations == 0
    assert q.events[0].held_out_depth_ppm == pytest.approx(10000)
    flux = curve.fluxes.copy()
    flux[abs(curve.times - 2457001) <= 0.0625] *= 0.98
    changed = quality(curve.with_fluxes(tuple(flux)))
    assert q.events[0].training_depth_ppm == changed.events[0].training_depth_ppm
    assert q.events[0].held_out_depth_ppm != changed.events[0].held_out_depth_ppm
    assert (
        quality(example(None), replace(SETTINGS, validation_limit=0)).validation
        == "budget"
    )
    assert (
        quality(curve, replace(SETTINGS, min_events=5)).validation == "too_few_events"
    )
    assert quality(curve, replace(SETTINGS, max_windows=1)).support == ()
    insufficient = quality(curve, replace(SETTINGS, min_side=25))
    assert insufficient.reliability == Reliability.UNSUPPORTED
    assert all(w.expanded_usable for w in insufficient.support)
    assert not insufficient.iterative
    with pytest.raises(InvalidInput):
        replace(SETTINGS, validation_limit=65)
    single = np.where(abs(curve.times - 2457005) < 0.06, 0.98, 1.0)
    defect = quality(curve.with_fluxes(tuple(single)))
    assert defect.validation == "incomplete" and "dominant_event" in defect.reasons
    assert defect.reliability == Reliability.UNSTABLE
    flat = quality(curve.with_fluxes((1.0,) * 960))
    assert flat.fixed and flat.fixed.depth_ppm == 0 and flat.once is None


def test_stability_classification() -> None:
    path = refine_path(example(), PEAK, SETTINGS, 1.5, Baseline.LINEAR)
    step = path.steps[0]
    assert step.fit
    limit = replace(path, status=FitStatus.LIMIT, steps=(step,))
    assert stability(limit, SETTINGS) == Stability.LIMIT
    moved = replace(step, fit=replace(step.fit, duration_hours=3.6))
    assert stability(replace(limit, steps=(moved,)), SETTINGS) == Stability.BOUNDARY
    reverse = replace(step, duration_hours=3.6)
    assert (
        stability(replace(limit, steps=(moved, reverse)), SETTINGS)
        == Stability.OSCILLATING
    )
    assert stability(replace(limit, steps=(step, step)), SETTINGS) == Stability.PLATEAU
    assert (
        stability(
            replace(limit, steps=(step, replace(step, windows=step.windows[1:]))),
            SETTINGS,
        )
        == Stability.CHANGED
    )


def test_sparse_validation_and_missing_events() -> None:
    curve = example()
    path = refine_path(curve, PEAK, SETTINGS, 1.5, Baseline.LINEAR)
    first = path.steps[0]
    assert first.fit
    data = reconstruct(curve, first.windows, path.baseline)
    # Simulate a held event with only sideband observations. Its prediction
    # cannot be scored even though every training fold has repeated dips.
    sparse = subset(data, (data.cycles != 0) | ~data.masked)
    status, held = validate(curve, sparse, path, SETTINGS)
    assert status == "incomplete" and set(held) == {1, 2, 3, 4}
    # Probe a shifted box that loses all samples in one window and one
    # anchor in another. Never extrapolate an event uncertainty.
    shifted = replace(
        first.fit, candidate=TransitCandidate(2.26, 2457001.0 - 0.52, 0.01)
    )
    surviving, _ = event_diagnostics(curve, path, shifted, held)
    assert [e.cycle for e in surviving] == [2]
    events, rms = event_diagnostics(curve, path, first.fit, held)
    events = events[1:]
    errors = uncertainty(first.fit, events, (path,))
    assert assess(Stability.CONVERGED, 0, status, events, rms, errors, (), 5) == (
        Reliability.INDETERMINATE,
        ("missing_event",),
    )
    constant = refine_path(curve, PEAK, SETTINGS, 1.5, Baseline.CONSTANT)
    q = diagnose(curve, PEAK, (constant,), SETTINGS)
    assert len(q.events) == 5 and q.uncertainty and q.uncertainty.baseline_ppm > 0
