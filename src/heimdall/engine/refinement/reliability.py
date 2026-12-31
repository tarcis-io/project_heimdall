"""Explain fit behavior without changing the blind search or choosing a better path."""

from dataclasses import replace
from math import isclose

import numpy as np

from heimdall.core import (
    DepthUncertainty,
    DetectionPeak,
    EventDiagnostic,
    FitStatus,
    FitStep,
    RefinedBox,
    RefinementConfig,
    RefinementPath,
    RefinementQuality,
    Reliability,
    Stability,
    StageMeasurement,
    TransitWindow,
    WindowSupport,
)

from ..arrays import NumericalCurve
from .baseline import reconstruct
from .validation import event_diagnostics, fixed_measurement, uncertainty, validate
from .windows import predict_windows


def support(
    curve: NumericalCurve, path: RefinementPath, settings: RefinementConfig
) -> tuple[WindowSupport, ...]:
    step = path.steps[-1]
    if not step.windows:
        return ()
    wider = replace(settings, radius_durations=settings.radius_durations * 1.5)
    expanded = predict_windows(
        curve, step.prediction, step.duration_hours, path.mask, wider
    )

    def classify(w: TransitWindow) -> str:
        sides = min(w.mask_start - w.start, w.stop - w.mask_stop)
        if w.reason == "side_support" and sides == 0:
            return (
                "one_sided"
                if w.mask_start > w.start or w.stop > w.mask_stop
                else "no_sides"
            )
        return w.reason or (
            "limited" if sides == settings.min_side or w.coverage < 0.8 else "full"
        )

    return tuple(
        WindowSupport(
            w.cycle,
            w.mask_start - w.start,
            w.stop - w.mask_stop,
            w.coverage,
            classify(w),
            x.mask_start - x.start,
            x.stop - x.mask_stop,
            x.reason is None,
        )
        for w, x in zip(step.windows, expanded, strict=True)
    )


def stability(path: RefinementPath, settings: RefinementConfig) -> Stability:
    cycles = {tuple(w.cycle for w in s.windows if w.reason is None) for s in path.steps}
    if len(cycles) > 1:
        return Stability.CHANGED
    if path.status == FitStatus.CONVERGED:
        return Stability.CONVERGED
    last = path.steps[-1]
    fit = last.fit
    assert fit
    if len(path.steps) >= 2:
        prev = path.steps[-2]
        assert prev.fit

        # A sign reversal in the last two updates flags possible oscillation.
        def update(step: FitStep) -> tuple[float, float, float]:
            assert step.fit
            c = step.fit.candidate
            return (
                c.period_days - step.prediction.period_days,
                c.epoch_bjd_tdb - step.prediction.epoch_bjd_tdb,
                step.fit.duration_hours - step.duration_hours,
            )

        if any(a * b < 0 for a, b in zip(update(last), update(prev), strict=True)):
            return Stability.OSCILLATING
        if (
            isclose(fit.snr, prev.fit.snr, rel_tol=0.005)
            and (last.relative_change or 0) <= 2 * settings.tolerance
        ):
            return Stability.PLATEAU
    if (fit.candidate.period_days, fit.candidate.epoch_bjd_tdb, fit.duration_hours) != (
        last.prediction.period_days,
        last.prediction.epoch_bjd_tdb,
        last.duration_hours,
    ):
        return Stability.BOUNDARY
    return Stability.LIMIT


def assess(
    state: Stability,
    drift: float,
    validation: str,
    events: tuple[EventDiagnostic, ...],
    rms: float,
    errors: DepthUncertainty,
    windows: tuple[WindowSupport, ...],
    count: int,
) -> tuple[Reliability, tuple[str, ...]]:
    unstable = tuple(
        label
        for label, flag in (
            (state.value, state in (Stability.OSCILLATING, Stability.CHANGED)),
            ("timing_drift", drift > 0.5),
            ("dominant_event", any(e.evidence_fraction > 0.8 for e in events)),
            ("inconsistent_depths", rms > 3),
            (
                "configuration_sensitive",
                (errors.configuration_span_ppm or 0) > 3 * errors.combined_ppm,
            ),
        )
        if flag
    )
    if unstable:
        return Reliability.UNSTABLE, unstable
    measured = {e.cycle for e in events}
    if len(events) != count or any(
        w.classification in ("full", "limited")
        for w in windows
        if w.cycle not in measured
    ):
        return Reliability.INDETERMINATE, ("missing_event",)
    limitations = tuple(
        label
        for label, flag in (
            (state.value, state != Stability.CONVERGED),
            (validation, validation != "complete"),
            ("weak_prediction", any((e.held_out_depth_ppm or 0) <= 0 for e in events)),
            ("limited_support", any(w.classification == "limited" for w in windows)),
            ("no_noise_floor", errors.duration_noise_ppm is None),
            ("no_comparison", errors.configuration_span_ppm is None),
        )
        if flag
    )
    return (
        (Reliability.LIMITED, limitations)
        if limitations
        else (Reliability.RELIABLE, ())
    )


def stage(box: RefinedBox | None) -> StageMeasurement | None:
    return (
        None
        if box is None
        else StageMeasurement(
            box.candidate.fractional_depth * 1e6,
            box.snr,
            len(box.noise.event_depths),
            box.noise.inside,
        )
    )


def diagnose(
    curve: NumericalCurve,
    peak: DetectionPeak,
    paths: tuple[RefinementPath, ...],
    settings: RefinementConfig,
) -> RefinementQuality:
    primary = paths[0]
    first = primary.steps[0]
    windows = support(curve, primary, settings)
    blind = StageMeasurement(
        peak.candidate.fractional_depth * 1e6,
        peak.snr,
        peak.event_count,
        peak.in_transit_samples,
    )
    box = primary.final
    fixed = None
    data = reconstruct(curve, first.windows, primary.baseline)
    if (
        len(np.unique(data.cycles)) >= settings.min_events
        and primary.status != FitStatus.NUMERICAL
    ):
        fixed = fixed_measurement(curve, data, peak.candidate, peak.duration_hours)
    stages = (blind, fixed, stage(first.fit), stage(box))
    if not box:
        rating = (
            Reliability.UNSUPPORTED
            if primary.status in (FitStatus.SUPPORT, FitStatus.INVALID)
            else Reliability.INDETERMINATE
        )
        return RefinementQuality(
            *stages,
            windows,
            Stability.FAILED,
            None,
            (),
            "unavailable",
            None,
            None,
            rating,
            (primary.status.value,),
        )
    state = stability(primary, settings)
    drift = (
        max(
            abs(
                box.candidate.epoch_bjd_tdb
                - peak.candidate.epoch_bjd_tdb
                + w.cycle * (box.candidate.period_days - peak.candidate.period_days)
            )
            for w in first.windows
        )
        * 24
        / peak.duration_hours
    )
    validation, held = validate(curve, data, primary, settings)
    events, rms = event_diagnostics(curve, primary, box, held)
    errors = uncertainty(box, events, paths)
    rating, reasons = assess(
        state,
        drift,
        validation,
        events,
        rms,
        errors,
        windows,
        len(box.noise.event_depths),
    )
    return RefinementQuality(
        *stages, windows, state, drift, events, validation, errors, rms, rating, reasons
    )
