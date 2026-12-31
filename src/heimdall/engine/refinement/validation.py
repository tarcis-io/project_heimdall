"""Conditional event validation on disjoint local windows of the blind ephemeris."""

from dataclasses import replace
from math import hypot, pi, sqrt

import numpy as np

from heimdall.core import (
    Baseline,
    DepthUncertainty,
    EventDiagnostic,
    RefinedBox,
    RefinementConfig,
    RefinementPath,
    StageMeasurement,
    TransitCandidate,
)

from ..arrays import NumericalCurve
from .baseline import LocalSeries, Vector, reconstruct
from .fitting import box_weights, fit_box


def fixed_measurement(
    curve: NumericalCurve, data: LocalSeries, candidate: TransitCandidate, hours: float
) -> StageMeasurement | None:
    """Keep signed depths, including upward excursions rejected by the optimizer."""
    t = curve.times[data.indices]
    inside = (
        abs(t - (candidate.epoch_bjd_tdb + data.cycles * candidate.period_days))
        <= hours / 48
    )
    outside = ~(inside | data.masked)
    if not inside.any() or not outside.any():
        return None
    weights = box_weights(data)
    depth = float(
        np.average(data.flux[outside], weights=weights[outside])
        - np.average(data.flux[inside], weights=weights[inside])
    )
    error = sqrt(1 / weights[inside].sum() + 1 / weights[outside].sum())
    return StageMeasurement(
        depth * 1e6,
        depth / error,
        len(np.unique(data.cycles[inside])),
        int(inside.sum()),
    )


def subset(
    data: LocalSeries, keep: np.ndarray[tuple[int], np.dtype[np.bool_]]
) -> LocalSeries:
    return LocalSeries(
        (),
        data.indices[keep],
        data.flux[keep],
        None if data.errors is None else data.errors[keep],
        data.masked[keep],
        data.cycles[keep],
    )


def validate(
    curve: NumericalCurve,
    data: LocalSeries,
    path: RefinementPath,
    settings: RefinementConfig,
) -> tuple[str, dict[int, tuple[float, float]]]:
    """Refit one grid without each cycle. Never center the grid on the optimized fit."""
    cycles = np.unique(data.cycles)
    if len(cycles) <= settings.min_events:
        return "too_few_events", {}
    if len(cycles) > settings.validation_limit:
        return "budget", {}
    first = path.steps[0]
    results = {}
    for cycle in cycles:
        held = data.cycles == cycle
        trained = fit_box(
            curve,
            subset(data, ~held),
            first.prediction,
            first.duration_hours,
            0,
            settings,
        )
        if trained:
            predicted = fixed_measurement(
                curve, subset(data, held), trained.candidate, trained.duration_hours
            )
            if predicted:
                results[int(cycle)] = (
                    predicted.depth_ppm,
                    trained.candidate.fractional_depth * 1e6,
                )
    return ("complete" if len(results) == len(cycles) else "incomplete"), results


def scatter(values: Vector) -> float:
    return float(np.median(abs(values - np.median(values)))) * 1.4826 * 1e6


def event_diagnostics(
    curve: NumericalCurve,
    path: RefinementPath,
    box: RefinedBox,
    held: dict[int, tuple[float, float]],
) -> tuple[tuple[EventDiagnostic, ...], float]:
    data = reconstruct(curve, path.steps[-1].windows, path.baseline)
    t = curve.times[data.indices]
    c = box.candidate
    inside = (
        abs(t - (c.epoch_bjd_tdb + c.period_days * data.cycles))
        <= box.duration_hours / 48
    )
    weights = box_weights(data)
    total = float(weights[inside].sum())
    events = []
    # Contiguous cycles keep work linear in the number of local samples.
    for cycle, start, count in zip(
        *np.unique(data.cycles, return_index=True, return_counts=True), strict=True
    ):
        region = slice(start, start + count)
        hit = inside[region]
        side = ~(hit | data.masked[region])
        if not hit.any() or not side.any():
            continue
        flux = data.flux[region]
        w = weights[region]
        wi, wo = float(w[hit].sum()), float(w[side].sum())
        depth = (
            float(
                np.average(flux[side], weights=w[side])
                - np.average(flux[hit], weights=w[hit])
            )
            * 1e6
        )
        residual = scatter(flux[side])

        # Gaussian median SE with a robust empirical floor. Propagate each
        # independent anchor to the event center by linear interpolation.
        def median_error(samples: Vector, precision: Vector) -> float:
            return sqrt(pi / 2 / len(samples)) * max(
                scatter(samples), float(np.median(1 / np.sqrt(precision))) * 1e6
            )

        times = t[region][side]
        values, precision = flux[side], w[side]
        baseline = median_error(values, precision)
        if path.baseline == Baseline.LINEAR:
            center = c.epoch_bjd_tdb + cycle * c.period_days
            left = times < center
            if not left.any() or left.all():
                continue
            a, b = np.median(times[left]), np.median(times[~left])
            f = (center - a) / (b - a)
            baseline = hypot(
                (1 - f) * median_error(values[left], precision[left]),
                f * median_error(values[~left], precision[~left]),
            )
        error = hypot(1e6 * sqrt(1 / wi + 1 / wo), baseline)
        prediction, training = held.get(int(cycle), (None, None))
        events.append(
            EventDiagnostic(
                int(cycle),
                depth,
                error,
                residual,
                baseline,
                wi / total,
                (max(depth, 0) / error) ** 2,
                prediction,
                training,
            )
        )
    evidence = sum(e.evidence_fraction for e in events) or 1.0
    diagnostics = tuple(
        replace(e, evidence_fraction=e.evidence_fraction / evidence) for e in events
    )
    rms = sqrt(
        sum(
            ((e.depth_ppm - c.fractional_depth * 1e6) / e.error_ppm) ** 2
            for e in events
        )
        / max(1, len(events) - 1)
    )
    return diagnostics, rms


def uncertainty(
    box: RefinedBox,
    events: tuple[EventDiagnostic, ...],
    paths: tuple[RefinementPath, ...],
) -> DepthUncertainty:
    depths = [p.final.candidate.fractional_depth for p in paths if p.final]
    span = (max(depths) - min(depths)) * 1e6 if len(depths) > 1 else None
    measurement = box.depth_error * 1e6
    baseline = hypot(*(e.weight_fraction * e.baseline_error_ppm for e in events))
    # Duration bins already include white noise. Use them as a floor.
    bins = box.noise.duration_precision_ppm
    noise = None if bins is None else bins * hypot(*(e.weight_fraction for e in events))
    return DepthUncertainty(
        measurement,
        baseline,
        noise,
        span,
        hypot(max(measurement, noise or 0), baseline),
    )
