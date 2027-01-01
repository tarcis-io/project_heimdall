"""Adaptive profiles, event influence and conservative evidence integration."""

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from heimdall.core import (
    AdaptiveBin,
    AdaptiveEvent,
    AdaptiveProfile,
    AdaptiveProfileConfig,
    EphemerisState,
    FoldedTransit,
    InvalidInput,
    ProfileBaseline,
    ProfileState,
    TransitProfile,
)

from ..arrays import NumericalCurve
from .estimators import (
    Array,
    EventAggregator,
    ExposureBinner,
    ProfileBaselineEstimator,
    ProfileWindowStrategy,
    event_weights,
    local_baseline,
    overlap_weights,
    window_limit,
)
from .uncertainty import ProfileUncertaintyEstimator, depth_intervals, residual_draws


class ProfileReliabilityEstimator(Protocol):
    def __call__(
        self, events: tuple[AdaptiveEvent, ...], sem: float | None, shift: float | None
    ) -> tuple[str, ...]: ...


def warnings(
    events: tuple[AdaptiveEvent, ...], sem: float | None, shift: float | None
) -> tuple[str, ...]:
    flags = []
    if sem is None:
        flags.append("missing_scatter")
    else:
        if any(abs(e.baseline_shift_ppm or 0) > 3 * sem for e in events):
            flags.append("baseline_sensitive")
        if any(abs(e.omission_shift_ppm or 0) > 2 * sem for e in events):
            flags.append("influential_event")
        if abs(shift or 0) > 2 * sem:
            flags.append("timing_sensitive")
    return tuple(flags)


@dataclass(frozen=True, slots=True)
class ProfileEstimators:
    window: ProfileWindowStrategy = window_limit
    baseline: ProfileBaselineEstimator = local_baseline
    binning: ExposureBinner = overlap_weights
    aggregate: EventAggregator = event_weights
    uncertainty: ProfileUncertaintyEstimator = depth_intervals
    reliability: ProfileReliabilityEstimator = warnings


@dataclass(slots=True)
class _Measurement:
    depth: float
    precision: float
    replicas: Array
    fractions: Array
    deficits: Array
    variance: Array


def _segments(curve: NumericalCurve, reference: TransitProfile) -> tuple[Array, Array]:
    t = curve.times
    labels = np.zeros_like(t)
    override = reference.source.source.fit.config.exposure_seconds
    exposure = np.full(len(t), override or 0.0, float)
    for i, seg in enumerate(curve.segments):
        labels[seg.start : seg.stop] = i
        exposure[seg.start : seg.stop] = (
            override or seg.report.observation.exposure_seconds
        )
    if np.any(exposure <= 0) or len(t) < 2:
        raise InvalidInput(
            "Adaptive profiles require exposure durations and multiple samples"
        )
    return labels, exposure / 172800


def _measure(
    curve: NumericalCurve,
    ref: TransitProfile,
    fold: FoldedTransit,
    cfg: AdaptiveProfileConfig,
    methods: ProfileEstimators,
    edges: Array,
    bootstrap: bool,
) -> tuple[list[AdaptiveEvent], list[_Measurement]]:
    t = curve.times
    labels, half = _segments(curve, ref)
    duration = fold.duration_hours / 24
    records = []
    good = []
    minimum = max(2, ref.settings.min_shoulder_samples)
    radius = min(cfg.max_half_window * duration, fold.period_days / 2)
    for event in fold.events:
        center = event.center_bjd_tdb
        record = AdaptiveEvent(event.cycle, None)
        lo, hi = np.searchsorted(t, [center - radius, center + radius])
        idx = np.arange(lo, hi)
        if len(idx) < 2 or fold.period_days <= 3 * duration:
            records.append(replace(record, exclusion="window_support"))
            continue
        cadence = float(np.median(np.diff(t[idx])))
        # Retain only the contiguous unmasked run bracketing the prediction.
        valid = abs(t[idx] - center) + half[idx] < fold.period_days / 2
        for start, end in cfg.masks:
            valid &= (t[idx] + half[idx] < start) | (t[idx] - half[idx] > end)
        splits = (
            np.flatnonzero(
                (np.diff(t[idx]) > cfg.gap_factor * cadence)
                | (np.diff(labels[idx]) != 0)
                | ~valid[1:]
                | ~valid[:-1]
            )
            + 1
        )
        runs = [r for r in np.split(idx, splits) if t[r[0]] < center < t[r[-1]]]
        if not runs:
            records.append(replace(record, exclusion="gap_or_mask"))
            continue
        rows = runs[0]
        x = (t[rows] - center) / duration
        h = half[rows] / duration
        limit = methods.window(x, h, cadence / duration, cfg)
        shoulder = (abs(x) - h > 0.8) & (abs(x) <= limit)
        left = int(np.sum(shoulder & (x < 0)))
        right = int(shoulder.sum()) - left
        central = methods.binning(x, h, np.array([-0.25, 0.25]), cfg.exposure)[0]
        inside = central > 0
        record = replace(
            record,
            left=left,
            right=right,
            central=int(inside.sum()),
            half_window_hours=limit * fold.duration_hours,
        )
        if min(left, right) < minimum or not inside.any():
            records.append(
                replace(
                    record,
                    exclusion="missing_baseline"
                    if min(left, right) < minimum
                    else "missing_center",
                )
            )
            continue
        y = curve.fluxes[rows]
        coeff = methods.baseline(x[shoulder], y[None, shoulder], cfg.baseline)[0]
        level = coeff[0] + coeff[1] * x
        other = (
            ProfileBaseline.LINEAR
            if cfg.baseline == ProfileBaseline.CONSTANT
            else ProfileBaseline.CONSTANT
        )
        alt = methods.baseline(x[shoulder], y[None, shoulder], other)[0]
        alternate = alt[0] + alt[1] * x[inside]
        if np.min(level) <= 0 or np.min(alternate) <= 0:
            records.append(replace(record, exclusion="invalid_baseline"))
            continue
        deficit = (1 - y / level) * 1e6
        w = central[inside] / central.sum()
        depth = float(deficit[inside] @ w)
        shift = float((1 - y[inside] / alternate) @ w * 1e6 - depth)
        errors = curve.uncertainties
        noise = (
            errors[rows]
            if errors is not None
            else np.full_like(x, np.std((y - level)[shoulder], ddof=1))
        )
        variance = (1e6 * noise / level) ** 2
        precision = 1 / max(float(variance[inside] @ w**2), 1e-12)
        draws = (
            residual_draws(
                x, y, shoulder, inside, w, coeff, methods.baseline, cfg, event.cycle
            )
            if bootstrap
            else np.empty(0)
        )
        fractions = methods.binning(x, h, edges, cfg.exposure)
        overlap = np.maximum(0, np.minimum(x + h, 0.25) - np.maximum(x - h, -0.25))
        records.append(
            replace(
                record,
                depth_ppm=depth,
                baseline_shift_ppm=shift,
                central_coverage=min(1.0, float(2 * overlap.sum())),
            )
        )
        good.append(_Measurement(depth, precision, draws, fractions, deficit, variance))
    return records, good


def _bins(
    data: list[_Measurement],
    edges: Array,
    minimum: int,
    methods: ProfileEstimators,
    cfg: AdaptiveProfileConfig,
) -> tuple[tuple[AdaptiveBin, ...], Array]:
    bins = []
    size = len(edges) - 1
    projections = [np.zeros_like(d.fractions) for d in data]
    for i in range(size):
        used = [j for j, d in enumerate(data) if d.fractions[i].sum() > 0]
        count = 0
        means = []
        precision = []
        for j in used:
            d = data[j]
            w = d.fractions[i] / d.fractions[i].sum()
            projections[j][i] = w
            count += int(np.count_nonzero(w))
            means.append(w @ d.deficits)
            precision.append(1 / max(float(w**2 @ d.variance), 1e-12))
        value = None
        effective = 0.0
        if len(used) >= minimum:
            weights = methods.aggregate(
                np.array([means]), np.array([precision]), cfg.aggregation
            )[0]
            value = float(weights @ means)
            for j, weight in zip(used, weights, strict=True):
                projections[j][i] *= weight
            effective = 1 / sum(
                float(projections[j][i] @ projections[j][i]) for j in used
            )
        bins.append(
            AdaptiveBin(
                float(edges[i]), float(edges[i + 1]), count, len(used), effective, value
            )
        )
    # Conditional covariance from shared input errors, including off-diagonal terms.
    cov = np.zeros((size, size))
    for d, matrix in zip(data, projections, strict=True):
        cov += (matrix * d.variance) @ matrix.T
    return tuple(bins), cov


_DEFAULT = AdaptiveProfileConfig()
_METHODS = ProfileEstimators()


def adaptive_profile(
    curve: NumericalCurve,
    reference: TransitProfile,
    settings: AdaptiveProfileConfig = _DEFAULT,
    *,
    methods: ProfileEstimators = _METHODS,
) -> AdaptiveProfile:
    """Re-measure the reference. Timing comparisons never change the primary depth."""
    if curve.detrending:
        raise InvalidInput("Expected the original normalized curve")
    names = tuple(
        getattr(f, "__qualname__", type(f).__qualname__)
        for f in (
            methods.window,
            methods.baseline,
            methods.binning,
            methods.aggregate,
            methods.uncertainty,
            methods.reliability,
        )
    )
    edges = np.linspace(-1.5, 1.5, reference.settings.bins + 1)
    minimum = reference.settings.min_events
    records, data = _measure(
        curve, reference, reference.primary, settings, methods, edges, True
    )
    bins, cov = _bins(data, edges, minimum, methods, settings)
    covariance = None
    if curve.uncertainties is not None:
        covariance = tuple(
            tuple(
                float(cov[i, j])
                if a.deficit_ppm is not None and b.deficit_ppm is not None
                else None
                for j, b in enumerate(bins)
            )
            for i, a in enumerate(bins)
        )
    if len(data) < minimum:
        return AdaptiveProfile(
            reference,
            settings,
            names,
            tuple(records),
            bins,
            covariance,
            None,
            None,
            (),
            0.0,
            None,
            None,
            ProfileState.UNAVAILABLE,
            ("few_events",),
        )

    def combine(values: Array, precision: Array) -> tuple[float, Array]:
        w = methods.aggregate(
            values[None, :], precision[None, :], settings.aggregation
        )[0]
        return float(w @ values), w

    values = np.array([d.depth for d in data])
    precision = np.array([d.precision for d in data])
    depth, w = combine(values, precision)
    for i, j in enumerate(k for k, r in enumerate(records) if r.exclusion is None):
        omit, _ = combine(np.delete(values, i), np.delete(precision, i))
        records[j] = replace(
            records[j], weight=float(w[i]), omission_shift_ppm=omit - depth
        )
    sem, intervals = methods.uncertainty(
        values,
        precision,
        np.column_stack([d.replicas for d in data]),
        methods.aggregate,
        settings,
    )
    refined = shift = None
    if reference.refined is not None:
        _, other = _measure(
            curve, reference, reference.refined, settings, methods, edges, False
        )
        if len(other) >= minimum:
            refined, _ = combine(
                np.array([d.depth for d in other]),
                np.array([d.precision for d in other]),
            )
            shift = refined - depth
    flags = methods.reliability(tuple(records), sem, shift)
    state = reference.primary.alignment_state
    if flags:
        state = ProfileState.UNSTABLE
    if reference.timing is not None and reference.timing.state in (
        EphemerisState.AMBIGUOUS,
        EphemerisState.UNSTABLE,
    ):
        flags += ("timing_warning",)
        state = ProfileState.UNSTABLE
    return AdaptiveProfile(
        reference,
        settings,
        names,
        tuple(records),
        bins,
        covariance,
        depth,
        sem,
        intervals,
        1 / float(w @ w),
        refined,
        shift,
        state,
        flags,
    )
