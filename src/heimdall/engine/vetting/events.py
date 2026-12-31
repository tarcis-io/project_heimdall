"""Local eclipse measurements independent of the blind score and catalog truth."""

from dataclasses import replace
from math import hypot, sqrt
from statistics import median

import numpy as np

from heimdall.core import (
    Comparison,
    EclipseEvent,
    Morphology,
    PeriodTest,
    RefinementConfig,
    TransitCandidate,
    TransitWindow,
    VettingConfig,
)

from ..arrays import NumericalCurve
from ..refinement import predict_windows
from ..refinement.baseline import Vector

type Events = tuple[EclipseEvent, ...]


def windows(
    curve: NumericalCurve, c: TransitCandidate, hours: float, cfg: VettingConfig
) -> tuple[TransitWindow, ...]:
    if hours >= 24 * c.period_days:
        return ()
    try:
        return predict_windows(
            curve, c, hours, 1.5, RefinementConfig(max_windows=cfg.max_windows)
        )
    except OverflowError:
        return ()


def measure(
    curve: NumericalCurve, regions: tuple[TransitWindow, ...], hours: float
) -> tuple[Events, Vector, Vector]:
    """Interpolate side medians. Use positive deficit moments for timing and width."""
    t, y, dy, flags = curve.times, curve.fluxes, curve.uncertainties, curve.quality
    events = []
    phases: list[float] = []
    deficits: list[float] = []
    for w in regions:
        if w.reason:
            continue
        left = slice(w.start, w.mask_start)
        right = slice(w.mask_stop, w.stop)
        area = slice(w.start, w.stop)
        x = (t[area] - w.center_bjd) * 24 / hours
        a, b = float(np.median(y[left])), float(np.median(y[right]))
        baseline = np.interp(t[area], [np.median(t[left]), np.median(t[right])], [a, b])
        deficit = (baseline - y[area]) * 1e6
        inside = abs(x) <= 0.5
        n = int(inside.sum())
        side = (t[area] < t[w.mask_start]) | (t[area] >= t[w.mask_stop])
        scatter = float(np.std(deficit[side]))
        floor = 0.0 if dy is None else float(np.median(dy[area])) * 1e6
        error = max(scatter, floor, 1e-9) * sqrt(1 / n + 1 / side.sum())
        dip = deficit[inside]
        weights = np.maximum(dip, 0)
        total = float(weights.sum())
        fraction = weights / (total or 1)
        mid = float(fraction @ x[inside])
        width = sqrt(12 * float(fraction @ ((x[inside] - mid) ** 2)))
        events.append(
            EclipseEvent(
                w.cycle,
                float(dip.mean()),
                float(error),
                hours * width,
                mid * hours,
                0 if flags is None else int(np.bitwise_or.reduce(flags[area][inside])),
                float(fraction.max()),
                abs(b - a) * 1e6,
            )
        )
        phases.extend(x.tolist())
        deficits.extend(deficit.tolist())
    return tuple(events), np.asarray(phases), np.asarray(deficits)


def compare(a: Events, b: Events, minimum: int) -> Comparison | None:
    if min(len(a), len(b)) < minimum:
        return None

    def group(events: Events) -> tuple[float, float, float, float]:
        depths = [e.depth_ppm for e in events]
        error = max(
            hypot(*(e.error_ppm for e in events)) / len(events),
            float(np.std(depths, ddof=1)) / sqrt(len(events)),
        )
        return (
            float(np.mean(depths)),
            error,
            median(e.duration_hours for e in events),
            median(e.offset_hours for e in events),
        )

    x, sx, dx, tx = group(a)
    y, sy, dy, ty = group(b)
    return Comparison(len(a), len(b), x, y, hypot(sx, sy), dx, dy, ty - tx)


def periods(
    curve: NumericalCurve, c: TransitCandidate, hours: float, cfg: VettingConfig
) -> tuple[PeriodTest, ...]:
    """Compare fixed-epoch aliases on bilateral windows. Count covered non-dips separately."""
    output = []
    for ratio in (1 / 3, 0.5, 1.0, 2.0, 3.0):
        regions = windows(
            curve, replace(c, period_days=c.period_days * ratio), hours, cfg
        )
        samples = []
        for w in regions:
            if w.reason:
                continue
            t, y = curve.times, curve.fluxes
            sl = slice(w.start, w.stop)
            baseline = (
                np.median(y[w.start : w.mask_start])
                + np.median(y[w.mask_stop : w.stop])
            ) / 2
            hit = abs(t[sl] - w.center_bjd) <= hours / 48
            samples.append(float(baseline - y[sl][hit].mean()) * 1e6)
        if len(samples) >= cfg.min_per_group:
            output.append(
                PeriodTest(
                    ratio,
                    len(regions),
                    len(samples),
                    sum(d <= 0 for d in samples),
                    median(samples),
                    float(np.std(samples)),
                    hours,
                )
            )
    return tuple(output)


def morphology(x: Vector, y: Vector, hours: float, period: float) -> Morphology | None:
    """Measure binned 10–90% widths from each outer edge toward the center."""
    edges = np.linspace(-0.75, 0.75, 31)
    counts, _ = np.histogram(x, edges)
    if min(counts) < 2:
        return None
    depth = np.histogram(x, edges, weights=y)[0] / counts
    peak = float(np.median(depth[12:18]))
    if peak <= 0:
        return None
    profile = depth / peak

    def width(side: Vector) -> float:
        # Include center as a terminal crossing for shallow/noisy profiles.
        crossings = [int(np.argmax(np.r_[side, 1.0] >= k)) for k in (0.1, 0.9)]
        return (crossings[1] - crossings[0]) * hours / 20

    a, b = profile[:15], profile[15:][::-1]
    return Morphology(
        width(a),
        width(b),
        float(np.mean(profile[5:25] >= 0.9)),
        float(np.mean(abs(a - b))),
        hours / (24 * period),
    )
