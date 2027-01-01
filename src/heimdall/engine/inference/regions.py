"""Independent fits on both sides of second contact, before ranking starts."""

from dataclasses import astuple

import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]

from heimdall.core import RegionalStart, TransitAssessment

from ..modeling.transit import Vector
from .continuum import LocalDensity


def optimize_regions(
    target: LocalDensity, source: TransitAssessment, prior: Vector
) -> tuple[tuple[RegionalStart, ...], Vector]:
    p = target.p
    template = np.median(prior, axis=0)
    attempts = []
    options = list(prior[:8])
    k0 = np.clip(np.sqrt(p.fit.candidate.fractional_depth), 0.001, 0.45)
    seeds = [
        (name, np.array([0.0, 0.0, k0, 0.5, 1.0]), lo, hi)
        for name, lo, hi in (
            ("central", 0.0, 0.3),
            ("intermediate", 0.3, 0.7),
            ("high", 0.7, 0.95),
            ("boundary", 0.95, 1.0),
            ("grazing", 1.0, 2.0),
        )
    ]
    c = p.fit.candidate
    for i, mode in enumerate(source.modes):
        period, epoch, k, b, _ = astuple(mode.orbit)
        delta = period - c.period_days
        seeds.append(
            (
                f"mode-{i}",
                np.array(
                    [
                        delta * p.span / p.d,
                        (epoch - c.epoch_bjd_tdb + p.pivot * delta) / p.d,
                        k,
                        b / (1 + k),
                        mode.orbit.duration_hours / 24 / p.d,
                    ]
                ),
                0.0,
                2.0,
            )
        )

    def convert(x: Vector, lo: float, hi: float) -> Vector:
        y = x.copy()
        k = x[2]
        if hi <= 1:
            y[3] = (lo + (hi - lo) * x[3]) * (1 - k) / (1 + k)
        elif lo == 1:
            y[3] = (1 - k + 2 * k * x[3]) / (1 + k)
        return y

    for name, x, lo, hi in seeds:
        try:
            opt = least_squares(
                lambda z, left=lo, right=hi: p.objective(convert(z, left, right)),
                np.clip(x, p.lower, p.upper),
                bounds=(p.lower, p.upper),
                max_nfev=target.settings.evaluations,
            )
            point = template.copy()
            point[:5] = p.coordinates(convert(opt.x, lo, hi))
            point[1] += c.epoch_bjd_tdb
            score = target(point)[1]
            separation = min(
                float(np.linalg.norm((point - v) / target.width)) for v in options
            )
            valid = bool(np.isfinite(score))
            attempts.append(
                RegionalStart(
                    name,
                    bool(opt.success),
                    tuple(map(float, point)),
                    score if valid else None,
                    separation,
                    str(opt.message),
                )
            )
            if valid:
                options.append(point)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            attempts.append(RegionalStart(name, False, (), None, 0.0, str(exc)))
    return tuple(attempts), np.array(
        sorted(options, key=lambda z: target(z)[1], reverse=True)
    )
