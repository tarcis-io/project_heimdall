"""Compare replicated and observed discrepancies at identical event cadences."""

import numpy as np

from heimdall.core import PredictiveCurve

from ..modeling.transit import Vector
from .continuum import LocalDensity
from .summaries import derived

type Checks = tuple[tuple[str, float | None], ...]


def predictive_checks(
    target: LocalDensity, samples: Vector, rng: np.random.Generator
) -> tuple[PredictiveCurve, Checks]:
    p = target.p
    models = []
    reps = []
    checks: dict[str, list[bool]] = {}
    c = p.fit.candidate
    segments = np.cumsum(np.r_[True, ~target.same | (target.steps > 1.5)])
    for x in samples[
        rng.integers(len(samples), size=target.config.sampler.predictive_draws)
    ]:
        _, m, z = target.evaluate(x, rng)
        models.append(m)
        reps.append(m + z)
        duration, ingress = derived(x[None, :])[0, -2:] / 24
        t = p.t - ((x[0] - c.period_days) * target.cycles + (x[1] - c.epoch_bjd_tdb))
        inside = abs(t) <= duration / 2
        full = abs(t) < duration / 2 - ingress
        pair = np.stack((p.y - m, z))

        def compare(name: str, v: Vector) -> None:
            checks.setdefault(name, []).append(bool(v[1] >= v[0]))

        compare("rms", np.linalg.norm(pair, axis=1))
        same = segments[1:] == segments[:-1]
        if same.any():
            compare("lag", np.abs((pair[:, 1:] * pair[:, :-1])[:, same].mean(axis=1)))
        for label, mask in (
            ("ingress", inside & ~full & (t < 0)),
            ("egress", inside & ~full & (t >= 0)),
            ("full", full),
            ("before", t < -duration / 2),
            ("after", t > duration / 2),
        ):
            checks.setdefault(label, [])
            if mask.any():
                compare(label, abs(pair[:, mask].mean(axis=1)))
        for label, group in (
            ("events", p.group),
            ("segments", segments),
            ("bins", np.cumsum(np.r_[True, ~same] | (np.arange(len(m)) % 4 == 0))),
        ):
            means = np.array(
                [
                    np.bincount(group, weights=v) / np.maximum(1, np.bincount(group))
                    for v in pair
                ]
            )
            compare(label, means[:, np.unique(group)].std(axis=1))
    mean = np.mean(models, axis=0)
    low, high = np.quantile(reps, [0.025, 0.975], axis=0)
    curve = PredictiveCurve(
        tuple(map(int, p.indices)),
        tuple(map(float, mean)),
        tuple(map(float, low)),
        tuple(map(float, high)),
        float(1e6 * np.sqrt(np.mean((p.y - mean) ** 2))),
        float(np.mean(checks["rms"])),
    )
    return curve, tuple(
        (k, float(np.mean(v)) if v else None) for k, v in checks.items()
    )
