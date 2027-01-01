"""Summaries are retained for inspection even when chains fail convergence."""

import numpy as np

from heimdall.core import CredibleInterval, Posterior, PosteriorSummary, PredictiveCurve

from ..modeling.transit import Vector
from .diagnostics import diagnose
from .sampling import Chain
from .target import TransitDensity


def derived(samples: Vector) -> Vector:
    period, _, k, b, a = samples.T[:5]

    def half_hours(radius: Vector) -> Vector:
        return np.asarray(
            12
            * period
            / np.pi
            * np.arcsin(np.sqrt(np.maximum(0, radius**2 - b * b) / (a * a - b * b)))
        )

    outer = half_hours(1 + k)
    return np.column_stack(
        (samples, np.degrees(np.arccos(b / a)), 2 * outer, outer - half_hours(1 - k))
    )


def _bands(
    values: Vector, eligible: bool, width: float
) -> tuple[CredibleInterval, ...]:
    ordered = np.sort(values)
    bands = []
    for level in (0.68, 0.9, 0.95):
        tail = (1 - level) / 2
        low, high, lower, upper = map(
            float, np.quantile(ordered, [tail, 1 - tail, 1 - level, level])
        )
        count = int(np.ceil(level * len(values))) - 1
        index = int(np.argmin(ordered[count:] - ordered[:-count]))
        shortest = (float(ordered[index]), float(ordered[index + count]))
        useful = bool(0 < high - low < 0.5 * width)
        bands.append(
            CredibleInterval(
                level, (low, high), shortest, lower, upper, useful, eligible and useful
            )
        )
    return tuple(bands)


def _information(values: Vector, prior: Vector) -> float:
    edges = np.unique(np.quantile(prior, np.linspace(0, 1, 17)))
    edges[0], edges[-1] = -np.inf, np.inf
    counts = np.histogram(values, bins=edges)[0] / len(values)
    reference = np.histogram(prior, bins=edges)[0] / len(prior)
    mask = counts > 0
    return float(
        np.sum(counts[mask] * np.log(counts[mask] / np.maximum(1e-12, reference[mask])))
    )


def _predictive(
    target: TransitDensity, samples: Vector, rng: np.random.Generator
) -> PredictiveCurve:
    p = target.p
    models = []
    replicates = []
    checks = []
    for x in samples[
        rng.integers(len(samples), size=target.config.sampler.predictive_draws)
    ]:
        model, jitter = target.predict(x)
        noise = target.noise.replicate(rng, jitter)
        models.append(model)
        replicates.append(model + noise)
        checks.append(np.linalg.norm(noise) >= np.linalg.norm(p.y - model))
    mean = np.mean(models, axis=0)
    low, high = np.quantile(replicates, [0.025, 0.975], axis=0)
    return PredictiveCurve(
        tuple(map(int, p.indices)),
        tuple(map(float, mean)),
        tuple(map(float, low)),
        tuple(map(float, high)),
        float(1e6 * np.sqrt(np.mean((p.y - mean) ** 2))),
        float(np.mean(checks)),
    )


def summarize(
    target: TransitDensity,
    runs: list[Chain],
    prior: Vector,
    rng: np.random.Generator,
    predictive: PredictiveCurve | None = None,
) -> Posterior:
    cfg = target.config.sampler
    samples = np.concatenate([r.draws for r in runs])
    names = target.names + ("inclination_degrees", "duration_hours", "ingress_hours")
    expanded = derived(samples)
    reference = derived(prior)
    chains = expanded.reshape(cfg.chains, cfg.draws, -1)
    grazing = (chains[:, :, 2] + chains[:, :, 3] >= 1).mean(axis=1)
    disagreement = bool(
        np.ptp(grazing) > 0.25
        or np.any(np.ptp(chains.mean(axis=1), axis=0) > expanded.std(axis=0))
    )
    # Reweight to remove independent constraints. Low effective weights make
    # the sensitivity diagnostic unreliable and preclude automatic eligibility.
    logw = np.array([-target.weight(x) for x in samples])
    w = np.exp(logw - logw.max())
    w /= w.sum()
    order = np.argsort(expanded, axis=0)
    summaries = []
    for j, name in enumerate(names):
        x = expanded[:, j]
        lo, hi = (
            (target.lower[j], target.upper[j])
            if j < len(target.names)
            else (reference[:, j].min(), reference[:, j].max())
        )
        occupancy = float(np.mean(np.minimum(x - lo, hi - x) < 0.01 * (hi - lo)))
        diag = diagnose(chains[:, :, j], cfg, occupancy)
        median = float(np.median(x))
        ix = order[:, j]
        shift = float(
            abs(x[ix[np.searchsorted(np.cumsum(w[ix]), 0.5)]] - median)
            / max(1e-15, x.std())
        )
        summaries.append((name, median, diag, _information(x, reference[:, j]), shift))
    converged = not disagreement and all(s[2].passed for s in summaries)
    stats = tuple(
        PosteriorSummary(
            name,
            median,
            _bands(
                expanded[:, j],
                bool(
                    converged
                    and diag.boundary_fraction < 0.1
                    and shift < 0.5
                    and w @ w < 0.1
                    and info > 0.1
                ),
                float(np.ptp(reference[:, j])),
            ),
            diag,
            info,
            shift,
        )
        for j, (name, median, diag, info, shift) in enumerate(summaries)
    )
    centered = expanded - expanded.mean(axis=0)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-100)
    crossing = expanded[:, 2] + expanded[:, 3] >= 1
    groups = tuple(
        (name, len(group), tuple(map(float, np.median(group, axis=0))))
        for name, group in (
            ("grazing", expanded[crossing]),
            ("full", expanded[~crossing]),
        )
        if len(group)
    )
    return Posterior(
        names,
        tuple(tuple(tuple(map(float, x)) for x in run) for run in chains),
        tuple(r.acceptance for r in runs),
        stats,
        tuple(
            map(
                float, expanded[np.argmax(np.concatenate([r.likelihood for r in runs]))]
            )
        ),
        tuple(
            map(float, expanded[np.argmax(np.concatenate([r.posterior for r in runs]))])
        ),
        tuple(tuple(map(float, row)) for row in unit.T @ unit),
        float(grazing.mean()),
        float(np.mean(prior[:, 2] + prior[:, 3] >= 1)),
        tuple(map(float, grazing)),
        tuple(tuple(map(float, row)) for row in np.median(chains, axis=1)),
        groups,
        disagreement,
        predictive or _predictive(target, samples, rng),
    )
