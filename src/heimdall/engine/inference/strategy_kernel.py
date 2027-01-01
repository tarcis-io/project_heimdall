"""Adaptive warmup in local coordinates, then a fixed symmetric proposal mixture."""

from collections import Counter
from dataclasses import dataclass
from math import asinh
from time import perf_counter

import numpy as np

from heimdall.core import ChainProfile, Coordinates, StrategyConfig
from heimdall.core import InferenceStrategy as Method

from ..modeling.transit import Vector
from .continuum import LocalDensity
from .coordinates import decode, encode
from .geometry import forward, inverse


@dataclass(frozen=True)
class Trace:
    samples: Vector
    profile: ChainProfile


def run_chain(
    target: LocalDensity,
    starts: Vector,
    index: int,
    window: int,
    method: Method,
    c: StrategyConfig,
) -> Trace:
    start = perf_counter()
    settings = c.windows
    cfg = target.config.sampler
    rng = np.random.default_rng([cfg.seed, index, window, 113])
    biased = method == Method.UMBRELLA
    differential = method in (Method.DIFFERENTIAL, Method.TEMPERED) or (
        biased and c.differential_windows
    )
    beta = (1.0, 1 / c.temperature) if method == Method.TEMPERED else (1.0,)
    centers = tuple(asinh(v) for v in settings.centers)

    def transform(x: Vector) -> Vector:
        return forward(x, settings.chart) if biased else encode(x, Coordinates.DURATION)

    def physical(y: Vector) -> tuple[Vector, float]:
        return inverse(y, settings.chart) if biased else decode(y, Coordinates.DURATION)

    def bias(x: Vector) -> float:
        if not biased:
            return 0.0
        g = asinh((1 - x[3]) / x[2])
        z = [-0.5 * ((g - v) / settings.bandwidth) ** 2 for v in centers]
        return float(z[window] - np.logaddexp.reduce(z))

    # Sort only for initialization. The transition density includes the exact bias.
    scores = np.array([target(x)[1] + bias(x) for x in starts])
    order = np.argsort(-scores)
    viable = order[scores[order] >= scores.max() - 15]
    x0 = starts[viable[index % len(viable)]]
    y0 = transform(x0)
    size = len(y0)
    initial = np.array(
        [(transform(x0 + h * 1e-3) - y0) * 1e3 for h in target.proposal(x0).T]
    )
    # Dimensionless scales prevent BJD and small nuisance terms dominating the ridge.
    scales = np.maximum(np.linalg.norm(initial, axis=0), 1e-10)
    base = initial / scales
    ridge = base.T @ base + 1e-6 * np.eye(size)
    basis = np.linalg.cholesky(ridge).T
    factor = float(2.38 / np.sqrt(size))
    reject: Counter[str] = Counter()
    warm = []
    history = np.zeros((cfg.warmup, size))
    samples = np.empty((cfg.draws, size))
    positions = np.zeros((len(beta), size))
    points = np.tile(x0, (len(beta), 1))
    ll, post = target(x0)
    density = np.tile([ll, post + physical(y0)[1] + bias(x0)], (len(beta), 1))
    calls = len(starts) + 1
    accepted = swaps = recent = 0
    for step in range(-cfg.warmup, cfg.draws):
        for t, b in enumerate(beta):
            delta = np.asarray(rng.standard_normal(size)) @ basis * factor
            # Ordered differences from a frozen warmup archive are symmetric.
            # No retained observation can change the proposal distribution.
            if differential and step >= 0 and cfg.warmup >= 2 and rng.random() < 0.55:
                a, d = rng.integers(cfg.warmup, size=2)
                delta = 0.08 * delta + 2.38 / np.sqrt(2 * size) * (
                    history[a] - history[d]
                )
            if size > 5 and rng.random() < c.block_probability:
                if rng.random() < 0.5:
                    delta[:5] = 0
                else:
                    delta[5:] = 0
            proposal = positions[t] + delta / np.sqrt(b)
            try:
                x, jac = physical(y0 + proposal * scales)
            except (ValueError, ArithmeticError):
                reject["chart"] += 1
                continue
            if not target.valid(x):
                reject[
                    "bounds"
                    if np.any((x < target.lower) | (x > target.upper))
                    else "physical"
                ] += 1
                continue
            like = target.evaluate(x)[0]
            calls += 1
            score = like + target.weight(x) + jac + bias(x)
            l0, p0 = density[t]
            if -rng.exponential() < score - p0 + (b - 1) * (like - l0):
                positions[t] = proposal
                points[t] = x
                density[t] = like, score
                accepted += int(t == 0 and step >= 0)
                recent += int(t == 0 and step < 0)
            else:
                reject["metropolis"] += 1
        if len(beta) > 1 and -rng.exponential() < (1 - beta[1]) * (
            density[1, 0] - density[0, 0]
        ):
            for arr in (positions, points, density):
                arr[:] = arr[::-1].copy()
            swaps += int(step >= 0)
        if step < 0:
            n = step + cfg.warmup + 1
            history[n - 1] = positions[0]
            if n % 64 == 0:
                rate = recent / 64
                recent = 0
                empirical = np.cov(history[n // 5 : n].T)
                regularized = 0.95 * empirical + 0.05 * ridge
                basis = np.linalg.cholesky(regularized).T
                factor = float(np.clip(factor * np.exp(rate - 0.234), 0.08, 3.0))
                warm.append((n, rate, float(factor)))
        else:
            samples[step] = points[0]
    return Trace(
        samples,
        ChainProfile(
            accepted / cfg.draws,
            calls,
            tuple(sorted(reject.items())),
            float(np.linalg.cond(basis) ** 2),
            tuple(warm),
            swaps,
            perf_counter() - start,
        ),
    )
