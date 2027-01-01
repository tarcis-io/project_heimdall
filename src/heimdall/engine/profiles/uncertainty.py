"""Event and moving-block resampling. Shared exposures are never independently redrawn."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t  # type: ignore[import-untyped]

from heimdall.core import AdaptiveProfileConfig, DepthInterval

from .estimators import Array, EventAggregator, ProfileBaselineEstimator


class ProfileUncertaintyEstimator(Protocol):
    def __call__(
        self,
        values: Array,
        precision: Array,
        replicas: Array,
        aggregate: EventAggregator,
        cfg: AdaptiveProfileConfig,
    ) -> tuple[float | None, tuple[DepthInterval, ...]]: ...


def residual_draws(
    x: Array,
    y: Array,
    shoulders: NDArray[np.bool_],
    center: NDArray[np.bool_],
    weights: Array,
    coeff: Array,
    baseline: ProfileBaselineEstimator,
    cfg: AdaptiveProfileConfig,
    cycle: int,
) -> Array:
    """Circular residual blocks from individual shoulders, refitting every local baseline."""
    rng = np.random.default_rng([cfg.seed, abs(cycle), int(cycle < 0)])
    model = coeff[0] + coeff[1] * x
    residual = y - model
    left = residual[shoulders & (x < 0)]
    right = residual[shoulders & (x > 0)]
    length = min(cfg.block_size, len(left), len(right))
    size = int(shoulders.sum() + center.sum())
    starts = rng.integers(
        len(left) + len(right), size=(cfg.draws, (size + length - 1) // length, 1)
    )
    index = starts + np.arange(length)
    blocks = np.where(
        starts < len(left),
        left[index % len(left)],
        right[(index - len(left)) % len(right)],
    )
    noise = blocks.reshape(cfg.draws, -1)[:, :size] - residual[shoulders].mean()
    n = int(shoulders.sum())
    new = baseline(x[shoulders], model[shoulders] + noise[:, :n], cfg.baseline)
    level = new[:, 0, None] + new[:, 1, None] * x[center]
    if np.any(level <= 0):
        return np.full(cfg.draws, np.nan)
    return np.asarray((1 - (y[center] + noise[:, n:]) / level) @ weights * 1e6)


def depth_intervals(
    values: Array,
    precision: Array,
    replicas: Array,
    aggregate: EventAggregator,
    cfg: AdaptiveProfileConfig,
) -> tuple[float | None, tuple[DepthInterval, ...]]:
    rng = np.random.default_rng([cfg.seed, 131])
    n = len(values)

    def combine(v: Array, p: Array) -> Array:
        return np.asarray(np.sum(v * aggregate(v, p, cfg.aggregation), axis=1))

    # Student intervals describe the arithmetic mean even for robust point estimates.
    estimate = float(values.mean())
    sem = float(np.std(values, ddof=1) / np.sqrt(n))
    idx = rng.integers(n, size=(cfg.draws, n))
    samples = {"event": combine(values[idx], precision[idx])}
    if np.isfinite(replicas).all():
        samples["block"] = combine(replicas, np.broadcast_to(precision, replicas.shape))
        # Independent residual realizations even for two copies of the same event.
        draw = rng.integers(cfg.draws, size=idx.shape)
        samples["hierarchical"] = combine(replicas[draw, idx], precision[idx])
    result = []
    for level in (0.68, 0.9, 0.95):
        if sem > 0:
            width = sem * float(t.ppf((1 + level) / 2, n - 1))
            result.append(
                DepthInterval("student", level, estimate - width, estimate + width)
            )
        for name, draws in samples.items():
            lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
            if hi > lo:
                result.append(DepthInterval(name, level, float(lo), float(hi)))
    return sem or None, tuple(result)
