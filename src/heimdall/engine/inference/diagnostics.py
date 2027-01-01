"""Rank-normalized folded split R-hat and positive-sequence chain ESS."""

import numpy as np
from scipy.special import ndtri  # type: ignore[import-untyped]
from scipy.stats import rankdata  # type: ignore[import-untyped]

from heimdall.core import ChainDiagnostics, SamplerConfig

from ..modeling.transit import Vector


def _rank(x: Vector) -> Vector:
    return np.asarray(ndtri((rankdata(x).reshape(x.shape) - 0.375) / (x.size + 0.25)))


def _statistics(x: Vector) -> tuple[float, float]:
    n = x.shape[1]
    mean = x.mean(axis=1)
    within = float(np.mean(x.var(axis=1, ddof=1)))
    if within <= 0:
        return 1e12, 1.0
    variance = (1 - 1 / n) * within + float(mean.var(ddof=1))
    fft = np.fft.rfft(x - mean[:, None], n=2 * n)
    acov = np.fft.irfft(abs(fft) ** 2, n=2 * n)[:, :n].mean(axis=0) / n
    rho = 1 - (within - acov) / variance
    rho[0] = 1
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    positive = np.maximum(0, np.minimum.accumulate(pairs))
    tau = max(1.0, float(2 * positive.sum() - 1))
    return float(np.sqrt(variance / within)), float(x.size / tau)


def diagnose(
    chains: Vector, settings: SamplerConfig, boundary: float = 0.0
) -> ChainDiagnostics:
    half = chains.shape[1] // 2
    x = np.concatenate((chains[:, :half], chains[:, -half:]))
    rank, bulk = _statistics(_rank(x))
    folded, _ = _statistics(_rank(abs(x - np.median(x))))
    rhat = max(rank, folded)
    lo, hi = np.quantile(x, [0.05, 0.95])
    tail = min(
        _statistics((x <= lo).astype(float))[1], _statistics((x >= hi).astype(float))[1]
    )
    _, raw = _statistics(x)
    relative = float(1 / np.sqrt(raw))
    passed = bool(
        rhat <= settings.max_rhat
        and bulk >= settings.min_bulk
        and tail >= settings.min_tail
        and relative <= settings.max_relative_mcse
        and np.all(np.ptp(chains, axis=1) > 0)
    )
    return ChainDiagnostics(
        rhat,
        bulk,
        tail,
        x.size / raw,
        float(x.std(ddof=1) * relative),
        relative,
        boundary,
        passed,
    )
