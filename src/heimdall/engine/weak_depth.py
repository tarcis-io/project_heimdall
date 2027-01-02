"""Gap-aware AR innovations and conditional, event-local depth estimates."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter  # type: ignore[import-untyped]

from heimdall.core import InvalidInput, LocalDepth, TransitCandidate, TransitShape

from .arrays import NumericalCurve
from .detection.templates import IntegratedTemplates, Vector
from .multisignal.support import _phase
from .noise_diagnostics import correlation

type Signal = tuple[TransitCandidate, float]


def flatten(curve: NumericalCurve) -> Vector:
    """Robust discovery continuum, independently estimated across long gaps."""
    t, y = curve.times, curve.fluxes
    cadence = float(np.median(np.diff(t)))
    trend = np.empty_like(y)
    for part in np.split(
        np.arange(len(t)), np.flatnonzero(np.diff(t) > 5 * cadence) + 1
    ):
        trend[part] = median_filter(
            y[part], size=min(len(part), round(0.7 / cadence), 401) | 1, mode="reflect"
        )
    if np.any(trend <= 0):
        raise InvalidInput("Expected positive local continuum")
    return np.asarray(y / trend)


@dataclass(frozen=True, slots=True)
class Innovations:
    time: Vector
    deficit: Vector
    scale: Vector
    cadence: float
    rho: float
    seconds: float

    def profile(self, signal: Signal) -> Vector:
        candidate, hours = signal
        return IntegratedTemplates().evaluate(
            TransitShape.TRAPEZOID,
            _phase(self.time, candidate) * 24,
            hours,
            np.asarray(self.seconds / 3600),
        )


def innovations(
    curve: NumericalCurve, seconds: float, whiten: bool = True
) -> Innovations:
    t = curve.times
    if len(t) < 12 or not 0 < seconds < 86400 or not np.all(np.diff(t) > 0):
        raise InvalidInput("Expected ordered samples and known positive exposure")
    d = 1 - flatten(curve)
    cadence = float(np.median(np.diff(t)))
    sigma = max(1e-12, 1.4826 * float(np.median(abs(d - np.median(d)))))
    # Limit influence of deep transits on the descriptive Phase 6 lag statistic.
    lag = correlation(
        (t - t[0]) * 86400, np.clip(d, -3 * sigma, 3 * sigma), cadence * 24, 0.15
    )
    rho = 0.0
    if whiten and lag.pairs >= 30 and lag.coefficient is not None:
        rho = float(np.clip(lag.coefficient * lag.pairs / (lag.pairs + 12), 0, 0.92))
    errors = curve.uncertainties
    scale = np.full(len(t), sigma) if errors is None else np.maximum(errors, sigma)
    return Innovations(t, d, scale, cadence, rho, seconds)


def local_depth(
    data: Innovations,
    signal: Signal,
    peers: tuple[Signal, ...] = (),
    *,
    bootstrap: int = 0,
) -> LocalDepth | None:
    """Profile out event intercepts and overlapping peers after whitening."""
    c, h = signal
    if not 0 < h < c.period_days * 6 or bootstrap < 0:
        raise InvalidInput("Invalid duration or bootstrap size")
    u = _phase(data.time, c) * 24 / h
    near = abs(u) < 1.8
    t = data.time[near]
    z = u[near]
    cycles = np.rint((t - c.epoch_bjd_tdb) / c.period_days)
    _, idx = np.unique(cycles, return_inverse=True)
    n = len(np.unique(idx))
    if n < 3:
        return None
    target = data.profile(signal)[near]
    other = [data.profile(p)[near] for p in peers]
    overlap = np.any(np.vstack([np.zeros(len(t)), *other]) > 0, axis=0)
    # Reset at gaps and event boundaries. Apply the same operator to every column.
    a = np.r_[0.0, data.rho * ((np.diff(t) < 1.2 * data.cadence) & (np.diff(idx) == 0))]
    X = (
        np.column_stack(
            [
                np.ones(len(t)),
                target,
                data.deficit[near],
                *(x for x in other if x.any()),
            ]
        )
        / data.scale[near, None]
    )
    X[1:] -= a[1:, None] * X[:-1].copy()
    X /= np.sqrt(1 - a * a)[:, None]
    base = X[:, 0]
    norm = np.bincount(idx, base**2)
    for col in X[:, 1:].T:
        col -= base * (np.bincount(idx, base * col) / norm)[idx]
    # Require both local shoulders, excluding contaminated sidebands.
    use = (np.bincount(idx, (z < -0.65) & ~overlap) > 0) & (
        np.bincount(idx, (z > 0.65) & ~overlap) > 0
    )
    X[~use[idx]] = 0
    if X.shape[1] > 3:
        P = X[:, 3:]
        coef, _, rank, s = np.linalg.lstsq(P, X[:, 1:3], rcond=1e-8)
        if rank < P.shape[1]:
            return None
        X[:, 1:3] -= P @ coef
    x, y = X[:, 1], X[:, 2]
    info = np.bincount(idx, x * x)
    keep = use & (info > 1e-8) & (np.bincount(idx, target > 0) > 0)
    if keep.sum() < 3:
        return None
    independent = np.bincount(idx, (target > 0) & ~overlap)[keep] > 0
    b = np.bincount(idx, x * y)[keep]
    w = info[keep]
    total = float(w.sum())
    depth = float(b.sum() / total)
    # Keep the formal floor when residuals are quieter than reported errors.
    inflation = max(1.0, float(np.std((y - depth * x)[keep[idx]])))
    error = inflation / np.sqrt(total)
    bounds = (depth - 1.96 * error, depth + 1.96 * error)
    if bootstrap:
        draws = np.random.default_rng(153).integers(len(w), size=(bootstrap, len(w)))
        bounds = tuple(
            np.quantile(b[draws].sum(axis=1) / w[draws].sum(axis=1), [0.025, 0.975])
        )
    positive = np.maximum(b, 0)
    halves = np.array_split(np.arange(len(w)), 2)
    scores = [float(b[i].sum() / np.sqrt(w[i].sum()) / inflation) for i in halves]
    return LocalDepth(
        depth,
        float(error),
        (float(bounds[0]), float(bounds[1])),
        float(depth / error),
        data.rho,
        len(w),
        int(sum(b > 0)),
        int(sum(independent)),
        float(positive.max() / max(positive.sum(), 1e-20)),
        float(
            np.min((b.sum() - b) / np.sqrt(np.maximum(total - w, 1e-12))) / inflation
        ),
        (scores[0], scores[1]),
        float(np.std(b / w)),
    )
