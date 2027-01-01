"""Replaceable window, local continuum, bin and aggregation strategies."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    AdaptiveProfileConfig,
    EventWeighting,
    ExposureMode,
    ProfileBaseline,
    ProfileWindow,
)

type Array = NDArray[np.float64]


class ProfileWindowStrategy(Protocol):
    def __call__(
        self, x: Array, h: Array, cadence: float, cfg: AdaptiveProfileConfig
    ) -> float: ...


class ProfileBaselineEstimator(Protocol):
    def __call__(self, x: Array, y: Array, mode: ProfileBaseline) -> Array: ...


class ExposureBinner(Protocol):
    def __call__(
        self, x: Array, h: Array, edges: Array, mode: ExposureMode
    ) -> Array: ...


class EventAggregator(Protocol):
    def __call__(
        self, values: Array, precision: Array, mode: EventWeighting
    ) -> Array: ...


def window_limit(
    x: Array, h: Array, cadence: float, cfg: AdaptiveProfileConfig
) -> float:
    """Positions, exposure half lengths and cadence in transit durations."""
    if cfg.window == ProfileWindow.FIXED:
        return 1.5
    if cfg.window == ProfileWindow.CADENCE:
        return min(
            cfg.max_half_window,
            max(1.5, 0.8 + cfg.shoulder_target * cadence + float(h.max())),
        )
    radii = [1.5]
    for side in (-x, x):
        outer = np.sort(side[side - h > 0.8])
        if len(outer):
            radii.append(float(outer[min(cfg.shoulder_target, len(outer)) - 1]))
    return min(cfg.max_half_window, max(radii))


def local_baseline(x: Array, y: Array, mode: ProfileBaseline) -> Array:
    """Simultaneously regress rows of flux on [1, x]. Return intercept and slope."""
    if mode == ProfileBaseline.CONSTANT:
        return np.column_stack((np.median(y, axis=1), np.zeros(len(y))))
    design = np.column_stack((np.ones_like(x), x))
    coeff = y @ np.linalg.pinv(design).T
    if mode == ProfileBaseline.ROBUST:
        for _ in range(4):
            residual = y - coeff @ design.T
            scale = np.maximum(
                1e-12, 1.4826 * np.median(abs(residual), axis=1, keepdims=True)
            )
            weights = np.minimum(1.0, 1.5 * scale / np.maximum(1e-12, abs(residual)))
            weights /= weights.sum(axis=1, keepdims=True)
            mean = weights @ x
            dx = x - mean[:, None]
            slope = np.sum(weights * dx * y, axis=1) / np.sum(weights * dx**2, axis=1)
            coeff = np.column_stack((np.sum(weights * y, axis=1) - slope * mean, slope))
    return np.asarray(coeff)


def overlap_weights(x: Array, h: Array, edges: Array, mode: ExposureMode) -> Array:
    """Fraction of each exposure allocated to each bin. No flux deconvolution."""
    if mode == ExposureMode.CENTER:
        return ((x >= edges[:-1, None]) & (x < edges[1:, None])).astype(float)
    overlap = np.minimum(edges[1:, None], x + h) - np.maximum(edges[:-1, None], x - h)
    return np.asarray(np.maximum(0.0, overlap) / (2 * h))


def event_weights(values: Array, precision: Array, mode: EventWeighting) -> Array:
    """Rows are independent draws. Weights sum to one along the event axis."""
    w = np.ones_like(values)
    if mode == EventWeighting.CAPPED:
        w = np.minimum(precision, 2 * np.median(precision, axis=1, keepdims=True))
    elif mode == EventWeighting.MEDIAN:
        # Split the two middle order statistics for even samples.
        n = values.shape[1]
        order = values.argsort(axis=1, kind="stable")
        w.fill(0)
        np.put_along_axis(w, order[:, (n - 1) // 2 : n // 2 + 1], 1.0, axis=1)
    elif mode == EventWeighting.HUBER:
        center = np.median(values, axis=1, keepdims=True)
        scale = np.maximum(
            1e-9, 1.4826 * np.median(abs(values - center), axis=1, keepdims=True)
        )
        for _ in range(5):
            w = np.minimum(1.0, 1.5 * scale / np.maximum(1e-9, abs(values - center)))
            center = np.sum(w * values, axis=1, keepdims=True) / w.sum(
                axis=1, keepdims=True
            )
    return np.asarray(w / w.sum(axis=1, keepdims=True))
