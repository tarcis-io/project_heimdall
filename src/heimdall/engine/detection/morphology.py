"""Blind folded search followed by exposure-aware weighted template fits."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.ndimage import median_filter  # type: ignore[import-untyped]

from heimdall.core import (
    InvalidInput,
    LightCurve,
    MorphologyPeak,
    MorphologySearch,
    MorphologySearchConfig,
    Periodogram,
    TransitCandidate,
)

from .templates import IntegratedTemplates, TransitTemplateStrategy, Vector


class ComplementaryDetector(Protocol):
    def search(
        self, curve: LightCurve, seconds: float | None = None
    ) -> MorphologySearch: ...


@dataclass(frozen=True, slots=True)
class _Samples:
    time: Vector
    deficit: Vector
    weight: Vector
    exposure: Vector
    sigma: float


def _samples(curve: LightCurve, seconds: float | None) -> _Samples:
    t = np.asarray(curve.times)
    y = np.asarray(curve.fluxes)
    exposure = np.full(len(t), (seconds or 0.0) / 3600.0)
    if seconds is None and curve.normalization:
        for seg in curve.normalization.segments:
            exposure[seg.start : seg.stop] = (
                seg.report.observation.exposure_seconds / 3600
            )
    if len(t) < 4 or not np.all(np.isfinite(exposure) & (exposure > 0)):
        raise InvalidInput("Four samples and known positive exposures are required")
    # Keep the slow baseline local to each continuous observing interval.
    cadence = float(np.median(np.diff(t)))
    trend = np.empty_like(y)
    for indices in np.split(
        np.arange(len(t)), np.flatnonzero(np.diff(t) > 5 * cadence) + 1
    ):
        window = min(len(indices), max(5, round(0.5 / cadence))) | 1
        trend[indices] = median_filter(y[indices], size=window, mode="reflect")
    d = trend - y
    sigma = max(1e-12, float(np.median(abs(d))) * 1.4826)
    errors = (
        np.asarray(curve.uncertainties)
        if curve.uncertainties
        else np.full(len(t), sigma)
    )
    w = 1 / np.maximum(errors, sigma) ** 2
    return _Samples(t - t[0], d - float(np.average(d, weights=w)), w, exposure, sigma)


def _fold(data: _Samples, periods: Vector) -> tuple[Vector, Vector]:
    """Find independent seeds with a circular triangular kernel at two widths."""
    scores = np.zeros(len(periods))
    epochs = np.zeros(len(periods))
    wd = data.weight * data.deficit
    for i, p in enumerate(periods):
        size = max(16, round(p * 64))
        slots = np.rint(data.time * (size / p)).astype(np.int64) % size
        num = np.bincount(slots, weights=wd, minlength=size)
        den = np.bincount(slots, weights=data.weight, minlength=size)
        a = np.roll(num, 1) + np.roll(num, -1)
        b = np.roll(den, 1) + np.roll(den, -1)
        short = (num + 0.5 * a) / np.sqrt(np.maximum(den + 0.25 * b, 1e-24))
        long = (num + 2 * a / 3 + (np.roll(num, 2) + np.roll(num, -2)) / 3) / np.sqrt(
            np.maximum(den + (4 * b + np.roll(den, 2) + np.roll(den, -2)) / 9, 1e-24)
        )
        best = np.maximum(short, long)
        k = int(np.argmax(best))
        scores[i] = best[k]
        epochs[i] = k * p / size
    return scores, epochs


def _beta(data: _Samples, hours: float) -> float:
    """Compare measured duration-bin scatter with the independent noise scale."""
    _, idx, n = np.unique(
        np.floor(data.time * 24 / hours), return_inverse=True, return_counts=True
    )
    sums = np.bincount(idx, weights=data.deficit)
    return max(1.0, float(np.median(abs(sums) / np.sqrt(n))) * 1.4826 / data.sigma)


@dataclass(frozen=True, slots=True)
class MorphologyDetector:
    settings: MorphologySearchConfig = MorphologySearchConfig()
    templates: TransitTemplateStrategy = IntegratedTemplates()

    def search(
        self, curve: LightCurve, seconds: float | None = None
    ) -> MorphologySearch:
        cfg = self.settings
        x = _samples(curve, seconds)
        span = float(x.time[-1])
        # Log spacing keeps accumulated phase drift comparable across periods.
        grid = np.geomspace(cfg.period_min, cfg.period_max, cfg.grid_size)
        scores, epochs = _fold(x, grid)
        maxima = np.flatnonzero(
            (scores > 0)
            & (scores > np.r_[-np.inf, scores[:-1]])
            & (scores >= np.r_[scores[1:], -np.inf])
        )
        peaks = []
        betas = {h: _beta(x, h) for h in cfg.durations}
        tried: list[float] = []
        for idx in maxima[np.argsort(-scores[maxima], kind="stable")]:
            p = float(grid[idx])
            if any(
                abs(p / prior - 1) * span < min(cfg.durations) / 24 for prior in tried
            ):
                continue
            tried.append(p)
            center = float(epochs[idx] + p * round((span * 0.5 - epochs[idx]) / p))
            step = float(grid[1] / grid[0] - 1) * p
            peak = self._refine(x, p, center, step, betas, int(idx), curve.times[0])
            if peak is not None:
                peaks.append(peak)
            if len(tried) >= cfg.peaks:
                break
        pg = Periodogram(
            tuple(map(float, grid)),
            tuple(map(float, scores)),
            tuple(map(float, epochs + curve.times[0])),
        )
        return MorphologySearch(cfg, pg, tuple(sorted(peaks, key=lambda a: -a.score)))

    def _refine(
        self,
        x: _Samples,
        p: float,
        center: float,
        step: float,
        betas: dict[float, float],
        index: int,
        start: float,
    ) -> MorphologyPeak | None:
        cfg = self.settings
        cycles = np.rint((x.time - center) / p)
        delta = x.time - center - cycles * p
        # Tighten the period grid until end-to-end drift is below half a duration.
        count = min(
            8, max(1, int(np.ceil(48 * step * x.time[-1] / (p * min(cfg.durations)))))
        )
        periods = np.unique(
            np.clip(
                p + np.linspace(-step, step, 2 * count + 1),
                cfg.period_min,
                cfg.period_max,
            )
        )
        best = None
        total = float(x.weight.sum())
        for hours, beta in betas.items():
            offsets = np.linspace(-0.5, 0.5, 5) * max(hours, 0.75)
            use = (
                abs(delta) * 24
                <= hours * 0.5
                + offsets[-1]
                + x.exposure * 0.5
                + abs(cycles) * step * 24
            )
            dt = (
                delta[use] - cycles[use] * (periods[:, None, None] - p)
            ) * 24 - offsets[:, None]
            w = x.weight[use]
            wd = w * x.deficit[use]
            # Fit the constant baseline as a nuisance parameter by projection.
            for shape in cfg.shapes:
                h = self.templates.evaluate(shape, dt, hours, x.exposure[use])
                num = h @ wd
                info = (h * h) @ w - (h @ w) ** 2 / total
                snr = num / np.sqrt(np.maximum(info, 1e-24)) / beta
                a, b = np.unravel_index(np.argmax(snr), snr.shape)
                value = float(snr[a, b])
                if value <= 0 or info[a, b] <= 0 or (best and value <= best.score):
                    continue
                profile = h[a, b]
                inside = profile > 0
                _, inv = np.unique(cycles[use][inside], return_inverse=True)
                event = np.bincount(inv, weights=(profile * wd)[inside])
                if len(event) < cfg.minimum_events:
                    continue
                positive = np.maximum(event, 0)
                candidate = TransitCandidate(
                    float(periods[a]),
                    float(start + center + offsets[b] / 24),
                    min(1.0, float(num[a, b] / info[a, b])),
                )
                best = MorphologyPeak(
                    candidate,
                    hours,
                    shape,
                    value,
                    len(event),
                    int((event > 0).sum()),
                    float(positive.max() / positive.sum()),
                    beta,
                    index,
                )
        return best
