"""Centered, time-based rolling filters for normalized photometry."""

import json
from dataclasses import dataclass, replace
from enum import StrEnum
from math import isfinite

import numpy as np

from heimdall.core import AnalysisConfig, InvalidInput, TrendEstimate

from .arrays import NumericalCurve
from .estimators import BiweightEstimator, MedianEstimator, TrendEstimator
from .regression import FitWindow, TimeAwareTrendEstimator


class DetrendMethod(StrEnum):
    MEDIAN = "median"
    BIWEIGHT = "biweight"


@dataclass(frozen=True, slots=True)
class Detrender:
    """Pipeline stage. Windows have full width in days and inclusive endpoints."""

    window_days: float
    method: DetrendMethod = DetrendMethod.BIWEIGHT
    min_samples: int = 5
    transit_windows: tuple[tuple[float, float], ...] = ()
    max_gap_days: float | None = None

    estimator: TrendEstimator | TimeAwareTrendEstimator | None = None
    protected_days: float = 0.0
    min_per_side: int = 1

    def __post_init__(self) -> None:
        if not isfinite(self.window_days) or self.window_days <= 0:
            raise InvalidInput("Window width must be finite and positive")
        if type(self.min_samples) is not int or self.min_samples < 3:
            raise InvalidInput("At least three samples are required")
        if self.max_gap_days is not None and (
            not isfinite(self.max_gap_days) or self.max_gap_days <= 0
        ):
            raise InvalidInput("Maximum gap must be finite and positive")
        if not 0 <= self.protected_days < self.window_days:
            raise InvalidInput(
                "Protected width must be nonnegative and smaller than the window"
            )
        if type(self.min_per_side) is not int or self.min_per_side < 1:
            raise InvalidInput("Expected positive support on each side")
        if self.estimator is not None and self.method != DetrendMethod.BIWEIGHT:
            raise InvalidInput(
                "Choose either a custom estimator or a nondefault method"
            )
        try:
            object.__setattr__(self, "method", DetrendMethod(self.method))
        except ValueError as exc:
            raise InvalidInput("Unknown detrending method") from exc
        windows = tuple(sorted((float(a), float(b)) for a, b in self.transit_windows))
        if any(not isfinite(a) or not isfinite(b) or a > b for a, b in windows):
            raise InvalidInput("Invalid transit window")
        object.__setattr__(self, "transit_windows", windows)

    @property
    def strategy(self) -> TrendEstimator | TimeAwareTrendEstimator:
        if self.estimator is not None:
            return self.estimator
        return (
            MedianEstimator()
            if self.method == DetrendMethod.MEDIAN
            else BiweightEstimator()
        )

    @property
    def config(self) -> AnalysisConfig:
        settings = self.strategy.config
        guard = (
            (
                ("protected_days", str(self.protected_days)),
                ("min_per_side", str(self.min_per_side)),
            )
            if self.protected_days
            else ()
        )
        return replace(
            settings,
            parameters=settings.parameters
            + guard
            + (
                ("window_days", str(float(self.window_days))),
                ("min_samples", str(self.min_samples)),
                ("max_gap_days", str(self.max_gap_days)),
                (
                    "transit_windows",
                    json.dumps(self.transit_windows, separators=(",", ":")),
                ),
            ),
        )

    def estimate(self, curve: NumericalCurve) -> TrendEstimate:
        """Estimate one baseline per row, without fitting across product boundaries."""
        times, flux = curve.times, curve.fluxes
        masked = np.zeros(times.size, dtype=bool)
        for start, end in self.transit_windows:
            masked[
                times.searchsorted(start) : times.searchsorted(end, side="right")
            ] = True

        # Explicit product boundaries always win. For plain curves infer gaps
        # from the median cadence unless an absolute threshold is supplied.
        boundaries = {0, len(times), *(segment.start for segment in curve.segments)}
        gap = self.max_gap_days
        if gap is None and not curve.segments and times.size > 1:
            gap = 5 * float(np.median(np.diff(times)))
        if gap is not None:
            boundaries.update(int(i) + 1 for i in np.flatnonzero(np.diff(times) > gap))

        trend = np.ones(times.size)
        counts = np.zeros(times.size, dtype=np.int64)
        estimator = self.strategy
        errors = curve.uncertainties
        degrees = np.zeros(times.size, dtype=int)
        conditions: list[float | None] = [None] * len(times)
        fallbacks = []
        iterations = np.zeros(times.size, dtype=int)
        converged = np.zeros(times.size, dtype=bool)
        effective = np.zeros(times.size)
        excluded = []
        downweighted = []
        edge_rows: list[int] = []
        half = self.window_days / 2
        edges = sorted(boundaries)
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            local = times[a:b]
            edge_rows.extend(
                map(
                    int,
                    a
                    + np.flatnonzero(
                        (local - half < local[0]) | (local + half > local[-1])
                    ),
                )
            )
            fit = ~masked[a:b]
            indices = a + np.flatnonzero(fit)
            fit_times, fit_flux = local[fit], flux[a:b][fit]
            # Clip at the actual edges. No padding, reflected transits or interpolation.
            left = fit_times.searchsorted(local - half)
            right = fit_times.searchsorted(local + half, side="right")
            counts[a:b] = right - left
            candidates = (
                range(b - a)
                if self.protected_days
                else np.flatnonzero(counts[a:b] >= self.min_samples)
            )
            for i in candidates:
                row = int(a + i)
                selection = slice(left[i], right[i])
                rows = indices[selection]
                values = fit_flux[selection]
                if self.protected_days:
                    distance = fit_times[selection] - local[i]
                    before = distance < -self.protected_days / 2
                    after = distance > self.protected_days / 2
                    keep = before | after
                    counts[row] = np.count_nonzero(keep)
                    if (
                        counts[row] < self.min_samples
                        or min(before.sum(), after.sum()) < self.min_per_side
                    ):
                        continue
                    rows = rows[keep]
                    values = values[keep]
                values.setflags(write=False)
                if isinstance(estimator, TimeAwareTrendEstimator):
                    window = FitWindow(
                        times[rows],
                        values,
                        None if errors is None else errors[rows],
                        float(times[row]),
                        self.min_samples,
                    )
                    result = estimator.fit_window(window)
                else:
                    result = estimator.fit(values, self.min_samples)
                degrees[row] = result.degree
                conditions[row] = result.condition
                if result.fallbacks:
                    fallbacks.append((row, result.fallbacks))
                affected = result.excluded + result.downweighted
                if (
                    result.iterations < 1
                    or not 0 < result.effective_support <= len(values) + 1e-9
                    or len(set(affected)) != len(affected)
                    or any(j < 0 or j >= len(values) for j in affected)
                ):
                    raise InvalidInput("Invalid window diagnostics")
                trend[row] = result.location
                effective[row] = result.effective_support
                iterations[row] = result.iterations
                converged[row] = result.converged
                if result.excluded:
                    excluded.append((row, tuple(int(rows[j]) for j in result.excluded)))
                if result.downweighted:
                    downweighted.append(
                        (row, tuple(int(rows[j]) for j in result.downweighted))
                    )

        return TrendEstimate(
            self.config,
            tuple(map(float, trend)),
            tuple(map(int, counts)),
            tuple(map(int, np.flatnonzero(masked))),
            tuple(map(int, np.flatnonzero(iterations == 0))),
            iterations=tuple(map(int, iterations)),
            converged=tuple(map(bool, converged)),
            effective_support=tuple(map(float, effective)),
            edge_indices=tuple(edge_rows),
            excluded_by_fit=tuple(excluded),
            downweighted_by_fit=tuple(downweighted),
            segment_starts=tuple(edges[:-1]),
            degrees=tuple(map(int, degrees)),
            conditions=tuple(conditions),
            fallbacks=tuple(fallbacks),
        )

    def __call__(self, curve: NumericalCurve) -> NumericalCurve:
        return curve.remove_trend(self.estimate(curve))

    def evaluate_windows(
        self, curve: NumericalCurve, widths: tuple[float, ...]
    ) -> tuple[NumericalCurve, ...]:
        """Apply each full width independently to the same immutable input."""
        return tuple(replace(self, window_days=width)(curve) for width in widths)
