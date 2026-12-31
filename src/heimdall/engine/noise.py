"""Segment-aware, descriptive noise statistics on relative photometry."""

import json
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    AlignmentDiagnostics,
    AnalysisConfig,
    DurationNoise,
    InvalidInput,
    LocalNoiseEstimate,
    NoiseReport,
    SegmentNoise,
)

from .arrays import NumericalCurve
from .noise_diagnostics import alignment
from .noise_diagnostics import correlation as lag_correlation

type Vector = NDArray[np.float64]
type Mask = NDArray[np.bool_]
_MAD_SCALE = 1 / NormalDist().inv_cdf(0.75)
# Allow rounding of differences of two full BJD timestamps at bin boundaries.
_TIME_EPS = 1e-4


def _mad(values: Vector) -> float:
    return float(np.median(np.abs(values - np.median(values)))) * _MAD_SCALE


def _comparison(
    hours: float,
    bins: int,
    samples: int,
    precision: float,
    white: float,
    formal: float | None,
    robust: float,
) -> DurationNoise:
    return DurationNoise(
        hours,
        bins,
        samples,
        precision,
        white,
        precision / white if white else None,
        sqrt(max(0.0, precision**2 - white**2)),
        formal,
        robust,
    )


def _pool(
    hours: float, segments: tuple[SegmentNoise, ...], index: int, offset: int
) -> DurationNoise:
    """Pool within-segment variances without joining bins across discontinuities."""
    bins = samples = df = 0
    measured = expected = formal = robust = 0.0
    has_errors = False
    for segment in segments:
        value = segment.alignments[index].estimates[offset]
        if (
            value.precision_ppm is not None
            and value.white_ppm is not None
            and value.robust_ppm is not None
        ):
            weight = value.bins - 1
            bins += value.bins
            samples += value.samples
            df += weight
            robust += weight * value.robust_ppm**2
            measured += weight * value.precision_ppm**2
            expected += weight * value.white_ppm**2
            if value.measurement_ppm is not None:
                formal += weight * value.measurement_ppm**2
                has_errors = True
    if not df:
        return DurationNoise(hours, 0, 0, None, None, None, None)
    return _comparison(
        hours,
        bins,
        samples,
        sqrt(measured / df),
        sqrt(expected / df),
        sqrt(formal / df) if has_errors else None,
        sqrt(robust / df),
    )


@dataclass(frozen=True, slots=True)
class NoiseCharacterizer:
    """Analyze a snapshot without modifying its measurements or fitting a signal."""

    durations_hours: tuple[float, ...] = (0.5, 1, 2, 3, 6, 12)
    min_bins: int = 5
    min_coverage: float = 0.8
    exclude_nonconverged: bool = False
    max_gap_days: float | None = None

    offsets: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)
    lags_hours: tuple[float, ...] = ()
    lag_tolerance: float = 0.1
    local_bins: int | None = None

    def __post_init__(self) -> None:
        offsets = tuple(map(float, self.offsets))
        lags = tuple(map(float, self.lags_hours))
        if (
            not offsets
            or offsets[0] != 0
            or len(set(offsets)) != len(offsets)
            or any(not 0 <= x < 1 for x in offsets)
        ):
            raise InvalidInput("Use distinct offsets in [0,1) starting at zero")
        if len(set(lags)) != len(lags) or any(
            not isfinite(h * 3600) or h <= 0 for h in lags
        ):
            raise InvalidInput("Use distinct positive finite lags")
        if not 0 <= self.lag_tolerance < 1:
            raise InvalidInput("Lag tolerance must be in [0,1)")
        if self.local_bins is not None and (
            type(self.local_bins) is not int or self.local_bins < self.min_bins
        ):
            raise InvalidInput("Local windows must accommodate the minimum bin count")
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "lags_hours", lags)
        durations = tuple(map(float, self.durations_hours))
        if (
            not durations
            or len(set(durations)) != len(durations)
            or any(not isfinite(h * 3600) or h <= 0 for h in durations)
        ):
            raise InvalidInput("Expected distinct positive finite noise durations")
        if type(self.min_bins) is not int or self.min_bins < 2:
            raise InvalidInput("At least two non-overlapping time bins are required")
        if not 0 < self.min_coverage <= 1:
            raise InvalidInput("Bin coverage must be in (0,1]")
        if self.max_gap_days is not None and (
            not isfinite(self.max_gap_days) or self.max_gap_days <= 0
        ):
            raise InvalidInput("Expected a positive finite gap threshold")
        object.__setattr__(self, "durations_hours", durations)

    @property
    def config(self) -> AnalysisConfig:
        return AnalysisConfig(
            "time-averaging",
            "1.1.0",
            parameters=(
                ("offsets", json.dumps(self.offsets)),
                ("lags_hours", json.dumps(self.lags_hours)),
                ("lag_tolerance", str(self.lag_tolerance)),
                ("local_bins", str(self.local_bins)),
                ("durations_hours", json.dumps(self.durations_hours)),
                ("min_bins", str(self.min_bins)),
                ("min_coverage", str(self.min_coverage)),
                ("exclude_nonconverged", str(self.exclude_nonconverged)),
                ("max_gap_days", str(self.max_gap_days)),
            ),
        )

    def __call__(self, curve: NumericalCurve) -> NoiseReport:
        # Fail explicitly if conversion to ppm or variance arithmetic overflows.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                return self._measure(curve)
            except (FloatingPointError, OverflowError) as exc:
                raise InvalidInput(
                    "Noise calculation exceeded numerical range"
                ) from exc

    def _measure(self, curve: NumericalCurve) -> NoiseReport:
        times = curve.times
        valid = np.ones(len(times), dtype=bool)
        boundaries = {0, len(times), *(s.start for s in curve.segments)}
        for fit in curve.detrending:
            boundaries.update(fit.segment_starts)
            valid[list(fit.skipped_indices)] = False
            valid[list(fit.masked_indices)] = False
            if self.exclude_nonconverged and fit.converged:
                valid &= np.asarray(fit.converged)
        gap = self.max_gap_days
        if (
            gap is None
            and not curve.segments
            and not curve.detrending
            and len(times) > 1
        ):
            gap = 5 * float(np.median(np.diff(times)))
        if gap is not None:
            boundaries.update(int(i) + 1 for i in np.flatnonzero(np.diff(times) > gap))
        ordered = sorted(boundaries)
        cadence_by_start = {
            s.start: s.report.observation.cadence_seconds for s in curve.segments
        }
        cadence = None
        segments = []
        for a, b in zip(ordered[:-1], ordered[1:], strict=True):
            cadence = cadence_by_start.get(a, cadence)
            segments.append(self._segment(curve, a, b, valid[a:b], cadence))
        parts = tuple(segments)
        pooled = tuple(
            alignment(
                self.offsets,
                tuple(_pool(h, parts, i, j) for j in range(len(self.offsets))),
            )
            for i, h in enumerate(self.durations_hours)
        )
        return NoiseReport(
            self.config,
            curve.normalization.config if curve.normalization else None,
            tuple(fit.config for fit in curve.detrending),
            parts,
            tuple(a.estimates[0] for a in pooled),
            tuple(map(int, np.flatnonzero(~valid))),
            pooled,
        )

    def _segment(
        self, curve: NumericalCurve, a: int, b: int, valid: Mask, cadence: float | None
    ) -> SegmentNoise:
        seconds = (curve.times[a:b] - curve.times[a]) * 86400
        spacing = np.diff(seconds)
        if cadence is None and spacing.size:
            cadence = float(np.median(spacing))
        residual = (curve.fluxes[a:b] - 1) * 1e6
        data = residual[valid]
        errors = curve.uncertainties
        variances = None if errors is None else (errors[a:b][valid] * 1e6) ** 2
        formal = (
            float(np.sqrt(np.mean(variances)))
            if variances is not None and data.size
            else None
        )
        pairs = valid[:-1] & valid[1:]
        if cadence is not None:
            pairs &= spacing <= 1.5 * cadence
        left, right = residual[:-1][pairs], residual[1:][pairs]
        correlation = difference = None
        if len(left) >= 2:
            difference = _mad(right - left) / sqrt(2)
            if np.ptp(left) > 0 and np.ptp(right) > 0:
                correlation = float(np.corrcoef(left, right)[0, 1])
        aligned = tuple(
            self._aligned(h, seconds, valid, data, cadence, variances)
            for h in self.durations_hours
        )
        return SegmentNoise(
            a,
            b,
            cadence,
            len(data),
            len(left),
            float(np.sqrt(np.mean(data**2))) if data.size else None,
            float(data.std(ddof=1)) if len(data) > 1 else None,
            _mad(data) if len(data) > 1 else None,
            difference,
            correlation,
            formal,
            tuple(d.estimates[0] for d in aligned),
            aligned,
            tuple(
                lag_correlation(seconds[valid], data, h, self.lag_tolerance)
                for h in self.lags_hours
            ),
            self._local(curve, a, seconds, valid, residual, cadence),
            min(1.0, len(data) * cadence / (seconds[-1] + cadence))
            if cadence
            else float(len(data)),
        )

    def _local(
        self,
        curve: NumericalCurve,
        a: int,
        seconds: Vector,
        valid: Mask,
        residual: Vector,
        cadence: float | None,
    ) -> tuple[LocalNoiseEstimate, ...]:
        """Anchor every block to the segment clock, including incomplete tails."""
        errors = curve.uncertainties
        times = curve.times
        local = []
        if self.local_bins is not None:
            for h in self.durations_hours:
                span = self.local_bins * h * 3600
                groups = np.floor((seconds + _TIME_EPS) / span)
                cuts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(seconds)]
                for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                    mask = valid[lo:hi]
                    values = residual[lo:hi][mask]
                    origin = groups[lo] * span
                    local_times = seconds[lo:hi] - origin
                    local_var = (
                        None
                        if errors is None
                        else (errors[a + lo : a + hi][mask] * 1e6) ** 2
                    )
                    local.append(
                        LocalNoiseEstimate(
                            int(a + lo),
                            int(a + hi),
                            float(times[a + lo]),
                            float(times[a + hi - 1]),
                            len(values),
                            _mad(values) if len(values) > 1 else None,
                            self._aligned(
                                h, local_times, mask, values, cadence, local_var, span
                            ),
                        )
                    )
        return tuple(local)

    def _aligned(
        self,
        hours: float,
        seconds: Vector,
        valid: Mask,
        data: Vector,
        cadence: float | None,
        variances: Vector | None,
        limit: float = float("inf"),
    ) -> AlignmentDiagnostics:
        return alignment(
            self.offsets,
            tuple(
                self._duration(
                    hours, seconds, valid, data, cadence, variances, offset, limit
                )
                for offset in self.offsets
            ),
        )

    def _duration(
        self,
        hours: float,
        seconds: Vector,
        valid: Mask,
        data: Vector,
        cadence: float | None,
        variances: Vector | None,
        offset: float,
        limit: float,
    ) -> DurationNoise:
        width = hours * 3600
        if cadence is None or width + _TIME_EPS < cadence or not data.size:
            return DurationNoise(hours, 0, 0, None, None, None, None)
        # Anchor to the original segment start even when that row is masked.
        # Only allocate bins that have observations, even for long gaps.
        ids = np.floor((seconds[valid] + _TIME_EPS) / width - offset)
        labels, first, counts = np.unique(ids, return_index=True, return_counts=True)
        complete = (labels >= 0) & (
            (labels + 1 + offset) * width
            <= min(limit, seconds[-1] + cadence) + _TIME_EPS
        )
        keep = complete & (counts * cadence + _TIME_EPS >= self.min_coverage * width)
        sizes = counts[keep]
        bins = len(sizes)
        samples = int(sizes.sum())
        if bins < self.min_bins:
            return DurationNoise(hours, bins, samples, None, None, None, None)
        # Remove a common offset before summing to avoid spurious variance
        # for a constant series in bins of unequal size.
        centered = data - np.median(data)
        means = np.add.reduceat(centered, first)[keep] / sizes
        # Use the same observations for both sides of the comparison.
        selected = centered[np.repeat(keep, counts)]
        white = float(selected.std(ddof=1) * np.sqrt(np.mean(1 / sizes)))
        formal = None
        if variances is not None:
            # Variance of an unweighted mean under independent measurement errors.
            formal = float(
                np.sqrt(np.mean(np.add.reduceat(variances, first)[keep] / sizes**2))
            )
        return _comparison(
            hours, bins, samples, float(means.std(ddof=1)), white, formal, _mad(means)
        )
