"""Single-signal BLS. Additional peaks are diagnostic alternatives."""

import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Protocol, runtime_checkable

import numpy as np
from astropy.timeseries import BoxLeastSquares  # type: ignore[import-untyped]
from numpy.typing import NDArray

from heimdall.core import (
    AnalysisConfig,
    BLSConfig,
    DataProvenance,
    DetectionPeak,
    DetectionResult,
    InvalidInput,
    NoiseReport,
    Periodogram,
    TransitCandidate,
)

from ..arrays import NumericalCurve
from ..evaluation import DetrendingEvaluation
from ..multiscale import DurationFamily
from .grid import period_grid

type Vector = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DetectionContext:
    curve: NumericalCurve
    noise: NoiseReport | None = None
    families: tuple[DurationFamily, ...] = ()
    sources: tuple[DataProvenance, ...] = ()


@runtime_checkable
class ContextDetector(Protocol):
    @property
    def config(self) -> AnalysisConfig: ...

    def search(self, context: DetectionContext) -> DetectionResult: ...


def harmonic_ratio(period: float, reference: float, tolerance: float) -> str | None:
    """Label small integer multiples and submultiples of the strongest peak."""
    for n in (2, 3, 4):
        if abs(period / (reference * n) - 1) <= tolerance:
            return f"{n}:1"
        if abs(period * n / reference - 1) <= tolerance:
            return f"1:{n}"
    return None


def _peaks(
    settings: BLSConfig,
    times: Vector,
    reference: float,
    periods: Vector,
    results: NDArray[np.float64],
) -> tuple[DetectionPeak, ...]:
    power, epochs, durations, depths, errors = results
    # Include grid endpoints and choose the first sample of a plateau.
    maxima = np.flatnonzero(
        (power > 0)
        & (power > np.r_[-np.inf, power[:-1]])
        & (power >= np.r_[power[1:], -np.inf])
    )
    peaks: list[DetectionPeak] = []
    for i in maxima[np.argsort(-power[maxima], kind="stable")]:
        period = float(periods[i])
        duration = float(durations[i])
        # Adjacent trials that drift by less than one box are one peak.
        if any(
            abs(period / p.candidate.period_days - 1) * times[-1] < duration
            for p in peaks
        ):
            continue
        # Count support at the same BJD precision used by event diagnostics.
        epoch = (reference + float(epochs[i] % period)) - reference
        cycles = np.rint((times - epoch) / period)
        inside = abs(times - epoch - cycles * period) < duration / 2
        events = len(np.unique(cycles[inside]))
        if events < settings.min_events or inside.all():
            continue
        candidate = TransitCandidate(period, reference + epoch, float(depths[i]))
        ratio = (
            harmonic_ratio(
                period, peaks[0].candidate.period_days, settings.harmonic_tolerance
            )
            if peaks
            else None
        )
        peaks.append(
            DetectionPeak(
                int(i),
                candidate,
                duration * 24,
                float(errors[i]),
                float(power[i]),
                events,
                int(inside.sum()),
                ratio,
            )
        )
        if len(peaks) == settings.max_peaks:
            break
    return tuple(peaks)


@dataclass(frozen=True, slots=True)
class BLSDetector:
    settings: BLSConfig = BLSConfig()

    @property
    def config(self) -> AnalysisConfig:
        return AnalysisConfig(
            "astropy-bls",
            "1.0.0",
            parameters=(
                ("astropy", version("astropy")),
                ("numpy", np.__version__),
                ("objective", "snr"),
                ("method", "fast"),
                *((k, json.dumps(v)) for k, v in asdict(self.settings).items()),
            ),
        )

    def detect(self, curve: NumericalCurve) -> tuple[TransitCandidate, ...]:
        return self.search(DetectionContext(curve)).candidates

    def search(self, context: DetectionContext) -> DetectionResult:
        curve = context.curve
        settings = self.settings
        ranges = tuple((f.min_hours, f.max_hours) for f in context.families)
        durations = tuple(
            h
            for h in settings.durations_hours
            if not ranges or any(a <= h <= b for a, b in ranges)
        )
        if not durations:
            raise InvalidInput(
                "Duration grid does not intersect the requested families"
            )
        keep = np.ones(len(curve.times), dtype=bool)
        for fit in curve.detrending:
            keep[list(fit.skipped_indices)] = False
        metadata = curve.normalization
        if context.noise is not None:
            excluded = context.noise.excluded_indices
            if (
                any(i < 0 or i >= len(keep) for i in excluded)
                or len(set(excluded)) != len(excluded)
                or context.noise.normalization
                != (metadata.config if metadata else None)
            ):
                raise InvalidInput("Incompatible noise metadata or sample indices")
            if context.noise.samples + len(context.noise.excluded_indices) != len(
                keep
            ) or context.noise.detrending != tuple(f.config for f in curve.detrending):
                raise InvalidInput("Noise report does not match the detection curve")
            keep[list(context.noise.excluded_indices)] = False
        if keep.sum() < 3:
            raise InvalidInput("Insufficient usable samples for BLS")
        t = curve.times[keep]
        reference = float(t[0])
        t -= reference
        y = curve.fluxes[keep]
        errors = curve.uncertainties
        periods = period_grid(settings, float(t[-1]), durations[0])
        sigma = None
        results = np.zeros((5, len(periods)))
        if np.ptp(y) > 0:
            if errors is None:
                # Equal weights on a common empirical scale, never unit-flux errors.
                sigma = float(
                    np.median(abs(y - np.median(y))) * 1.482602218505602
                ) or float(y.std())
                dy = np.full_like(y, sigma)
            else:
                dy = errors[keep]
            # Reject errors whose inverse variances cannot be accumulated safely.
            limits = np.finfo(float)
            if dy.min() <= np.sqrt(len(y) / limits.max) or dy.max() >= np.sqrt(
                limits.max
            ):
                raise InvalidInput("Uncertainty outside the supported BLS range")
            model = BoxLeastSquares(t, y, dy=dy)
            days = np.array(durations) / 24
            # Group periods that admit the same duration grid under the duty limit.
            counts = days.searchsorted(
                periods * settings.max_duty_cycle + 1e-12, side="right"
            )
            for count in np.unique(counts):
                select = counts == count
                fit = model.power(
                    periods[select],
                    days[:count],
                    objective="snr",
                    method="fast",
                    oversample=settings.phase_oversample,
                )
                results[:, select] = np.array(
                    [
                        fit.power,
                        fit.transit_time,
                        fit.duration,
                        fit.depth,
                        fit.depth_err,
                    ]
                )
            valid = (
                np.isfinite(results).all(axis=0)
                & (results[0] > 0)
                & (results[2] > 0)
                & (results[3] > 0)
                & (results[3] <= 1)
                & (results[4] > 0)
            )
            results[:, ~valid] = 0
        peaks = _peaks(settings, t, reference, periods, results)
        candidates = (
            (peaks[0].candidate,) if peaks and peaks[0].snr >= settings.min_snr else ()
        )
        return DetectionResult(
            self.config,
            Periodogram(
                tuple(map(float, periods)),
                tuple(map(float, results[0])),
                tuple(map(float, reference + results[1] % periods)),
            ),
            peaks,
            candidates,
            len(t),
            tuple(map(int, np.flatnonzero(~keep))),
            errors is not None,
            sigma,
            reference,
            float(t[-1]),
            durations,
            ranges,
            metadata.config if metadata else None,
            tuple(f.config for f in curve.detrending),
            context.noise.config if context.noise else None,
            metadata.sources if metadata else context.sources,
        )


def search_scales(
    evaluation: DetrendingEvaluation, detector: ContextDetector
) -> tuple[DetectionResult, ...]:
    """Search each independently detrended curve once, preserving input order."""
    return tuple(
        detector.search(
            DetectionContext(item.scale.curve, item.noise, item.scale.families)
        )
        for item in evaluation.configurations
    )
