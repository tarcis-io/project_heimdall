"""Compare independent preprocessing paths without choosing a detection input."""

from dataclasses import dataclass
from statistics import pstdev

from heimdall.core import InvalidInput, NoiseReport

from .arrays import NumericalCurve
from .detrending import Detrender
from .multiscale import DEFAULT_FAMILIES, DurationFamily, ScaleResult, detrend_scales
from .noise import NoiseCharacterizer


@dataclass(frozen=True, slots=True)
class ConfigurationEvaluation:
    scale: ScaleResult
    noise: NoiseReport
    skipped_fraction: float
    excluded_fraction: float
    unconverged_fraction: float
    fallback_fraction: float
    edge_fraction: float
    segment_dispersion_ppm: tuple[float | None, ...]


@dataclass(frozen=True, slots=True)
class DetrendingEvaluation:
    original: NumericalCurve
    original_noise: NoiseReport
    configurations: tuple[ConfigurationEvaluation, ...]


_DEFAULT_NOISE = NoiseCharacterizer()


def evaluate_detrending(
    curve: NumericalCurve,
    strategies: tuple[Detrender, ...],
    noise: NoiseCharacterizer = _DEFAULT_NOISE,
    families: tuple[DurationFamily, ...] = DEFAULT_FAMILIES,
) -> DetrendingEvaluation:
    """Apply each strategy to each distinct family width on the original curve."""
    if not strategies:
        raise InvalidInput("Supply at least one strategy")
    results = []
    n = len(curve.times)
    for stage in strategies:
        for scale in detrend_scales(curve, stage, families).scales:
            fit = scale.curve.detrending[-1]
            report = noise(scale.curve)
            unconverged = sum(
                it > 0 and not ok
                for it, ok in zip(fit.iterations, fit.converged, strict=True)
            )
            dispersion = []
            for index in range(len(report.alignments)):
                centers = [
                    segment.alignments[index].precision_ppm
                    for segment in report.segments
                ]
                measured = [v for v in centers if v is not None]
                dispersion.append(pstdev(measured) if len(measured) > 1 else None)
            results.append(
                ConfigurationEvaluation(
                    scale,
                    report,
                    len(fit.skipped_indices) / n,
                    len(report.excluded_indices) / n,
                    unconverged / n,
                    len(fit.fallbacks) / n,
                    len(fit.edge_indices) / n,
                    tuple(dispersion),
                )
            )
    return DetrendingEvaluation(curve, noise(curve), tuple(results))
