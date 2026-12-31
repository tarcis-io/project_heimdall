"""Convert quality-selected native observations to dimensionless relative flux."""

from dataclasses import dataclass, replace
from math import isfinite
from statistics import median
from typing import Protocol

from heimdall.core import (
    AnalysisConfig,
    InvalidInput,
    LightCurve,
    NormalizationMetadata,
    NormalizedLightCurve,
    NormalizedSegment,
    ObservationSegment,
    QualityReport,
    SegmentPolicy,
)


class NormalizationStrategy(Protocol):
    @property
    def config(self) -> AnalysisConfig: ...

    def estimate_scale(self, fluxes: tuple[float, ...]) -> float: ...


@dataclass(frozen=True, slots=True)
class MedianNormalization:
    config = AnalysisConfig("segment-median", "1.0.0")

    def estimate_scale(self, fluxes: tuple[float, ...]) -> float:
        return median(fluxes)


_DEFAULT_STRATEGY = MedianNormalization()
_DEFAULT_POLICY = SegmentPolicy()


def normalize(
    report: QualityReport,
    *additional: QualityReport,
    policy: SegmentPolicy = _DEFAULT_POLICY,
    strategy: NormalizationStrategy = _DEFAULT_STRATEGY,
) -> NormalizedLightCurve:
    """Scale each gap-delimited segment independently, then join in time order.

    Keep sector and quarter boundaries even when there is no intervening gap.
    Each input must describe the same target and flux column.
    """
    settings = strategy.config
    first = report.observation
    parts: list[tuple[QualityReport, ObservationSegment]] = []
    for product in (report, *additional):
        raw = product.observation
        if raw.target != first.target or raw.flux_column != first.flux_column:
            raise InvalidInput("Cannot combine different targets or flux columns")
        if not product.segments:
            raise InvalidInput(f"No usable observations in {raw.provenance.source}")
        parts.extend((product, segment) for segment in product.segments)

    parts.sort(
        key=lambda item: item[0].observation.rows[item[1].indices[0]].time_bjd_tdb
    )
    times: list[float] = []
    fluxes: list[float] = []
    errors: list[float] = []
    flags: list[int] = []
    segments: list[NormalizedSegment] = []
    for product, segment in parts:
        rows = product.rows(segment)
        if times and rows[0].time_bjd_tdb <= times[-1]:
            raise InvalidInput("Overlapping segments cannot be combined")
        values = tuple(row.flux for row in rows)
        scale = float(strategy.estimate_scale(values))
        if not isfinite(scale) or scale <= 0:
            raise InvalidInput(
                f"Expected a positive finite scale for {settings.algorithm} in {product.observation.provenance.source} "
                f"at row {segment.indices[0]}"
            )
        segments.append(
            NormalizedSegment(
                len(times), median(values), segment, product, policy, scale
            )
        )
        for row in rows:
            times.append(row.time_bjd_tdb)
            fluxes.append(row.flux / scale)
            flags.append(row.quality)
            if row.error is not None:
                errors.append(row.error / scale)

    if errors and len(errors) != len(times):
        raise InvalidInput(
            "Uncertainties must be present for all retained rows or none"
        )
    config = replace(
        settings,
        parameters=settings.parameters
        + (
            ("min_samples", str(policy.min_samples)),
            ("min_duration_seconds", str(float(policy.min_duration_seconds))),
        ),
    )
    curve = LightCurve(
        tuple(times),
        tuple(fluxes),
        tuple(errors) or None,
        tuple(flags),
        normalization=NormalizationMetadata(config, tuple(segments)),
    )
    return NormalizedLightCurve(curve)
