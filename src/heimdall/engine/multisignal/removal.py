"""Conditional corrections on normalized flux and immutable cadence mappings."""

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    LightCurve,
    RecoveredSignal,
    RemovalMode,
    ResidualDiagnostics,
    Severity,
    SignalRemovalConfig,
    SignalRemovalResult,
)

from ..arrays import NumericalCurve
from ..modeling import AnnularTransit
from ..modeling.transit import Vector
from ..noise import NoiseCharacterizer


class SignalRemovalStrategy(Protocol):
    def remove(
        self,
        curve: LightCurve,
        indices: tuple[int, ...],
        signal: RecoveredSignal,
        settings: SignalRemovalConfig,
    ) -> SignalRemovalResult | None: ...


def _subset(curve: LightCurve, keep: NDArray[np.bool_], factor: Vector) -> LightCurve:
    """Reindex output segments while keeping native source rows and reports."""
    meta = curve.normalization
    if meta:
        segments = []
        start = 0
        for seg in meta.segments:
            rows = tuple(
                i
                for i, k in zip(
                    seg.source.indices, keep[seg.start : seg.stop], strict=True
                )
                if k
            )
            if rows:
                segments.append(
                    replace(seg, start=start, source=replace(seg.source, indices=rows))
                )
                start += len(rows)
        meta = replace(meta, segments=tuple(segments))
    y = np.asarray(curve.fluxes)[keep] / factor[keep]
    errors = (
        None
        if curve.uncertainties is None
        else tuple(np.asarray(curve.uncertainties)[keep] / factor[keep])
    )
    quality = (
        None
        if curve.quality is None
        else tuple(q for q, k in zip(curve.quality, keep, strict=True) if k)
    )
    return LightCurve(
        tuple(np.asarray(curve.times)[keep]), tuple(y), errors, quality, meta
    )


def _scatter(y: Vector) -> float:
    return max(1e-12, float(np.median(abs(np.diff(y)))))


@dataclass(frozen=True, slots=True)
class SignalRemover:
    """Mask weakly constrained geometry. Divide only by positive relative models."""

    def remove(
        self,
        curve: LightCurve,
        indices: tuple[int, ...],
        signal: RecoveredSignal,
        settings: SignalRemovalConfig,
    ) -> SignalRemovalResult | None:
        row = signal.assessment.source
        profile = row.original.evidence.profile
        if profile is None or signal.supported_cycles < 3:
            return None
        fit = profile.source.source.fit
        cfg = fit.config
        t = np.asarray(curve.times)
        y = np.asarray(curve.fluxes)
        seconds = np.full(len(t), cfg.exposure_seconds or 0.0, float)
        if curve.normalization and not cfg.exposure_seconds:
            for seg in curve.normalization.segments:
                seconds[seg.start : seg.stop] = seg.report.observation.exposure_seconds
        if np.any(seconds <= 0):
            return None
        x = signal.candidate
        half = seconds / 172800
        radius = signal.duration_hours / 48
        dt = t - x.epoch_bjd_tdb
        distance = abs(dt - x.period_days * np.rint(dt / x.period_days))
        inside = distance < radius + half
        protected = np.zeros(len(t), bool)
        for left, right in settings.protected:
            protected |= (t + half >= left) & (t - half <= right)
        mode = settings.mode
        reliable = bool(
            profile.source.prediction
            and fit.solution
            and not fit.solution.warnings
            and fit.solution.rms_ppm <= fit.solution.box_rms_ppm
            and cfg.samples > 1
            and not any(
                f.severity in (Severity.MAJOR, Severity.BLOCK)
                for f in row.evidence.flags
            )
        )
        if mode == RemovalMode.HYBRID:
            mode = RemovalMode.PHYSICAL if reliable else RemovalMode.MASK
        factor = np.ones(len(t))
        keep = np.ones(len(t), bool)
        if mode == RemovalMode.MASK:
            keep = (distance >= settings.mask_width * radius + half) | protected
        elif mode == RemovalMode.BOX:
            overlap = np.minimum(distance + half, radius) - np.maximum(
                distance - half, -radius
            )
            factor -= x.fractional_depth * np.clip(overlap / (2 * half), 0, 1)
        else:
            if not reliable or not fit.solution:
                return None
            orbit = fit.solution.orbit
            factor = AnnularTransit().evaluate(
                orbit,
                t - orbit.epoch_bjd_tdb,
                seconds,
                cfg.limb,
                cfg.dilution,
                cfg.samples,
            )
        factor[protected] = 1.0
        affected = (~keep) | (factor != 1)
        shoulder = (
            (distance > 1.5 * radius + half) & (distance < 3 * radius) & ~protected
        )
        use = inside & ~protected
        if (
            not np.all(
                np.isfinite(factor)
                & (factor >= settings.minimum_factor)
                & (factor <= 1)
            )
            or int(keep.sum()) < 3
            or not affected.any()
            or not shoulder.any()
            or not use.any()
        ):
            return None
        base = float(np.median(y[shoulder]))
        before = base - float(np.mean(y[use]))
        if before <= 0:
            return None
        corrected = y[use] / factor[use]
        depth = base - float(np.mean(corrected))
        masked = mode == RemovalMode.MASK
        residual = _subset(curve, keep, factor)
        noise = NoiseCharacterizer()
        stats = ResidualDiagnostics(
            noise(NumericalCurve(curve)),
            noise(NumericalCurve(residual)),
            _scatter(np.asarray(residual.fluxes)) / _scatter(y),
            float(keep.mean()),
            before * 1e6,
            None if masked else depth * 1e6,
            1.0 if masked else 1.0 - abs(depth) / before,
            not masked and depth < -0.5 * before,
            int((protected & inside).sum()),
        )
        return SignalRemovalResult(
            mode,
            residual,
            tuple(i for i, k in zip(indices, keep, strict=True) if k),
            tuple(i for i, k in zip(indices, affected, strict=True) if k),
            tuple(map(float, factor[affected])),
            stats,
        )
