"""Conditional primary-depth fit with overlapping transits as nuisance columns."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    InvalidInput,
    LightCurve,
    MultiSignalConfig,
    RecoveredSignal,
    SignalTransferDiagnostics,
    TransitCandidate,
    TransitShape,
)

from ..detection.templates import IntegratedTemplates, Vector
from .removal import _scatter, _subset
from .support import _phase


class PreservationStrategy(Protocol):
    def factors(
        self,
        curve: LightCurve,
        target: RecoveredSignal,
        peers: tuple[tuple[TransitCandidate, float], ...],
    ) -> tuple[float, ...] | None: ...


@dataclass(frozen=True, slots=True)
class JointDepthCorrection:
    """Return a primary-only divisor. Overlapping signals remain in the data."""

    def factors(
        self,
        curve: LightCurve,
        target: RecoveredSignal,
        peers: tuple[tuple[TransitCandidate, float], ...] = (),
    ) -> tuple[float, ...] | None:
        profile = target.assessment.source.original.evidence.profile
        if target.supported_cycles < 3 or not profile or not target.assessment.selected:
            return None
        t = np.asarray(curve.times)
        exposure = np.full(
            len(t), (profile.source.source.fit.config.exposure_seconds or 0.0) / 3600
        )
        if curve.normalization and not exposure.any():
            for seg in curve.normalization.segments:
                exposure[seg.start : seg.stop] = (
                    seg.report.observation.exposure_seconds / 3600
                )
        if np.any(exposure <= 0):
            return None
        templates = IntegratedTemplates()
        signals = ((target.candidate, target.duration_hours), *peers)
        columns = [
            templates.evaluate(TransitShape.TRAPEZOID, _phase(t, x) * 24, h, exposure)
            for x, h in signals
        ]
        window = abs(_phase(t, target.candidate)) * 24 < 2 * target.duration_hours
        # Fit continuum plus all templates present around primary events.
        design = np.column_stack(
            [np.ones(len(t)), columns[0], *(c for c in columns[1:] if c[window].any())]
        )[window]
        scale = (
            np.asarray(curve.uncertainties)[window]
            if curve.uncertainties
            else np.ones(len(design))
        )
        params, _, rank, singular = np.linalg.lstsq(
            design / scale[:, None],
            np.asarray(curve.fluxes)[window] / scale,
            rcond=None,
        )
        if (
            rank < len(params)
            or singular[-1] < singular[0] * 1e-6
            or params[0] <= 0
            or not 0 < -params[1] / params[0] <= 0.2
        ):
            return None
        return tuple(map(float, 1 + columns[0] * params[1] / params[0]))

    def correct(
        self,
        curve: LightCurve,
        target: RecoveredSignal,
        peers: tuple[tuple[TransitCandidate, float], ...],
        settings: MultiSignalConfig,
    ) -> LightCurve | None:
        """Propose a full-cadence residual, preserving uncertainty and provenance.

        Use the original masked path for explicitly protected intervals.
        """
        factors = self.factors(curve, target, peers)
        if (
            not factors
            or settings.removal.protected
            or min(factors) < settings.removal.minimum_factor
            or len(curve.times) < settings.minimum_samples
        ):
            return None
        divisor = np.asarray(factors)
        y = np.asarray(curve.fluxes)
        corrected = y / divisor
        distance = (
            abs(_phase(np.asarray(curve.times), target.candidate))
            * 24
            / target.duration_hours
        )
        center = distance <= 0.5
        shoulder = (distance > 0.75) & (distance < 1.5)
        if not center.any() or not shoulder.any():
            return None
        baseline = float(np.median(y[shoulder]))
        before = baseline - float(y[center].mean())
        after = baseline - float(corrected[center].mean())
        if (
            before <= 0
            or after < -0.5 * before
            or abs(after) > before * (1 - settings.minimum_improvement)
            or _scatter(corrected) > settings.maximum_noise_ratio * _scatter(y)
        ):
            return None
        return _subset(curve, np.ones(len(y), bool), divisor)


def _depth(y: Vector, center: NDArray[np.bool_], side: NDArray[np.bool_]) -> float:
    return float(np.median(y[side]) - np.mean(y[center])) * 1e6


def measure_transfer(
    times: Vector,
    before: tuple[Vector, Vector],
    after: tuple[Vector, Vector],
    retained: tuple[int, ...],
    box: TransitCandidate,
    hours: float,
) -> SignalTransferDiagnostics:
    """Each pair is (injected, control) on the original grid, including unused rows."""
    if not (
        times.ndim == 1
        and len(times) > 0
        and np.all(np.diff(times) > 0)
        and np.isfinite(times).all()
        and 0 < hours < box.period_days * 24
        and all(
            y.shape == times.shape and np.isfinite(y).all() for y in (*before, *after)
        )
        and tuple(sorted(set(retained))) == retained
        and all(0 <= i < len(times) for i in retained)
    ):
        raise InvalidInput(
            "Expected finite paired observations on one ordered cadence grid"
        )
    phase = abs(_phase(times, box)) * 24 / hours
    keep = np.zeros(len(times), bool)
    keep[list(retained)] = True
    inside = phase <= 0.25
    center = inside & keep
    side = (phase >= 0.8) & (phase <= 1.6) & keep
    cycles = np.rint((times - box.epoch_bjd_tdb) / box.period_days)
    events = np.intersect1d(cycles[center], cycles[side])
    lost = 1 - float(center.sum()) / max(1, int(inside.sum()))
    if len(events) < 2:
        return SignalTransferDiagnostics(
            None, None, None, None, len(events), lost, None, "insufficient_support"
        )
    valid = np.isin(cycles, events)

    def delta(pair: tuple[Vector, Vector], use: NDArray[np.bool_]) -> float:
        return _depth(pair[0], use & center, use & side) - _depth(
            pair[1], use & center, use & side
        )

    a, b = delta(before, valid), delta(after, valid)
    shift = (
        float(np.median(after[1][side & valid]) - np.median(before[1][side & valid]))
        * 1e6
    )
    denominators = np.array([delta(before, valid & (cycles != n)) for n in events])
    if a <= 1e-6 or min(denominators) <= 1e-6:
        return SignalTransferDiagnostics(
            a, b, None, None, len(events), lost, shift, "unstable_reference"
        )
    estimates = (
        np.array([delta(after, valid & (cycles != n)) for n in events]) / denominators
    )
    error = float(np.std(estimates) * np.sqrt(len(events) - 1))
    return SignalTransferDiagnostics(
        a, b, b / a, error, len(events), lost, shift, "measured"
    )
