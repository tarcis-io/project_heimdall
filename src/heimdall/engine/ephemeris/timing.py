"""Profile a fixed exposure-integrated template against each local baseline."""

from dataclasses import replace
from typing import Protocol

import numpy as np

from heimdall.core import (
    CircularTransit,
    EventTiming,
    InvalidInput,
    PhysicalFitConfig,
    TimingConfig,
)

from ..arrays import NumericalCurve
from ..modeling.transit import AnnularTransit, Vector


class TransitTimingEstimator(Protocol):
    def __call__(
        self,
        curve: NumericalCurve,
        orbit: CircularTransit,
        config: PhysicalFitConfig,
        settings: TimingConfig,
    ) -> tuple[EventTiming, ...]: ...


class TimingUncertaintyEstimator(Protocol):
    def __call__(
        self, residual: Vector, influence: Vector, seed: int, settings: TimingConfig
    ) -> float: ...


def block_error(
    residual: Vector, influence: Vector, seed: int, settings: TimingConfig
) -> float:
    """Circular moving blocks of standardized residuals, linearized timing response."""
    rng = np.random.default_rng(seed)
    n = len(residual)
    size = min(settings.block_size, n // 2)
    start = rng.integers(n, size=(settings.bootstrap_draws, (n + size - 1) // size, 1))
    index = ((start + np.arange(size)) % n).reshape(settings.bootstrap_draws, -1)[:, :n]
    return float(np.std(residual[index] @ influence, ddof=1))


def _event(
    event: EventTiming,
    x: Vector,
    y: Vector,
    dy: Vector,
    grid: Vector,
    flux: Vector,
    duration: float,
    settings: TimingConfig,
    error: TimingUncertaintyEstimator,
) -> EventTiming:
    # A constant or linear additive continuum is profiled out at every shift.
    shifts = np.linspace(-0.25, 0.25, 81)
    template = np.interp(x[None, :] - shifts[:, None], grid, flux) / dy
    design = np.column_stack((1 / dy, x / dy))
    q = np.linalg.qr(design)[0]
    raw = (y / dy)[None, :] - template
    base = raw - (raw @ q[:, :1]) @ q[:, :1].T
    residual = base - (base @ q[:, 1:]) @ q[:, 1:].T
    chi = np.sum(residual**2, axis=1)
    j = int(chi.argmin())
    if j in (0, len(shifts) - 1):
        return replace(event, reason="shift_limit")
    derivative = (residual[j + 1] - residual[j - 1]) / (shifts[j + 1] - shifts[j - 1])
    info = float(derivative @ derivative)
    if info <= 1e-12:
        return replace(event, reason="flat_profile")
    influence = -derivative / info
    correction = float(influence @ residual[j])
    shift = float(shifts[j]) + correction
    r = residual[j] + correction * derivative
    null = y / dy
    null = null - q @ (q.T @ null)
    snr = float(np.sqrt(max(0.0, null @ null - r @ r)))
    if snr < settings.min_snr or abs(shift) > 0.25:
        return replace(event, reason="weak_or_unbounded", snr=snr)
    # Apply the same sub-grid refinement to the constant baseline comparison.
    k = int(np.clip(np.argmin(np.sum(base**2, axis=1)), 1, len(shifts) - 2))
    slope = (base[k + 1] - base[k - 1]) / (shifts[k + 1] - shifts[k - 1])
    constant = float(
        shifts[k]
        - np.clip(slope @ base[k] / max(1e-12, slope @ slope), -0.00625, 0.00625)
    )
    seconds = duration * 86400
    boot = error(
        r,
        influence * seconds,
        settings.seed + 2 * abs(event.cycle) + int(event.cycle < 0),
        settings,
    )
    return replace(
        event,
        observed=event.predicted + shift * duration,
        sigma_seconds=seconds / np.sqrt(info).item(),
        bootstrap_seconds=boot,
        baseline_shift_seconds=(constant - shift) * seconds,
        snr=snr,
    )


def measure_events(
    curve: NumericalCurve,
    orbit: CircularTransit,
    config: PhysicalFitConfig,
    settings: TimingConfig,
    *,
    error: TimingUncertaintyEstimator = block_error,
) -> tuple[EventTiming, ...]:
    """Each event needs both shoulders and a single native exposure duration."""
    t, dy = curve.times, curve.uncertainties
    duration = orbit.duration_hours / 24
    if (
        curve.detrending
        or dy is None
        or (not curve.segments and config.exposure_seconds is None)
    ):
        raise InvalidInput(
            "Timing needs original normalized flux, uncertainties and exposures"
        )
    cycles = np.rint((t - orbit.epoch_bjd_tdb) / orbit.period_days).astype(np.int64)
    start, stop = int(cycles.min()), int(cycles.max())
    if stop - start > 10000:
        raise InvalidInput("Too many orbital cycles")
    exposure = np.full(len(t), config.exposure_seconds or 0.0, dtype=float)
    if config.exposure_seconds is None:
        for seg in curve.segments:
            exposure[seg.start : seg.stop] = seg.report.observation.exposure_seconds
    grid = np.linspace(-1, 1, 801)
    templates: dict[float, Vector] = {}
    events = []
    for n in range(start, stop + 1):
        center = orbit.epoch_bjd_tdb + n * orbit.period_days
        lo, hi = np.searchsorted(t, [center - 1.5 * duration, center + 1.5 * duration])
        x = (t[lo:hi] - center) / duration
        before = int(sum(x < -0.8))
        after = int(sum(x > 0.8))
        inside = int(sum(abs(x) <= 0.5))
        event = EventTiming(n, center, inside, before, after, None)
        if (
            min(before, after) < 2
            or inside < 3
            or not np.all(exposure[lo:hi] == exposure[lo])
            or 3 * duration >= orbit.period_days
        ):
            events.append(replace(event, reason="insufficient_coverage"))
            continue
        exp = float(exposure[lo])
        if exp not in templates:
            templates[exp] = (
                AnnularTransit().evaluate(
                    orbit,
                    grid * duration,
                    np.full_like(grid, exp),
                    config.limb,
                    config.dilution,
                    config.samples,
                )
                - 1
            )
        events.append(
            _event(
                event,
                x,
                curve.fluxes[lo:hi] - 1,
                dy[lo:hi],
                grid,
                templates[exp],
                duration,
                settings,
                error,
            )
        )
    return tuple(events)
