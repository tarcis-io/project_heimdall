"""Exposure-averaged occultation of a radially symmetric stellar disk."""

from functools import lru_cache
from typing import Protocol

import numpy as np
import scipy  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.special import roots_legendre  # type: ignore[import-untyped]

from heimdall.core import CircularTransit, InvalidInput, QuadraticLimbDarkening

type Vector = NDArray[np.float64]


class TransitModel(Protocol):
    @property
    def identity(self) -> str: ...

    def evaluate(
        self,
        orbit: CircularTransit,
        offsets_days: Vector,
        exposure_seconds: Vector,
        limb: QuadraticLimbDarkening,
        dilution: float,
        samples: int,
    ) -> Vector:
        """Offsets are relative to inferior conjunction, exposures centered on each row."""
        ...


@lru_cache(maxsize=128)
def _nodes(order: int) -> tuple[Vector, Vector]:
    x, w = roots_legendre(order)
    return x, w / 2


# Smooth the square-root singularities at the two ends of the partial annuli.
_x, _w = _nodes(24)
_RADII = (1 + np.sin(np.pi * _x / 2)) / 2
_WEIGHTS = _w * np.pi / 2 * np.cos(np.pi * _x / 2)


def _loss(z: Vector, k: float, limb: QuadraticLimbDarkening) -> Vector:
    a, b, c = 1 - limb.u1 - limb.u2, limb.u1 + 2 * limb.u2, -limb.u2
    # Integrate completely covered central rings analytically.
    f2 = np.maximum(k - z, 0) ** 2
    full = a * f2 + 2 * b / 3 * (1 - (1 - f2) ** 1.5) + c * (f2 - f2**2 / 2)
    lo = np.abs(z - k)
    width = np.minimum(1, z + k) - lo
    r = lo[:, None] + width[:, None] * _RADII
    mu = np.sqrt(np.maximum(0, 1 - r * r))
    # At z=0 the partial interval has zero width.
    cosine = (r * r + (z * z - k * k)[:, None]) / (
        2 * r * np.where(z == 0, 1, z)[:, None]
    )
    fraction = np.arccos(np.clip(cosine, -1, 1)) / np.pi
    partial = width * np.sum(
        _WEIGHTS * 2 * r * fraction * (a + mu * (b + c * mu)), axis=1
    )
    return np.asarray((full + partial) / (1 - limb.u1 / 3 - limb.u2 / 6))


class AnnularTransit:
    identity = f"annular-1.0-gl24/scipy-{scipy.__version__}/numpy-{np.__version__}"

    def evaluate(
        self,
        orbit: CircularTransit,
        offsets_days: Vector,
        exposure_seconds: Vector,
        limb: QuadraticLimbDarkening,
        dilution: float,
        samples: int,
    ) -> Vector:
        if not (
            offsets_days.ndim == 1
            and exposure_seconds.shape == offsets_days.shape
            and np.isfinite(offsets_days).all()
            and np.isfinite(exposure_seconds).all()
            and np.all(exposure_seconds >= 0)
            and 0 <= dilution < 1
            and type(samples) is int
            and 1 <= samples <= 127
            and np.all(exposure_seconds <= orbit.period_days * 43200)
        ):
            raise InvalidInput("Invalid time, integration or dilution")
        x, w = _nodes(samples)
        flux = np.ones(len(offsets_days))
        period = orbit.period_days
        outer = orbit.duration_hours / 48
        k, b, a = orbit.radius_ratio, orbit.impact, orbit.scaled_axis
        inner = (
            period
            / (2 * np.pi)
            * np.arcsin(np.sqrt(max(0.0, (1 - k) ** 2 - b * b) / (a * a - b * b)))
        )
        contacts = np.array([-outer, -inner, inner, outer])
        step = max(1, 32768 // (5 * samples))
        for start in range(0, len(flux), step):
            rows = slice(start, start + step)
            # Split in fractional exposure coordinates. Zero exposure is a point
            # evaluation. Folding keeps all four contacts near the phase origin.
            center = offsets_days[rows]
            center = center - period * np.rint(center / period)
            half = exposure_seconds[rows] / 172800
            use = np.flatnonzero(abs(center) <= outer + half)
            t, h = center[use], half[use]
            cuts = np.clip(
                (contacts - t[:, None]) / np.where(h > 0, h, 1)[:, None], -1, 1
            )
            cuts[h == 0] = 1
            edges = np.pad(cuts, ((0, 0), (1, 1)), constant_values=(-1, 1))
            widths = np.diff(edges, axis=1) / 2
            i, j = np.nonzero(widths)
            scale = widths[i, j]
            dt = t[i, None] + h[i, None] * (
                edges[i, j, None] + scale[:, None] * (1 + x)
            )
            phase = dt * (2 * np.pi / period)
            z = np.hypot(a * np.sin(phase), b * np.cos(phase))
            inside = (np.cos(phase) > 0) & (z < 1 + k)
            loss = np.zeros_like(z)
            loss[inside] = _loss(z[inside], k, limb)
            integrated = np.bincount(
                i, scale * np.sum(loss * w, axis=1), minlength=len(use)
            )
            flux[start + use] -= (1 - dilution) * integrated
        return flux
