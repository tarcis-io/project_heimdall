"""Finite-exposure deficit templates. Times are offsets in hours."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from heimdall.core import TransitShape

type Vector = NDArray[np.float64]


class TransitTemplateStrategy(Protocol):
    def evaluate(
        self, shape: TransitShape, offset: Vector, hours: float, exposure: Vector
    ) -> Vector: ...


def _disk(x: Vector) -> Vector:
    """Overlap of a uniform unit star and a radius 0.1 disk at impact 1."""
    z = np.minimum(np.sqrt(1 + 0.21 * x * x), 1.1)
    a = np.arccos(np.clip((z * z + 0.99) / (2 * z), -1.0, 1.0))
    b = np.arccos(np.clip((z * z - 0.99) / (0.2 * z), -1.0, 1.0))
    return np.asarray(np.maximum(0, a + 0.01 * b - z * np.sin(a)))


@dataclass(frozen=True, slots=True)
class IntegratedTemplates:
    def evaluate(
        self, shape: TransitShape, offset: Vector, hours: float, exposure: Vector
    ) -> Vector:
        x = 2 * offset / hours
        half = exposure / hours
        left, right = np.maximum(-1, x - half), np.minimum(1, x + half)
        span = np.maximum(0.0, right - left)
        if shape == TransitShape.BOX:
            return np.asarray(span / (2 * half))
        if shape == TransitShape.PHYSICAL:
            # Eight midpoint samples on the in-contact part of each exposure.
            u = left[..., None] + span[..., None] * ((np.arange(8) + 0.5) / 8)
            return np.asarray(
                _disk(u).mean(axis=-1) * span / (2 * half * _disk(np.array([0.0]))[0])
            )
        if shape == TransitShape.ROUNDED:
            return np.asarray(
                span * (1 - (left**2 + left * right + right**2) / 3) / (2 * half)
            )
        flat = 0.5 if shape == TransitShape.TRAPEZOID else 0.0

        # Integral of a unit plateau followed by linear ingress/egress.
        def primitive(t: Vector) -> Vector:
            return np.asarray(
                t - np.sign(t) * np.maximum(abs(t) - flat, 0) ** 2 / (2 * (1 - flat))
            )

        return np.asarray(
            np.where(span > 0, (primitive(right) - primitive(left)) / (2 * half), 0.0)
        )
