"""Proposal coordinates with a density defined in physical units."""

from math import asin, exp, log, pi, sin, sqrt, tan

import numpy as np

from heimdall.core import Coordinates

from ..modeling.transit import Vector


def encode(x: Vector, kind: Coordinates) -> Vector:
    y = x.copy()
    if kind == Coordinates.PHYSICAL:
        return y
    _, _, k, b, a = x[:5]
    y[2:4] = log(k), b / (1 + k)
    if kind == Coordinates.NORMALIZED:
        return y
    chord = (1 + k) ** 2 - b * b
    y[4] = log(asin(sqrt(chord / (a * a - b * b))))
    if kind == Coordinates.CONTACT:
        y[3] = (b - 1 + k) / (1 - k if b < 1 - k else 2 * k)
    if kind == Coordinates.INGRESS:
        # Impact in units of the half chord. This determines the ratio
        # of inner to outer contact sines at fixed k and extends past grazing.
        y[3] = b / sqrt(chord)
    return y


def decode(y: Vector, kind: Coordinates) -> tuple[Vector, float]:
    """Return physical coordinates and log |dx/dy|. Reject invalid proposals."""
    if kind == Coordinates.PHYSICAL:
        return y, 0.0
    if y[2] >= 0 or y[2] < -350:
        raise ValueError("Invalid log radius")
    x = y.copy()
    k = exp(y[2])
    z = y[3]
    scale = 1 + k
    b = z * scale
    if kind == Coordinates.CONTACT:
        scale = 1 - k if z < 0 else 2 * k
        b = 1 - k + z * scale
    if kind == Coordinates.INGRESS:
        b /= np.hypot(1, z)
        scale /= np.hypot(1, z) ** 3
    x[2:4] = k, b
    jac = log(k * scale)
    if kind == Coordinates.NORMALIZED:
        return x, jac
    if not (0 <= b < 1 + k and -350 < y[4] < log(pi / 2)):
        raise ValueError("Invalid contact geometry")
    angle = exp(y[4])
    span = ((1 + k) ** 2 - b * b) / sin(angle) ** 2
    x[4] = sqrt(b * b + span)
    return x, jac + log(span * angle / (x[4] * tan(angle)))
