"""Contact-aligned charts. Densities always refer to physical coordinates."""

from math import exp, log, sqrt

from heimdall.core import Coordinates, GeometryChart

from ..modeling.transit import Vector
from .coordinates import decode, encode


def forward(x: Vector, chart: GeometryChart) -> Vector:
    y = encode(x, Coordinates.DURATION)
    period, _, k, b, a = x[:5]
    y[3] = (1 - b) / k
    if chart == GeometryChart.CHORD:
        y[3] = sqrt((1 + k) ** 2 - b * b)
    if chart == GeometryChart.DENSITY:
        y[4] = 3 * log(a) - 2 * log(period)
    return y


def inverse(y: Vector, chart: GeometryChart) -> tuple[Vector, float]:
    if not (-100 < y[2] < 0 and y[0] > 0):
        raise ValueError("Outside chart")
    k = exp(y[2])
    b = 1 - k * y[3]
    scale = k
    if chart == GeometryChart.CHORD:
        if not 0 < y[3] < 1 + k:
            raise ValueError("Invalid chord")
        b = sqrt((1 + k) ** 2 - y[3] ** 2)
        scale = y[3] / b
    if chart == GeometryChart.DENSITY:
        x = y.copy()
        x[2:5] = k, b, exp((y[4] + 2 * log(y[0])) / 3)
        return x, log(k * scale * x[4] / 3)
    z = y.copy()
    z[3] = b / (1 + k)
    x, jac = decode(z, Coordinates.DURATION)
    return x, jac + log(scale / (1 + k))
