"""Convert incoming observations to domain objects."""

from collections.abc import Iterable

from heimdall.core import LightCurve


def prepare_curve(times: Iterable[float], fluxes: Iterable[float]) -> LightCurve:
    return LightCurve(tuple(times), tuple(fluxes))
