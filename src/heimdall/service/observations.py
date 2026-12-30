"""Convert incoming observations to domain objects."""

from collections.abc import Iterable

from heimdall.core import LightCurve


def prepare_curve(
    times: Iterable[float],
    fluxes: Iterable[float],
    *,
    uncertainties: Iterable[float] | None = None,
    quality: Iterable[int] | None = None,
) -> LightCurve:
    """Snapshot aligned columns without sorting, normalizing or inferring units."""
    return LightCurve(
        tuple(times),
        tuple(fluxes),
        None if uncertainties is None else tuple(uncertainties),
        None if quality is None else tuple(quality),
    )
