"""Light-curve computations independent of transport and scheduling."""

from statistics import fmean

from heimdall.core import LightCurve


def mean_flux(curve: LightCurve) -> float:
    return fmean(curve.fluxes)
