"""Job handlers for background processing."""

from heimdall.core import LightCurve
from heimdall.engine import mean_flux


def run_mean_flux_job(curve: LightCurve) -> float:
    return mean_flux(curve)
