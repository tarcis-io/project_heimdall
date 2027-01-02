"""Exposure-aware sensitivity and paired preprocessing transfer."""

from math import isfinite, sqrt

import numpy as np
from numpy.typing import NDArray

from heimdall.core import Detectability, InvalidInput

type Vector = NDArray[np.float64]


def measure_injection(
    radius_ratio: float,
    instantaneous: float,
    deficit: Vector,
    paired_difference: Vector,
    white: float,
    beta: float,
) -> Detectability:
    """Use fractional flux. Project the paired native-minus-injected residual
    onto the noiseless integrated template, retaining amplification and sign.
    """
    if not (
        0 < radius_ratio < 1
        and 0 < instantaneous <= 1
        and 0 < white
        and isfinite(white)
        and beta > 0
        and isfinite(beta)
        and deficit.ndim == 1
        and deficit.size
        and deficit.shape == paired_difference.shape
        and np.all(np.isfinite(paired_difference))
        and np.all((deficit >= 0) & (deficit <= 1))
    ):
        raise InvalidInput("Invalid sensitivity inputs")
    energy = float(deficit @ deficit)
    peak = float(deficit.max())
    snr = sqrt(energy) / white
    return Detectability(
        radius_ratio**2 * 1e6,
        instantaneous * 1e6,
        peak * 1e6,
        int(np.count_nonzero(deficit)),
        energy / peak**2 if peak else 0.0,
        snr,
        snr / max(1.0, beta),
        float(deficit @ paired_difference) / energy if energy else None,
    )
