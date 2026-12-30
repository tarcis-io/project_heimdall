"""One immutable numerical snapshot per pipeline input."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from heimdall.core import LightCurve


def _floats(values: tuple[float, ...]) -> NDArray[np.float64]:
    # A bytes backing store prevents callers from enabling writes again.
    return np.frombuffer(
        np.asarray(values, dtype=np.float64).tobytes(), dtype=np.float64
    )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class NumericalCurve:
    times: NDArray[np.float64]
    fluxes: NDArray[np.float64]
    uncertainties: NDArray[np.float64] | None
    quality: NDArray[np.uint64] | None

    def __init__(self, curve: LightCurve) -> None:
        object.__setattr__(self, "times", _floats(curve.times))
        object.__setattr__(self, "fluxes", _floats(curve.fluxes))
        errors = None if curve.uncertainties is None else _floats(curve.uncertainties)
        flags = None
        if curve.quality is not None:
            data = np.asarray(curve.quality, dtype=np.uint64).tobytes()
            flags = np.frombuffer(data, dtype=np.uint64)
        object.__setattr__(self, "uncertainties", errors)
        object.__setattr__(self, "quality", flags)
