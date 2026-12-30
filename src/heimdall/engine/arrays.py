"""Read-only numerical storage for a single pipeline input."""

from copy import copy
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    InvalidInput,
    LightCurve,
    NormalizationMetadata,
    NormalizedSegment,
)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class NumericalCurve:
    """Share immutable buffers while isolating each caller's array metadata."""

    normalization: NormalizationMetadata | None = field(repr=False)
    _times: bytes = field(repr=False)
    _fluxes: bytes = field(repr=False)
    _uncertainties: bytes | None = field(repr=False)
    _quality: bytes | None = field(repr=False)

    def __init__(self, curve: LightCurve) -> None:
        object.__setattr__(self, "normalization", curve.normalization)
        object.__setattr__(
            self, "_times", np.asarray(curve.times, dtype=np.float64).tobytes()
        )
        object.__setattr__(
            self, "_fluxes", np.asarray(curve.fluxes, dtype=np.float64).tobytes()
        )
        errors = (
            None
            if curve.uncertainties is None
            else np.asarray(curve.uncertainties, dtype=np.float64).tobytes()
        )
        flags = (
            None
            if curve.quality is None
            else np.asarray(curve.quality, dtype=np.uint64).tobytes()
        )
        object.__setattr__(self, "_uncertainties", errors)
        object.__setattr__(self, "_quality", flags)

    @property
    def segments(self) -> tuple[NormalizedSegment, ...]:
        return self.normalization.segments if self.normalization else ()

    def with_fluxes(self, fluxes: tuple[float, ...]) -> "NumericalCurve":
        """Replace only flux, retaining the same samples, errors and provenance."""
        values = np.asarray(fluxes, dtype=np.float64)
        if values.shape != self.times.shape or not np.isfinite(values).all():
            raise InvalidInput("Expected one finite flux per existing sample")
        # All other fields are immutable, so the new snapshot shares their storage.
        result = copy(self)
        object.__setattr__(result, "_fluxes", values.tobytes())
        return result

    # Read-only arrays still have mutable shape metadata. Each access gets
    # a fresh view so a stage cannot change the next stage's column layout.
    @property
    def times(self) -> NDArray[np.float64]:
        return np.frombuffer(self._times, dtype=np.float64)

    @property
    def fluxes(self) -> NDArray[np.float64]:
        return np.frombuffer(self._fluxes, dtype=np.float64)

    @property
    def uncertainties(self) -> NDArray[np.float64] | None:
        if self._uncertainties is None:
            return None
        return np.frombuffer(self._uncertainties, dtype=np.float64)

    @property
    def quality(self) -> NDArray[np.uint64] | None:
        if self._quality is None:
            return None
        return np.frombuffer(self._quality, dtype=np.uint64)
