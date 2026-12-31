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
    TrendEstimate,
)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class NumericalCurve:
    """Share immutable buffers while isolating each caller's array metadata."""

    detrending: tuple[TrendEstimate, ...]
    normalization: NormalizationMetadata | None = field(repr=False)
    _times: bytes = field(repr=False)
    _fluxes: bytes = field(repr=False)
    _uncertainties: bytes | None = field(repr=False)
    _quality: bytes | None = field(repr=False)

    def __init__(self, curve: LightCurve) -> None:
        object.__setattr__(self, "detrending", ())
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

    def remove_trend(self, estimate: TrendEstimate) -> "NumericalCurve":
        """Divide flux and measurement errors by the same fixed local baseline."""
        trend = np.asarray(estimate.trend, dtype=np.float64)
        if trend.shape != self.times.shape or not np.all(
            np.isfinite(trend) & (trend > 0)
        ):
            raise InvalidInput("Expected one positive finite trend value per sample")
        result = copy(self)
        with np.errstate(over="ignore", under="ignore"):
            flux = self.fluxes / trend
            if not np.isfinite(flux).all():
                raise InvalidInput("Nonfinite detrended flux")
            object.__setattr__(result, "_fluxes", flux.tobytes())
            if self.uncertainties is not None:
                errors = self.uncertainties / trend
                if not np.all(np.isfinite(errors) & (errors > 0)):
                    raise InvalidInput("Invalid detrended uncertainty")
                object.__setattr__(result, "_uncertainties", errors.tobytes())
        object.__setattr__(result, "detrending", (*self.detrending, estimate))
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
