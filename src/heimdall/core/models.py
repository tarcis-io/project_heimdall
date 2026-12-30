"""Immutable inputs and outputs. See docs/architecture.md for units."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from uuid import UUID

from .exceptions import InvalidInput
from .provenance import AnalysisConfig, DataProvenance, ExecutionMetadata


class Mission(StrEnum):
    TESS = "TESS"
    KEPLER = "Kepler"


@dataclass(frozen=True, slots=True)
class Target:
    mission: Mission
    catalog_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "catalog_id", self.catalog_id.strip())
        if not self.catalog_id:
            raise InvalidInput("Missing catalog identifier")


@dataclass(frozen=True, slots=True)
class LightCurve:
    """Aligned observations with strictly increasing BJD (TDB) timestamps."""

    times: tuple[float, ...]
    fluxes: tuple[float, ...]
    uncertainties: tuple[float, ...] | None = None
    quality: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        # Distinct input times can coincide at the precision used by the engine.
        object.__setattr__(self, "times", tuple(map(float, self.times)))
        object.__setattr__(self, "fluxes", tuple(map(float, self.fluxes)))
        count = len(self.times)
        if not count or len(self.fluxes) != count:
            raise InvalidInput(
                "Expected one flux per timestamp and at least one sample"
            )
        if not all(map(isfinite, self.times)) or not all(map(isfinite, self.fluxes)):
            raise InvalidInput("Times and fluxes must be finite")
        if any(self.times[i] <= self.times[i - 1] for i in range(1, count)):
            raise InvalidInput("Times must be strictly increasing")
        if self.uncertainties is not None:
            object.__setattr__(
                self, "uncertainties", tuple(map(float, self.uncertainties))
            )
            if len(self.uncertainties) != count or any(
                not isfinite(x) or x <= 0 for x in self.uncertainties
            ):
                raise InvalidInput("Expected one finite positive error per sample")
        if self.quality is not None:
            object.__setattr__(self, "quality", tuple(self.quality))
            if len(self.quality) != count or any(
                type(flag) is not int or not 0 <= flag < 2**64 for flag in self.quality
            ):
                raise InvalidInput(
                    "Expected one unsigned 64-bit quality mask per sample"
                )


@dataclass(frozen=True, slots=True)
class AnalysisRequest:
    job_id: UUID
    target: Target
    curve: LightCurve
    config: AnalysisConfig
    provenance: DataProvenance


@dataclass(frozen=True, slots=True)
class TransitCandidate:
    """A candidate with period in days and depth expressed as a fraction."""

    period_days: float
    epoch_bjd_tdb: float
    fractional_depth: float

    def __post_init__(self) -> None:
        if not isfinite(self.period_days) or self.period_days <= 0:
            raise InvalidInput("Period must be finite and positive")
        if not isfinite(self.epoch_bjd_tdb):
            raise InvalidInput("Epoch must be finite")
        if not 0 < self.fractional_depth <= 1:
            raise InvalidInput("Fractional depth must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """Keep requested settings separate from the effective execution metadata."""

    job_id: UUID
    target: Target
    config: AnalysisConfig
    provenance: DataProvenance
    candidates: tuple[TransitCandidate, ...]
    execution: ExecutionMetadata
