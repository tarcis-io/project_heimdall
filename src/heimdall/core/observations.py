"""Archive observations before normalization. Flux stays in electrons per second."""

from dataclasses import dataclass
from enum import StrEnum

from .exceptions import InvalidInput
from .provenance import DataProvenance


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


class FluxColumn(StrEnum):
    PDCSAP = "PDCSAP_FLUX"
    SAP = "SAP_FLUX"


@dataclass(frozen=True, slots=True)
class Cadence:
    """One FITS row. Invalid measurements survive ingestion for auditing."""

    time_bjd_tdb: float
    flux: float
    error: float | None
    quality: int


@dataclass(frozen=True, slots=True)
class RawObservation:
    target: Target
    provenance: DataProvenance
    sector_or_quarter: int
    data_release: int
    pipeline_version: str
    flux_column: FluxColumn
    cadence_seconds: float
    exposure_seconds: float
    rows: tuple[Cadence, ...]

    def __post_init__(self) -> None:
        if not (0 < self.exposure_seconds <= self.cadence_seconds < float("inf")):
            raise InvalidInput("Invalid exposure or cadence")
        if (
            self.sector_or_quarter < 0
            or self.data_release < 1
            or not self.pipeline_version.strip()
        ):
            raise InvalidInput("Missing observation metadata")


class Rejection(StrEnum):
    TIME = "invalid_time"
    FLUX = "invalid_flux"
    ERROR = "invalid_error"
    QUALITY = "quality"
    DUPLICATE = "duplicate"


@dataclass(frozen=True, slots=True)
class ObservationSegment:
    """Original zero-based row numbers, in chronological order."""

    indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class QualityReport:
    observation: RawObservation
    quality_mask: int
    gap_factor: float
    rejections: tuple[Rejection | None, ...]
    segments: tuple[ObservationSegment, ...]
    gaps_days: tuple[float, ...]
    baseline_days: float
    coverage_days: float
    median_cadence_seconds: float | None

    @property
    def retained(self) -> int:
        return self.rejections.count(None)

    def rows(self, segment: ObservationSegment) -> tuple[Cadence, ...]:
        return tuple(self.observation.rows[i] for i in segment.indices)

    @property
    def rejected_by_reason(self) -> dict[Rejection, int]:
        """Count the first reason that disqualified each original row."""
        return {reason: self.rejections.count(reason) for reason in Rejection}

    @property
    def exposure_days(self) -> float:
        return self.retained * self.observation.exposure_seconds / 86400
