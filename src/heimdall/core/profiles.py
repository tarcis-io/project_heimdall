"""Immutable event-balanced transit profiles. All flux deficits are signed ppm."""

from dataclasses import dataclass
from enum import StrEnum

from .characterization import CandidateCharacterizations, TransitCharacterization
from .ephemeris import EphemerisAssessment
from .exceptions import InvalidInput
from .inference_strategy import ParameterReliability
from .modeling_quality import ParameterAssessment


class ProfileState(StrEnum):
    UNAVAILABLE = "unavailable"
    AMBIGUOUS = "ambiguous"
    UNSTABLE = "unstable"
    UNCALIBRATED = "uncalibrated"
    CALIBRATED = "calibrated"


class FoldSource(StrEnum):
    CANDIDATE = "candidate"
    PHYSICAL = "physical"
    REFINED = "refined"


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    bins: int = 30
    min_events: int = 3
    min_shoulder_samples: int = 2

    def __post_init__(self) -> None:
        if not (
            all(
                type(n) is int
                for n in (self.bins, self.min_events, self.min_shoulder_samples)
            )
            and 6 <= self.bins <= 300
            and 3 <= self.min_events <= 1000
            and 1 <= self.min_shoulder_samples <= 100
        ):
            raise InvalidInput("Invalid profile resolution or event support")


@dataclass(frozen=True, slots=True)
class ProfileEstimate:
    samples: int
    events: int
    deficit_ppm: float | None
    standard_error_ppm: float | None
    state: ProfileState


@dataclass(frozen=True, slots=True)
class ProfileBin:
    # Signed offset from center in units of the reference duration.
    left: float
    right: float
    estimate: ProfileEstimate


@dataclass(frozen=True, slots=True)
class ProfileEvent:
    cycle: int
    center_bjd_tdb: float
    before: int
    after: int
    central_samples: int
    deficit_ppm: float | None
    exclusion: str | None


@dataclass(frozen=True, slots=True)
class FoldedTransit:
    origin: FoldSource
    period_days: float
    epoch_bjd_tdb: float
    duration_hours: float
    alignment_state: ProfileState
    events: tuple[ProfileEvent, ...]
    bins: tuple[ProfileBin, ...]
    depth: ProfileEstimate


@dataclass(frozen=True, slots=True)
class ProfileParameter:
    """A deterministic constraint and optional experimental estimate, never combined."""

    assessment: ParameterAssessment
    value: float | None
    posterior: ParameterReliability | None


@dataclass(frozen=True, slots=True)
class CenterComparison:
    cycle: int
    physical_bjd_tdb: float
    refined_bjd_tdb: float
    shift_seconds: float
    physical_sigma_seconds: float | None
    refined_sigma_seconds: float


@dataclass(frozen=True, slots=True)
class TransitProfile:
    source: TransitCharacterization
    settings: ProfileConfig
    primary: FoldedTransit
    timing: EphemerisAssessment | None
    refined: FoldedTransit | None
    parameters: tuple[ProfileParameter, ...]
    comparisons: tuple[CenterComparison, ...]


@dataclass(frozen=True, slots=True)
class CandidateProfiles:
    source: CandidateCharacterizations
    candidates: tuple[TransitProfile, ...]
