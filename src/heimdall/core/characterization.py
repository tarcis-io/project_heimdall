"""Phase 12 deterministic predictions and independent inference provenance."""

from dataclasses import dataclass
from enum import StrEnum

from .inference_strategy import StrategyResult
from .modeling import CircularTransit, PhysicalUncertainty
from .modeling_quality import ModelingAssessment, TransitAssessment


class PosteriorState(StrEnum):
    DISABLED = "disabled"
    FAILED = "failed"
    EXPERIMENTAL = "experimental"


@dataclass(frozen=True, slots=True)
class TransitContacts:
    """Geometric times in BJD TDB. Inner contacts are absent for grazing fits."""

    cycle: int
    first: float
    second: float | None
    center: float
    third: float | None
    fourth: float
    # Local linear propagation only. Never a calibrated observing window.
    center_sigma_seconds: float | None


@dataclass(frozen=True, slots=True)
class TransitPrediction:
    orbit: CircularTransit
    duration_hours: float
    full_duration_hours: float | None
    ingress_hours: float | None
    duty_fraction: float
    timing_uncertainty: PhysicalUncertainty
    contacts: tuple[TransitContacts, ...]


@dataclass(frozen=True, slots=True)
class TransitCharacterization:
    """The assessment preserves the candidate, fit support and per-parameter flags."""

    source: TransitAssessment
    prediction: TransitPrediction | None
    posterior_state: PosteriorState
    inference: StrategyResult | None

    @property
    def grazing_mass(self) -> float | None:
        """Experimental posterior diagnostic, independent of geometric contact times."""
        if (
            self.inference is None
            or self.posterior_state != PosteriorState.EXPERIMENTAL
        ):
            return None
        return self.inference.attempts[-1].grazing_mass


@dataclass(frozen=True, slots=True)
class CandidateCharacterizations:
    source: ModelingAssessment
    candidates: tuple[TransitCharacterization, ...]
