"""Immutable diagnostics for parameter estimation, independent of detection rank."""

from dataclasses import dataclass
from enum import StrEnum


class Reliability(StrEnum):
    RELIABLE = "reliable"
    LIMITED = "limited"
    UNSTABLE = "unstable"
    UNSUPPORTED = "unsupported"
    INDETERMINATE = "indeterminate"


class Stability(StrEnum):
    CONVERGED = "converged"
    PLATEAU = "stable_plateau"
    OSCILLATING = "oscillating"
    BOUNDARY = "grid_boundary"
    CHANGED = "support_changed"
    LIMIT = "iteration_limit"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class StageMeasurement:
    depth_ppm: float
    snr: float
    events: int
    inside: int


@dataclass(frozen=True, slots=True)
class WindowSupport:
    cycle: int
    before: int
    after: int
    coverage: float
    classification: str
    expanded_before: int
    expanded_after: int
    expanded_usable: bool


@dataclass(frozen=True, slots=True)
class EventDiagnostic:
    cycle: int
    depth_ppm: float
    error_ppm: float
    residual_ppm: float
    baseline_error_ppm: float
    weight_fraction: float
    evidence_fraction: float
    held_out_depth_ppm: float | None
    training_depth_ppm: float | None


@dataclass(frozen=True, slots=True)
class DepthUncertainty:
    measurement_ppm: float
    baseline_ppm: float
    duration_noise_ppm: float | None
    configuration_span_ppm: float | None
    combined_ppm: float


@dataclass(frozen=True, slots=True)
class RefinementQuality:
    blind: StageMeasurement
    fixed: StageMeasurement | None
    once: StageMeasurement | None
    iterative: StageMeasurement | None
    support: tuple[WindowSupport, ...]
    stability: Stability
    drift_durations: float | None
    events: tuple[EventDiagnostic, ...]
    validation: str
    uncertainty: DepthUncertainty | None
    consistency_rms: float | None
    reliability: Reliability
    reasons: tuple[str, ...]
