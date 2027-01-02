"""Paired measurements share the same retained original cadence indices."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SignalTransferDiagnostics:
    before_ppm: float | None
    after_ppm: float | None
    coefficient: float | None
    jackknife_error: float | None
    events: int
    lost_fraction: float
    baseline_shift_ppm: float | None
    reason: str
