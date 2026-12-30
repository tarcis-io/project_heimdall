"""Shared data types for light-curve analysis."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LightCurve:
    times: tuple[float, ...]
    fluxes: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.times or len(self.times) != len(self.fluxes):
            raise ValueError("Expected one flux per timestamp and at least one sample")
