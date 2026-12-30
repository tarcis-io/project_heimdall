"""Interfaces for configured stages and detectors."""

from typing import Protocol

from heimdall.core import AnalysisConfig, TransitCandidate

from .arrays import NumericalCurve


class Component(Protocol):
    @property
    def config(self) -> AnalysisConfig:
        """Fully resolved identity, parameters and seed."""
        ...


class CurveStage(Component, Protocol):
    def __call__(self, curve: NumericalCurve, /) -> NumericalCurve: ...


class Detector(Component, Protocol):
    def detect(self, curve: NumericalCurve) -> tuple[TransitCandidate, ...]: ...
