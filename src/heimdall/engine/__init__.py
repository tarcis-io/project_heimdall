"""Public interfaces for numerical processing and detection."""

from .arrays import NumericalCurve
from .contracts import CurveStage, Detector
from .pipeline import Pipeline

__all__ = ["CurveStage", "Detector", "NumericalCurve", "Pipeline"]
