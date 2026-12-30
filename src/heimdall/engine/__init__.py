"""Public interfaces for numerical processing and detection."""

from .arrays import NumericalCurve
from .contracts import CurveStage, Detector
from .pipeline import Pipeline
from .quality import preprocess

__all__ = ["CurveStage", "Detector", "NumericalCurve", "Pipeline", "preprocess"]
