"""Public interfaces for numerical processing and detection."""

from .arrays import NumericalCurve
from .contracts import CurveStage, Detector
from .normalization import normalize
from .pipeline import Pipeline
from .quality import preprocess

__all__ = [
    "CurveStage",
    "Detector",
    "NumericalCurve",
    "Pipeline",
    "normalize",
    "preprocess",
]
