"""Public interfaces for numerical processing and detection."""

from .arrays import NumericalCurve
from .contracts import CurveStage, Detector
from .detrending import Detrender, DetrendMethod
from .estimators import (
    AsymmetricWeighting,
    BiweightEstimator,
    IterativeBiweight,
    MedianEstimator,
    ProvisionalMask,
    TransitProtectionStrategy,
    TrendEstimator,
    WindowFit,
)
from .normalization import MedianNormalization, NormalizationStrategy, normalize
from .pipeline import Pipeline
from .quality import preprocess

__all__ = [
    "AsymmetricWeighting",
    "BiweightEstimator",
    "CurveStage",
    "Detector",
    "DetrendMethod",
    "Detrender",
    "IterativeBiweight",
    "MedianEstimator",
    "MedianNormalization",
    "NormalizationStrategy",
    "NumericalCurve",
    "Pipeline",
    "ProvisionalMask",
    "TransitProtectionStrategy",
    "TrendEstimator",
    "WindowFit",
    "normalize",
    "preprocess",
]
