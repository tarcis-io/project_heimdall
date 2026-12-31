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
from .multiscale import (
    DEFAULT_FAMILIES,
    DurationFamily,
    MultiScaleResult,
    ScaleResult,
    detrend_scales,
)
from .noise import NoiseCharacterizer
from .normalization import MedianNormalization, NormalizationStrategy, normalize
from .pipeline import Pipeline
from .quality import preprocess
from .regression import FitWindow, RobustLocalRegression, TimeAwareTrendEstimator

__all__ = [
    "AsymmetricWeighting",
    "BiweightEstimator",
    "CurveStage",
    "DEFAULT_FAMILIES",
    "Detector",
    "DetrendMethod",
    "Detrender",
    "DurationFamily",
    "FitWindow",
    "IterativeBiweight",
    "MedianEstimator",
    "MedianNormalization",
    "MultiScaleResult",
    "NoiseCharacterizer",
    "NormalizationStrategy",
    "NumericalCurve",
    "Pipeline",
    "ProvisionalMask",
    "RobustLocalRegression",
    "ScaleResult",
    "TimeAwareTrendEstimator",
    "TransitProtectionStrategy",
    "TrendEstimator",
    "WindowFit",
    "detrend_scales",
    "normalize",
    "preprocess",
]
