"""Public interfaces for numerical processing and detection."""

from .arrays import NumericalCurve
from .contracts import CurveStage, Detector
from .detection import (
    BLSDetector,
    ContextDetector,
    DetectionContext,
    associate,
    efficiencies,
    harmonic_ratio,
    period_grid,
    rank_scales,
    search_scales,
)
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
from .evaluation import (
    ConfigurationEvaluation,
    DetrendingEvaluation,
    evaluate_detrending,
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
from .refinement import (
    BoxRefiner,
    CandidateRefiner,
    RefinementContext,
    predict_windows,
    reconstructed_curve,
    refine_candidates,
    refine_path,
)
from .regression import FitWindow, RobustLocalRegression, TimeAwareTrendEstimator
from .vetting import (
    DiagnosticCheck,
    calibrate_depth,
    inspect_candidate,
    interval_coverage,
    secondary_scan,
    significance,
    vet_candidates,
)

__all__ = [
    "AsymmetricWeighting",
    "BLSDetector",
    "BiweightEstimator",
    "BoxRefiner",
    "CandidateRefiner",
    "ConfigurationEvaluation",
    "ContextDetector",
    "CurveStage",
    "DEFAULT_FAMILIES",
    "DetectionContext",
    "Detector",
    "DiagnosticCheck",
    "DetrendMethod",
    "Detrender",
    "DetrendingEvaluation",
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
    "RefinementContext",
    "RobustLocalRegression",
    "ScaleResult",
    "TimeAwareTrendEstimator",
    "TransitProtectionStrategy",
    "TrendEstimator",
    "WindowFit",
    "associate",
    "calibrate_depth",
    "detrend_scales",
    "efficiencies",
    "evaluate_detrending",
    "harmonic_ratio",
    "inspect_candidate",
    "interval_coverage",
    "normalize",
    "period_grid",
    "predict_windows",
    "preprocess",
    "rank_scales",
    "reconstructed_curve",
    "refine_candidates",
    "refine_path",
    "search_scales",
    "secondary_scan",
    "significance",
    "vet_candidates",
]
