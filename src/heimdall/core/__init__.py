"""Public domain types and interfaces."""

from .calibration import CalibrationProfile
from .detection import (
    BLSConfig,
    DetectionPeak,
    DetectionResult,
    GridSpacing,
    Periodogram,
    TransitCandidate,
)
from .detrending import TrendEstimate
from .exceptions import HeimdallError, InvalidInput, InvalidTransition, RetryableError
from .jobs import JobStatus
from .models import (
    AnalysisRequest,
    AnalysisResult,
    LightCurve,
    NormalizedLightCurve,
)
from .noise import (
    AlignmentDiagnostics,
    DurationNoise,
    LagCorrelation,
    LocalNoiseEstimate,
    NoiseReliability,
    NoiseReport,
    SegmentNoise,
)
from .normalization import (
    NormalizationMetadata,
    NormalizedSegment,
    SegmentPolicy,
    SegmentWarning,
)
from .observations import (
    Cadence,
    FluxColumn,
    Mission,
    ObservationSegment,
    QualityReport,
    RawObservation,
    Rejection,
    Target,
)
from .provenance import (
    AlgorithmIdentity,
    AnalysisConfig,
    DataProvenance,
    ExecutionMetadata,
    PipelineConfig,
)
from .settings import Settings
from .significance import (
    Association,
    CandidateBudget,
    CandidateHandoff,
    EmpiricalNull,
    Event,
    Evidence,
    PeakScore,
    RankedSearch,
    RankingConfig,
    Statistic,
)

__all__ = [
    "AlgorithmIdentity",
    "AlignmentDiagnostics",
    "AnalysisConfig",
    "AnalysisRequest",
    "AnalysisResult",
    "Association",
    "BLSConfig",
    "Cadence",
    "CalibrationProfile",
    "CandidateBudget",
    "CandidateHandoff",
    "DataProvenance",
    "DetectionPeak",
    "DetectionResult",
    "DurationNoise",
    "EmpiricalNull",
    "Event",
    "Evidence",
    "ExecutionMetadata",
    "FluxColumn",
    "GridSpacing",
    "HeimdallError",
    "InvalidInput",
    "InvalidTransition",
    "JobStatus",
    "LagCorrelation",
    "LightCurve",
    "LocalNoiseEstimate",
    "Mission",
    "NoiseReliability",
    "NoiseReport",
    "NormalizationMetadata",
    "NormalizedLightCurve",
    "NormalizedSegment",
    "ObservationSegment",
    "PeakScore",
    "Periodogram",
    "PipelineConfig",
    "QualityReport",
    "RankedSearch",
    "RankingConfig",
    "RawObservation",
    "Rejection",
    "RetryableError",
    "SegmentNoise",
    "SegmentPolicy",
    "SegmentWarning",
    "Settings",
    "Statistic",
    "Target",
    "TransitCandidate",
    "TrendEstimate",
]
