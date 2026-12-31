"""Public domain types and interfaces."""

from .detrending import TrendEstimate
from .exceptions import HeimdallError, InvalidInput, InvalidTransition, RetryableError
from .jobs import JobStatus
from .models import (
    AnalysisRequest,
    AnalysisResult,
    LightCurve,
    NormalizedLightCurve,
    TransitCandidate,
)
from .noise import DurationNoise, NoiseReport, SegmentNoise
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

__all__ = [
    "AlgorithmIdentity",
    "AnalysisConfig",
    "AnalysisRequest",
    "AnalysisResult",
    "Cadence",
    "DataProvenance",
    "DurationNoise",
    "ExecutionMetadata",
    "FluxColumn",
    "HeimdallError",
    "InvalidInput",
    "InvalidTransition",
    "JobStatus",
    "LightCurve",
    "Mission",
    "NoiseReport",
    "NormalizationMetadata",
    "NormalizedLightCurve",
    "NormalizedSegment",
    "ObservationSegment",
    "PipelineConfig",
    "QualityReport",
    "RawObservation",
    "Rejection",
    "RetryableError",
    "SegmentNoise",
    "SegmentPolicy",
    "SegmentWarning",
    "Settings",
    "Target",
    "TransitCandidate",
    "TrendEstimate",
]
