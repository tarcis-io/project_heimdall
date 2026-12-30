"""Override the detector, pipeline and matching analysis fixtures for new implementations."""

from heimdall.core import AnalysisRequest, TransitCandidate
from heimdall.engine import Detector, NumericalCurve, Pipeline


def test_detector_contract(detector: Detector, analysis: AnalysisRequest) -> None:
    curve = NumericalCurve(analysis.curve)
    result = detector.detect(curve)
    assert isinstance(result, tuple)
    assert all(isinstance(item, TransitCandidate) for item in result)
    assert detector.detect(curve) == result
    assert tuple(curve.fluxes) == analysis.curve.fluxes


def test_pipeline_contract(pipeline: Pipeline, analysis: AnalysisRequest) -> None:
    result = pipeline.run(analysis)
    assert result == pipeline.run(analysis)
    assert result.target == analysis.target
    assert result.job_id == analysis.job_id
    assert result.config == analysis.config
    assert result.provenance == analysis.provenance
    metadata = result.execution
    assert metadata.pipeline.detector == pipeline.detector.config
    assert metadata.pipeline.stages == tuple(stage.config for stage in pipeline.stages)
    assert (
        metadata.python_version and metadata.heimdall_version and metadata.numpy_version
    )
