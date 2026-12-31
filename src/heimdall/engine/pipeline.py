"""Validate the requested detector before processing observations."""

import platform
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np

from heimdall.core import (
    AnalysisRequest,
    AnalysisResult,
    ExecutionMetadata,
    InvalidInput,
    PipelineConfig,
)

from .arrays import NumericalCurve
from .contracts import CurveStage, Detector
from .detection import ContextDetector, DetectionContext
from .noise import NoiseCharacterizer


@dataclass(frozen=True, slots=True)
class Pipeline:
    """Run stages in order and pass the final snapshot to the detector."""

    detector: Detector | ContextDetector
    stages: tuple[CurveStage, ...] = ()
    noise: NoiseCharacterizer | None = None

    def run(self, request: AnalysisRequest) -> AnalysisResult:
        requested = request.config
        effective = self.detector.config
        if requested.identity != effective.identity:
            raise InvalidInput("Detector name or version does not match request")
        if requested.seed is not None and requested.seed != effective.seed:
            raise InvalidInput("Detector seed does not match request")
        # The detector may supply defaults for parameters the caller omitted.
        if not set(requested.parameters).issubset(effective.parameters):
            raise InvalidInput("Detector parameters do not match request")

        metadata = request.curve.normalization
        pipeline = PipelineConfig(
            effective,
            tuple(stage.config for stage in self.stages),
            normalization=metadata.config if metadata else None,
            noise=self.noise.config if self.noise else None,
        )
        execution = ExecutionMetadata(
            pipeline,
            version("project-heimdall"),
            platform.python_version(),
            np.__version__,
            sources=metadata.sources if metadata else (request.provenance,),
        )
        curve = NumericalCurve(request.curve)
        for stage in self.stages:
            history = curve.detrending
            curve = stage(curve)
            if curve.detrending[: len(history)] != history:
                raise InvalidInput("Pipeline stage dropped detrending diagnostics")
            if curve.normalization != metadata:
                raise InvalidInput("Pipeline stage changed normalization metadata")
        noise = self.noise(curve) if self.noise else None
        detection = None
        if isinstance(self.detector, ContextDetector):
            detection = self.detector.search(
                DetectionContext(curve, noise, sources=execution.sources)
            )
            candidates = detection.candidates
        else:
            candidates = self.detector.detect(curve)
        return AnalysisResult(
            job_id=request.job_id,
            target=request.target,
            config=requested,
            provenance=request.provenance,
            candidates=candidates,
            execution=execution,
            detrending=curve.detrending,
            noise=noise,
            detection=detection,
        )
