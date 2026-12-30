from dataclasses import dataclass
from uuid import UUID

import pytest

from heimdall.core import (
    AnalysisConfig,
    AnalysisRequest,
    DataProvenance,
    LightCurve,
    Mission,
    Target,
    TransitCandidate,
)
from heimdall.engine import Detector, NumericalCurve, Pipeline


@pytest.fixture
def analysis() -> AnalysisRequest:
    return AnalysisRequest(
        UUID(int=1),
        Target(Mission.TESS, "123"),
        LightCurve((2457001.0,), (1.0,)),
        AnalysisConfig("stub", "1"),
        DataProvenance("fixture/123", "v1"),
    )


@dataclass(frozen=True)
class FakeDetector:
    config: AnalysisConfig
    candidates: tuple[TransitCandidate, ...]

    def detect(self, curve: NumericalCurve) -> tuple[TransitCandidate, ...]:
        return self.candidates


@pytest.fixture(
    params=[(), (TransitCandidate(2.0, 2457001.0, 0.01),)], ids=["empty", "candidate"]
)
def detector(request: pytest.FixtureRequest) -> Detector:
    return FakeDetector(
        AnalysisConfig("stub", "1", 42, (("mode", "fixed"),)), request.param
    )


@pytest.fixture
def pipeline(detector: Detector) -> Pipeline:
    return Pipeline(detector)
