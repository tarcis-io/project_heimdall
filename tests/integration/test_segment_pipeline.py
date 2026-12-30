"""Exercise normalized requests across the service, worker and numerical stages."""

from unittest.mock import Mock

import pytest

from heimdall.core import (
    AnalysisConfig,
    Cadence,
    DataProvenance,
    FluxColumn,
    InvalidInput,
    LightCurve,
    Mission,
    RawObservation,
    Target,
)
from heimdall.engine import NumericalCurve, Pipeline, normalize, preprocess
from heimdall.service import create_request
from heimdall.worker import Job

pytestmark = pytest.mark.integration


def test_multiple_products_in_pipeline() -> None:
    target = Target(Mission.TESS, "123")
    reports = [
        preprocess(
            RawObservation(
                target,
                DataProvenance(f"sector-{i}", "v1"),
                i,
                42,
                "spoc",
                FluxColumn.PDCSAP,
                120.0,
                95.0,
                (Cadence(float(i), 1.0, None, 0),),
            )
        )
        for i in (1, 2)
    ]
    normalized = normalize(*reports)
    config = AnalysisConfig("stub", "1")
    request = create_request(
        target, normalized.curve, config, DataProvenance("collection", "v1")
    )
    detector = Mock(config=config)
    detector.detect.return_value = ()
    result = Job(request).run(Pipeline(detector))
    assert result.execution.sources == tuple(
        report.observation.provenance for report in reports
    )
    assert result.execution.pipeline.normalization == normalized.metadata.config
    assert detector.detect.call_args.args[0].segments == normalized.segments
    with pytest.raises(InvalidInput, match="target"):
        create_request(
            Target(Mission.TESS, "456"), normalized.curve, config, request.provenance
        )
    stage = Mock(
        config=AnalysisConfig("lossy", "1"),
        return_value=NumericalCurve(LightCurve((1.0, 2.0), (1.0, 1.0))),
    )
    with pytest.raises(InvalidInput, match="metadata"):
        Pipeline(detector, (stage,)).run(request)
    detector.detect.assert_called_once()


def test_plain_curve_with_new_flux() -> None:
    curve = NumericalCurve(LightCurve((1.0,), (1.0,)))
    updated = curve.with_fluxes((2.0,))
    assert updated.segments == ()
    assert updated.fluxes.tolist() == [2.0]
    assert curve.fluxes.tolist() == [1.0]

    with pytest.raises(InvalidInput):
        curve.with_fluxes((float("nan"),))
    with pytest.raises(InvalidInput):
        curve.with_fluxes(())
