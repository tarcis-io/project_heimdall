from dataclasses import replace
from unittest.mock import Mock

import pytest

from heimdall.core import AnalysisConfig, AnalysisRequest, InvalidInput, LightCurve
from heimdall.engine import Detector, NumericalCurve, Pipeline


def test_ordered_stages(analysis: AnalysisRequest) -> None:
    first = Mock(
        config=AnalysisConfig("first", "1"),
        return_value=NumericalCurve(LightCurve((1.0,), (2.0,))),
    )
    second = Mock(
        config=AnalysisConfig("second", "2"),
        return_value=NumericalCurve(LightCurve((1.0,), (3.0,))),
    )
    detector = Mock(config=analysis.config)
    detector.detect.return_value = ()
    result = Pipeline(detector, (first, second)).run(analysis)
    assert first.call_args.args[0].times.tolist() == list(analysis.curve.times)
    second.assert_called_once_with(first.return_value)
    detector.detect.assert_called_once_with(second.return_value)
    assert result.execution.pipeline.stages == (first.config, second.config)


@pytest.mark.parametrize(
    "config",
    [
        AnalysisConfig("other", "1"),
        AnalysisConfig("stub", "2"),
        AnalysisConfig("stub", "1", 1),
        AnalysisConfig("stub", "1", parameters=(("mode", "other"),)),
    ],
)
def test_mismatch_before_execution(
    analysis: AnalysisRequest, config: AnalysisConfig
) -> None:
    detector = Mock(config=analysis.config)
    stage = Mock()
    with pytest.raises(InvalidInput):
        Pipeline(detector, (stage,)).run(replace(analysis, config=config))
    stage.assert_not_called()
    detector.detect.assert_not_called()


def test_exact_config(analysis: AnalysisRequest, detector: Detector) -> None:
    result = Pipeline(detector).run(replace(analysis, config=detector.config))
    assert result.config == detector.config
