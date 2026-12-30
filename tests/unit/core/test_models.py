import logging
from itertools import product
from math import inf, nan

import pytest

from heimdall.core import (
    AnalysisConfig,
    InvalidInput,
    InvalidTransition,
    JobStatus,
    LightCurve,
    Mission,
    Settings,
    Target,
)


def test_optional_metadata() -> None:
    curve = LightCurve((1.0,), (0.9,), (0.02,), (4,))
    assert curve.quality == (4,)
    assert curve.uncertainties == (0.02,)


@pytest.mark.parametrize("times,fluxes", [((nan,), (1.0,)), ((1.0,), (inf,))])
def test_nonfinite(times: tuple[float, ...], fluxes: tuple[float, ...]) -> None:
    with pytest.raises(InvalidInput):
        LightCurve(times, fluxes)


@pytest.mark.parametrize("errors", [(), (-1.0,), (0.0,), (nan,)])
def test_invalid_errors(errors: tuple[float, ...]) -> None:
    with pytest.raises(InvalidInput):
        LightCurve((1.0,), (1.0,), uncertainties=errors)


@pytest.mark.parametrize("quality", [(), (-1,), (True,), (2**64,)])
def test_invalid_quality(quality: tuple[int, ...]) -> None:
    with pytest.raises(InvalidInput):
        LightCurve((1.0,), (1.0,), quality=quality)


def test_missing_metadata() -> None:
    with pytest.raises(InvalidInput):
        Target(Mission.KEPLER, " ")
    with pytest.raises(InvalidInput):
        AnalysisConfig("stub", "")


def test_settings() -> None:
    assert Settings.from_env({}).log_level == logging.INFO
    assert Settings.from_env({"HEIMDALL_LOG_LEVEL": "debug"}).log_level == logging.DEBUG
    with pytest.raises(InvalidInput):
        Settings.from_env({"HEIMDALL_LOG_LEVEL": "bad"})


@pytest.mark.parametrize("source,target", list(product(JobStatus, repeat=2)))
def test_transitions(source: JobStatus, target: JobStatus) -> None:
    valid = (
        source == JobStatus.PENDING
        and target in {JobStatus.RUNNING, JobStatus.CANCELLED}
    ) or (
        source == JobStatus.RUNNING
        and target not in {JobStatus.RUNNING, JobStatus.CANCELLED}
    )
    if valid:
        assert source.transition(target) == target
    else:
        with pytest.raises(InvalidTransition):
            source.transition(target)


def test_logging_scope(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("heimdall")
    with caplog.at_level(logging.WARNING, logger="heimdall"):
        Settings.from_env({"HEIMDALL_LOG_LEVEL": "debug"}).configure_logging()
        assert logger.level == logging.DEBUG


@pytest.mark.parametrize(
    "times,fluxes",
    [
        ((), ()),
        ((0.0, 1.0), (1.0,)),
        ((1.0, 1.0), (1.0, 2.0)),
        ((2.0, 1.0), (1.0, 2.0)),
    ],
)
def test_invalid_samples(times: tuple[float, ...], fluxes: tuple[float, ...]) -> None:
    with pytest.raises(InvalidInput):
        LightCurve(times, fluxes)


def test_distinct_times_must_remain_distinct_as_float64() -> None:
    with pytest.raises(InvalidInput):
        LightCurve((2**53, 2**53 + 1), (1.0, 1.0))
