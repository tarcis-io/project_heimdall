from unittest.mock import Mock

import pytest

from heimdall.core import AnalysisRequest, InvalidTransition, JobStatus, RetryableError
from heimdall.engine import Pipeline
from heimdall.worker import Job


def test_cancel(analysis: AnalysisRequest) -> None:
    job = Job(analysis)
    job.cancel()
    assert job.status == JobStatus.CANCELLED
    with pytest.raises(InvalidTransition):
        job.run(Mock(spec=Pipeline))


def test_failure(analysis: AnalysisRequest) -> None:
    job = Job(analysis)
    pipeline = Mock(spec=Pipeline)
    pipeline.run.side_effect = ValueError("invalid")
    with pytest.raises(ValueError, match="invalid"):
        job.run(pipeline)
    assert job.status == JobStatus.FAILED


def test_retry(analysis: AnalysisRequest) -> None:
    job = Job(analysis)
    pipeline = Mock(spec=Pipeline)
    pipeline.run.side_effect = RetryableError()
    with pytest.raises(RetryableError):
        job.run(pipeline)
    assert job.status is JobStatus.PENDING
    pipeline.run.side_effect = None
    job.run(pipeline)
    assert pipeline.run.call_count == 2
    with pytest.raises(InvalidTransition):
        job.run(pipeline)


def test_attempt_limit(analysis: AnalysisRequest) -> None:
    with pytest.raises(ValueError):
        Job(analysis, max_attempts=0)
    job = Job(analysis, max_attempts=2)
    pipeline = Mock(spec=Pipeline)
    failure = RetryableError("temporary")
    pipeline.run.side_effect = failure
    for attempt in (1, 2):
        with pytest.raises(RetryableError) as caught:
            job.run(pipeline)
        assert caught.value is failure
        assert job.attempts == attempt
    assert job.status == JobStatus.FAILED
    with pytest.raises(InvalidTransition):
        job.run(pipeline)
    assert job.attempts == 2


def test_running_cancellation(analysis: AnalysisRequest) -> None:
    job = Job(analysis)
    failure = RetryableError("original")

    def interrupt(request: AnalysisRequest) -> None:
        assert job.status == JobStatus.RUNNING
        with pytest.raises(InvalidTransition):
            job.cancel()
        raise failure

    pipeline = Mock(spec=Pipeline)
    pipeline.run.side_effect = interrupt
    with pytest.raises(RetryableError) as caught:
        job.run(pipeline)
    assert caught.value is failure
    assert job.status == JobStatus.PENDING
    with pytest.raises(AttributeError):
        object.__setattr__(job, "status", JobStatus.SUCCEEDED)
