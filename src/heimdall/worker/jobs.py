"""Run one attempt at a time and preserve the original failure for the caller."""

import logging

from heimdall.core import (
    AnalysisRequest,
    AnalysisResult,
    InvalidInput,
    JobStatus,
    RetryableError,
)
from heimdall.engine import Pipeline

logger = logging.getLogger(__name__)


class Job:
    """Single-owner, synchronous job. The caller schedules retries."""

    def __init__(self, request: AnalysisRequest, *, max_attempts: int = 3) -> None:
        if type(max_attempts) is not int or max_attempts < 1:
            raise InvalidInput("Expected a positive attempt limit")
        self._request = request
        self._max_attempts = max_attempts
        self._status = JobStatus.PENDING
        self._attempts = 0

    @property
    def request(self) -> AnalysisRequest:
        return self._request

    @property
    def status(self) -> JobStatus:
        return self._status

    @property
    def attempts(self) -> int:
        return self._attempts

    def _transition(self, target: JobStatus) -> None:
        self._status = self.status.transition(target)
        if target == JobStatus.RUNNING:
            self._attempts += 1
        logger.info(
            "Job %s",
            self.status,
            extra={"job_id": str(self.request.job_id), "attempt": self.attempts},
        )

    def cancel(self) -> None:
        """Cancel a pending job, including one waiting for another attempt."""
        self._transition(JobStatus.CANCELLED)

    def run(self, pipeline: Pipeline) -> AnalysisResult:
        """Run one attempt. Retry only if the job returns to pending."""
        self._transition(JobStatus.RUNNING)
        try:
            result = pipeline.run(self.request)
        except RetryableError:
            self._transition(
                JobStatus.PENDING
                if self.attempts < self._max_attempts
                else JobStatus.FAILED
            )
            raise
        except Exception:
            self._transition(JobStatus.FAILED)
            raise
        self._transition(JobStatus.SUCCEEDED)
        return result
