import logging

import pytest

from heimdall.core import AnalysisRequest, JobStatus
from heimdall.engine import Pipeline
from heimdall.service import create_request
from heimdall.worker import Job


@pytest.mark.integration
def test_submission(
    analysis: AnalysisRequest, pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="heimdall"):
        submission = create_request(
            analysis.target, analysis.curve, analysis.config, analysis.provenance
        )
        job = Job(submission)
        result = job.run(pipeline)
    assert job.status == JobStatus.SUCCEEDED
    assert result.job_id == submission.job_id
    assert result.provenance == analysis.provenance
    assert result.config != result.execution.pipeline.detector
    assert [
        getattr(record, "job_id", None)
        for record in caplog.records
        if record.name.startswith("heimdall.")
    ] == [str(submission.job_id)] * 3
