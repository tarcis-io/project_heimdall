"""Create analysis requests with a unique ID for each submission."""

import logging
from uuid import uuid4

from heimdall.core import (
    AnalysisConfig,
    AnalysisRequest,
    DataProvenance,
    LightCurve,
    Target,
)

logger = logging.getLogger(__name__)


def create_request(
    target: Target,
    curve: LightCurve,
    config: AnalysisConfig,
    provenance: DataProvenance,
) -> AnalysisRequest:
    """Assign a new ID. Reuse the returned request for retries."""
    request = AnalysisRequest(uuid4(), target, curve, config, provenance)
    logger.info("Analysis requested", extra={"job_id": str(request.job_id)})
    return request
