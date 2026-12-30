from heimdall.core import AnalysisRequest
from heimdall.service import create_request, prepare_curve


def test_submission(analysis: AnalysisRequest) -> None:
    curve = prepare_curve(iter([2457001.0]), iter([1.0]))
    first = create_request(analysis.target, curve, analysis.config, analysis.provenance)
    second = create_request(
        analysis.target, curve, analysis.config, analysis.provenance
    )
    assert first.job_id != second.job_id
    assert first.curve == analysis.curve


def test_optional_observations() -> None:
    times = [1.0, 2.0]
    curve = prepare_curve(
        times, [1.0, 1.0], uncertainties=iter([0.01, 0.02]), quality=iter([1, 2])
    )
    times.clear()
    assert curve.times == (1.0, 2.0)
    assert curve.uncertainties == (0.01, 0.02)
    assert curve.quality == (1, 2)
