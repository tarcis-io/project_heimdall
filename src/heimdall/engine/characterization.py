"""Circular, constant-period predictions. Never use posterior medians as fit inputs."""

from math import asin, isfinite, pi, sqrt

from heimdall.core import (
    CandidateCharacterizations,
    FitStatus,
    InvalidInput,
    ModelingAssessment,
    PhysicalUncertainty,
    PosteriorState,
    StrategyResult,
    TransitAssessment,
    TransitCharacterization,
    TransitContacts,
    TransitPrediction,
)


def _state(source: TransitAssessment, result: StrategyResult | None) -> PosteriorState:
    if result is None:
        return PosteriorState.DISABLED
    if result.source is not source or not result.attempts:
        raise InvalidInput("Expected attempts for this exact assessment")
    last = result.attempts[-1]
    if result.calibrated or any(
        p.estimate and p.estimate.eligible
        for group in (
            result.parameters,
            *(a.parameters for a in result.attempts + result.alternatives),
        )
        for p in group
    ):
        raise InvalidInput("Phase 12 accepts experimental evidence only")
    if last.failures:
        return PosteriorState.FAILED
    if (
        last.grazing_mass is None
        or not 0 <= last.grazing_mass <= 1
        or not any(p.estimate is not None for p in result.parameters)
    ):
        raise InvalidInput("Missing or invalid posterior evidence")
    return PosteriorState.EXPERIMENTAL


def _predict(
    source: TransitAssessment, cycles: tuple[int, ...]
) -> TransitPrediction | None:
    fit = source.fit
    solution = fit.solution
    if solution is None or fit.status != FitStatus.CONVERGED:
        return None
    orbit = solution.orbit
    total = orbit.duration_hours
    inner = 1 - orbit.radius_ratio
    full = ingress = None
    if orbit.impact < inner:
        # Inner tangency has projected separation 1-k instead of 1+k.
        b2 = orbit.impact**2
        full = (
            24
            * orbit.period_days
            / pi
            * asin(sqrt((inner**2 - b2) / (orbit.scaled_axis**2 - b2)))
        )
        ingress = (total - full) / 2
    cov = solution.covariance
    # The period and epoch refer to cycle zero. Reject singular or malformed blocks.
    timing = fit.uncertainty
    if not (
        len(cov) >= 2
        and len(cov[0]) >= 2
        and len(cov[1]) >= 2
        and all(isfinite(v) for row in cov[:2] for v in row[:2])
        and cov[0][0] > 0
        and cov[1][1] > 0
        and cov[0][1] == cov[1][0]
        and cov[0][1] ** 2 < cov[0][0] * cov[1][1]
    ):
        timing = PhysicalUncertainty.UNAVAILABLE
    events = []
    for n in cycles:
        center = orbit.epoch_bjd_tdb + n * orbit.period_days
        sigma = None
        if timing != PhysicalUncertainty.UNAVAILABLE:
            variance = cov[1][1] + 2 * n * cov[0][1] + n * n * cov[0][0]
            sigma = 86400 * sqrt(variance)
        events.append(
            TransitContacts(
                n,
                center - total / 48,
                None if full is None else center - full / 48,
                center,
                None if full is None else center + full / 48,
                center + total / 48,
                sigma,
            )
        )
    return TransitPrediction(
        orbit,
        total,
        full,
        ingress,
        total / (24 * orbit.period_days),
        timing,
        tuple(events),
    )


def characterize_transit(
    source: TransitAssessment,
    cycles: tuple[int, ...] = (0,),
    *,
    inference: StrategyResult | None = None,
) -> TransitCharacterization:
    """Predict requested integer cycles in ascending order, retaining failed evidence."""
    if (
        not cycles
        or any(type(n) is not int for n in cycles)
        or tuple(sorted(set(cycles))) != cycles
    ):
        raise InvalidInput("Specify strictly increasing integer orbital cycles")
    state = _state(source, inference)
    return TransitCharacterization(source, _predict(source, cycles), state, inference)


def characterize_candidates(
    source: ModelingAssessment,
    cycles: tuple[int, ...] = (0,),
    *,
    inference: tuple[StrategyResult | None, ...] | None = None,
) -> CandidateCharacterizations:
    """Preserve vetting order and permit individual candidates to skip sampling."""
    results = inference if inference is not None else (None,) * len(source.assessments)
    if len(results) != len(source.assessments) or len(results) != len(
        source.vetting.candidates
    ):
        raise InvalidInput(
            "Expected one assessment and inference slot per vetted candidate"
        )
    for assessment, vetted in zip(
        source.assessments, source.vetting.candidates, strict=True
    ):
        preferred = vetted.source.preferred
        if (assessment.fit.candidate, assessment.fit.duration_hours) != (
            preferred.candidate,
            preferred.duration_hours,
        ):
            raise InvalidInput("Assessments must follow the vetted candidates in order")
    return CandidateCharacterizations(
        source,
        tuple(
            characterize_transit(a, cycles, inference=r)
            for a, r in zip(source.assessments, results, strict=True)
        ),
    )
