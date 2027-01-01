"""Optional posterior stage with deterministic per-chain checkpoints."""

from collections.abc import MutableMapping
from dataclasses import replace
from hashlib import sha256

import numpy as np

from heimdall.core import (
    CandidatePosteriors,
    FitStatus,
    GeometryState,
    InferenceConfig,
    InferenceResult,
    InferenceStatus,
    InvalidInput,
    ModelingAssessment,
    PhysicalFit,
    TransitAssessment,
)

from ..arrays import NumericalCurve
from ..modeling.fitting import prepare
from ..modeling.reliability import assess_transit
from ..modeling.transit import AnnularTransit, TransitModel, Vector
from ..refinement import RefinementContext
from .sampling import Chain, ContactMetropolis, PosteriorSampler
from .summaries import summarize
from .target import TransitDensity

_DEFAULT = InferenceConfig()
_SAMPLER = ContactMetropolis()
_MODEL = AnnularTransit()
type Checkpoints = MutableMapping[str, Chain]


def _sample(
    target: TransitDensity,
    assessment: TransitAssessment,
    sampler: PosteriorSampler,
    cache: Checkpoints,
    prior: Vector,
    seeds: list[np.random.SeedSequence],
) -> list[Chain]:
    cfg = target.config.sampler
    p = target.p
    key = sha256(
        repr((assessment, target.config, sampler.identity, p.model.identity)).encode()
    )
    for v in (p.t, p.cycles, p.group, p.y, p.dy, p.exposure, target.baseline):
        key.update(v.tobytes())
    starts = target.seeds(assessment, prior)
    runs = []
    for i, x in enumerate(starts):
        tag = f"{key.hexdigest()}-{i}"
        if tag not in cache:
            run = sampler.run(target, x, target.proposal(x), cfg, seeds[i])
            cache[tag] = run
        run = cache[tag]
        if not (
            run.draws.shape == (cfg.draws, len(x))
            and run.posterior.shape == run.likelihood.shape == (cfg.draws,)
            and 0 <= run.acceptance <= 1
            and np.isfinite(run.posterior).all()
            and np.isfinite(run.likelihood).all()
            and all(target.valid(row) for row in run.draws)
        ):
            raise InvalidInput("Invalid sampler output or checkpoint")
        runs.append(run)
    return runs


def infer_transit(
    curve: NumericalCurve,
    assessment: TransitAssessment,
    config: InferenceConfig = _DEFAULT,
    *,
    sampler: PosteriorSampler = _SAMPLER,
    model: TransitModel = _MODEL,
    checkpoints: Checkpoints | None = None,
) -> InferenceResult:
    """Condition on a local candidate without changing its deterministic solution."""
    fit = assessment.fit
    if fit.backend != model.identity:
        raise InvalidInput("Supply the same transit backend as the assessment")
    p = prepare(curve, fit.candidate, fit.duration_hours, fit.config, model)
    result = InferenceResult(
        assessment,
        config,
        InferenceStatus.SUPPORT,
        "insufficient_support",
        sampler.identity,
    )
    if isinstance(p, PhysicalFit):
        return replace(result, reason=p.status.value)
    if (
        fit.status == FitStatus.LIMIT
        and config.recovery_evaluations > fit.config.max_evaluations
    ):
        retry = assess_transit(
            curve,
            fit.candidate,
            fit.duration_hours,
            replace(fit.config, max_evaluations=config.recovery_evaluations),
            assessment.settings,
            model,
        )
        result = replace(result, recovery=retry)
        assessment = retry
    geometry = (
        assessment.geometry.state.value
        if assessment.geometry
        else "numerically_unresolved"
    )
    if assessment.geometry and assessment.geometry.state == GeometryState.UNRESOLVED:
        geometry = (
            "numerically_unresolved"
            if not assessment.geometry.correlations
            else "observationally_unresolved"
        )
    result = replace(result, geometry_status=geometry)
    try:
        target = TransitDensity(p, config)
        seeds = np.random.SeedSequence(config.sampler.seed).spawn(
            config.sampler.chains + 2
        )
        prior = target.prior_sample(np.random.default_rng(seeds[-2]))
        runs = _sample(
            target,
            assessment,
            sampler,
            {} if checkpoints is None else checkpoints,
            prior,
            seeds,
        )
        post = summarize(target, runs, prior, np.random.default_rng(seeds[-1]))
        passed = not post.mode_disagreement and all(
            s.diagnostics.passed for s in post.summaries
        )
        return replace(
            result,
            status=InferenceStatus.CONVERGED if passed else InferenceStatus.UNCONVERGED,
            posterior=post,
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        return replace(result, status=InferenceStatus.FAILED, reason=str(exc))


def infer_candidates(
    curve: NumericalCurve,
    source: ModelingAssessment,
    config: InferenceConfig = _DEFAULT,
    *,
    sampler: PosteriorSampler = _SAMPLER,
    model: TransitModel = _MODEL,
    checkpoints: Checkpoints | None = None,
) -> CandidatePosteriors:
    RefinementContext(curve, source.vetting.refinement.handoff)
    return CandidatePosteriors(
        source,
        tuple(
            infer_transit(
                curve, a, config, sampler=sampler, model=model, checkpoints=checkpoints
            )
            for a in source.assessments
        ),
    )
