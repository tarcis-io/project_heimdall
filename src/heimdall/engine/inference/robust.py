"""Population inference, with separate computational and scientific evidence."""

from dataclasses import replace
from hashlib import sha256

import numpy as np

from heimdall.core import (
    GeometryState,
    InferenceReliability,
    InvalidInput,
    ModelingAssessment,
    PhysicalFit,
    PopulationConfig,
    PopulationResult,
    TransitAssessment,
)

from ..arrays import NumericalCurve
from ..modeling.fitting import prepare
from ..modeling.transit import AnnularTransit
from ..refinement import RefinementContext
from .continuum import LocalDensity
from .population import Population, mixing, run_population
from .predictive import predictive_checks
from .regions import optimize_regions
from .summaries import summarize

_DEFAULT = PopulationConfig()
type Cache = dict[str, Population]


def _fit(
    curve: NumericalCurve,
    source: TransitAssessment,
    settings: PopulationConfig,
    cache: Cache,
) -> PopulationResult:
    f = source.fit
    result = PopulationResult(source, settings)
    model = AnnularTransit()
    if f.backend != model.identity:
        raise InvalidInput("Population inference requires the annular model")
    p = prepare(curve, f.candidate, f.duration_hours, f.config, model)
    if isinstance(p, PhysicalFit):
        return replace(result, reason=p.status.value)
    cfg = settings.inference.sampler
    seeds = np.random.SeedSequence(cfg.seed).spawn(cfg.chains + 2)
    target = LocalDensity(p, settings)
    try:
        prior = target.prior_sample(np.random.default_rng(seeds[-2]))
        starts, options = optimize_regions(target, source, prior)
        result = replace(result, starts=starts)
        digest = sha256(
            repr(("population-1", np.__version__, source, settings)).encode()
        )
        for v in (p.t, p.y, p.dy, p.exposure, p.group, p.cycles, target.baseline):
            digest.update(v.tobytes())
        runs = []
        for i in range(cfg.chains):
            key = f"{digest.hexdigest()}-{i}"
            if key not in cache:
                cache[key] = run_population(target, options, i, seeds[i])
            run = cache[key]
            chain = run.chain
            if not (
                chain.draws.shape == (cfg.draws, len(target.names))
                and chain.posterior.shape == chain.likelihood.shape == (cfg.draws,)
                and np.isfinite(chain.posterior).all()
                and np.isfinite(chain.likelihood).all()
                and 0 <= chain.acceptance <= 1
                and all(target.valid(row) for row in chain.draws)
                and len(run.swaps) == len(settings.temperatures) - 1
                and all(0 <= r <= 1 for r in run.swaps)
                and run.trips >= 0
            ):
                raise InvalidInput("Invalid population checkpoint")
            runs.append(run)
        rng = np.random.default_rng(seeds[-1])
        samples = np.concatenate([v.chain.draws for v in runs])
        predictive, checks = predictive_checks(target, samples, rng)
        post = summarize(target, [v.chain for v in runs], prior, rng, predictive)
        numerical = all(v.diagnostics.passed for v in post.summaries)
        best = target(options[0])[1]
        regimes = {
            v.point[2] + v.point[3] >= 1
            for v in starts
            if v.log_posterior is not None and v.log_posterior >= best - 10
        }
        competitive = len(regimes) != 1 or any(
            not v.optimized
            and v.log_posterior is not None
            and v.log_posterior >= best - 10
            for v in starts
        )
        mix = mixing(runs, cfg, competitive, numerical and not post.mode_disagreement)
        identifiable = bool(
            source.geometry
            and source.geometry.state == GeometryState.RESOLVED
            and all(
                v.information_nats > 0.1 and v.diagnostics.boundary_fraction < 0.1
                for v in post.summaries[2:5]
            )
        )
        adequate = (
            all(0.025 <= v <= 0.975 for _, v in checks if v is not None)
            if cfg.predictive_draws >= 40
            else None
        )
        quality = InferenceReliability(
            numerical, mix.grazing_mass is not None, identifiable, predictive=adequate
        )
        # No release of intervals while external calibration remains unknown.
        stats = tuple(
            replace(v, intervals=tuple(replace(b, eligible=False) for b in v.intervals))
            for v in post.summaries
        )
        return replace(
            result,
            quality=quality,
            posterior=replace(post, summaries=stats),
            mixing=mix,
            checks=checks,
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        return replace(result, reason=str(exc))


def _stage(
    curve: NumericalCurve,
    source: TransitAssessment,
    settings: PopulationConfig,
    cache: Cache,
) -> PopulationResult:
    result = _fit(curve, source, settings, cache)
    cfg = settings.inference.sampler
    if result.posterior and not result.quality.exploration and settings.extra_draws:
        extended = replace(
            settings.inference,
            sampler=replace(cfg, draws=cfg.draws + settings.extra_draws),
        )
        return replace(
            _fit(
                curve,
                source,
                replace(
                    settings,
                    inference=extended,
                    extra_draws=0,
                    alternatives=tuple(
                        replace(alt, sampler=extended.sampler)
                        for alt in settings.alternatives
                    ),
                ),
                cache,
            ),
            extended=True,
        )
    return result


def robust_infer_transit(
    curve: NumericalCurve,
    source: TransitAssessment,
    settings: PopulationConfig = _DEFAULT,
    *,
    checkpoints: Cache | None = None,
) -> PopulationResult:
    cache = {} if checkpoints is None else checkpoints
    result = _stage(curve, source, settings, cache)
    if not settings.alternatives:
        return result
    shifts: list[float | None] = []
    for alternative in settings.alternatives:
        other = _stage(
            curve,
            source,
            replace(settings, inference=alternative, alternatives=()),
            cache,
        )
        if (
            result.quality.exploration
            and other.quality.exploration
            and result.posterior
            and other.posterior
        ):
            base = np.array(result.posterior.chains)[:, :, 2:5]
            alt = np.array(other.posterior.chains)[:, :, 2:5]
            shifts.append(
                float(
                    np.max(
                        abs(np.median(base, axis=(0, 1)) - np.median(alt, axis=(0, 1)))
                        / np.maximum(base.std(axis=(0, 1)), 1e-15)
                    )
                )
            )
        else:
            shifts.append(None)
    stable = None if None in shifts else all(v is not None and v < 0.5 for v in shifts)
    return replace(
        result,
        shifts=tuple(shifts),
        quality=replace(result.quality, prior_stable=stable),
    )


def robust_infer_candidates(
    curve: NumericalCurve,
    source: ModelingAssessment,
    settings: PopulationConfig = _DEFAULT,
) -> tuple[PopulationResult, ...]:
    RefinementContext(curve, source.vetting.refinement.handoff)
    return tuple(robust_infer_transit(curve, a, settings) for a in source.assessments)
