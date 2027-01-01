"""Check each marginal and retain independently interpretable evidence."""

from dataclasses import replace

import numpy as np

from heimdall.core import (
    GeometryOutcome,
    InferenceStrategy,
    ParameterDiagnostic,
    ParameterReliability,
    SamplerConfig,
    StrategyAttempt,
    StrategyWindow,
    UmbrellaResult,
    WeightedEstimate,
)

from ..modeling.transit import Vector
from .continuum import LocalDensity
from .diagnostics import diagnose
from .strategy_kernel import Trace
from .summaries import derived


def diagnostic(
    name: str, values: Vector, cfg: SamplerConfig, boundary: float
) -> ParameterDiagnostic:
    d = diagnose(values, cfg, boundary)
    reasons = tuple(
        key
        for key, bad in (
            ("insufficient_bulk_ess", d.bulk_ess < cfg.min_bulk),
            ("insufficient_tail_ess", d.tail_ess < cfg.min_tail),
            ("excessive_rhat", d.rhat > cfg.max_rhat),
            ("excessive_mcse", d.relative_mcse > cfg.max_relative_mcse),
            ("stuck_chain", np.any(np.ptp(values, axis=1) == 0)),
        )
        if bad
    )
    return ParameterDiagnostic(name, d, reasons)


def inspect_window(
    target: LocalDensity, chains: list[Trace], center: float | None
) -> StrategyWindow:
    cfg = target.config.sampler
    names = target.names + ("inclination_degrees", "duration_hours", "ingress_hours")
    cube = derived(np.concatenate([t.samples for t in chains])).reshape(
        cfg.chains, cfg.draws, -1
    )
    params = []
    for j, name in enumerate(names):
        v = cube[:, :, j]
        boundary = 0.0
        if j < len(target.names):
            edge = np.minimum(v - target.lower[j], target.upper[j] - v)
            boundary = float(np.mean(edge < 0.01 * target.width[j]))
        params.append(diagnostic(name, v, cfg, boundary))
    return StrategyWindow(center, tuple(t.profile for t in chains), tuple(params), None)


def failures(
    windows: tuple[StrategyWindow, ...], method: InferenceStrategy
) -> tuple[str, ...]:
    reasons = {s for w in windows for d in w.parameters for s in d.failures}
    profiles = [p for w in windows for p in w.chains]
    if reasons:
        reasons.add("budget_exhausted")
        if any(p.acceptance < 0.05 or p.acceptance > 0.8 for p in profiles):
            reasons.add("poor_proposal_scaling")
        if any(
            d.statistics.boundary_fraction > 0.1 and d.failures
            for w in windows
            for d in w.parameters
        ):
            reasons.add("boundary_sticking")
        if method == InferenceStrategy.UMBRELLA:
            reasons.add("window_exploration_failure")
    if method == InferenceStrategy.TEMPERED and any(not p.swaps for p in profiles):
        reasons.add("no_temperature_exchange")
    return tuple(sorted(reasons))


def label(v: WeightedEstimate, corr: float, multiple: bool) -> str:
    if multiple and v.name in ("radius_ratio", "impact", "scaled_axis"):
        return "multimodal"
    if v.contraction < 0.1:
        return "prior_dominated"
    if v.contraction < 0.5 or corr > 0.995:
        return "degenerate"
    return "constrained"


def describe(a: StrategyAttempt, r: UmbrellaResult) -> StrategyAttempt:
    corr = np.array(r.correlations)
    # Derived variables can be almost deterministic functions of other
    # parameters. Diagnose geometry on its own standardized correlation block.
    geometry = corr[2:5, 2:5]
    params = []
    for i, v in enumerate(r.estimates):
        strongest = float(
            np.max(
                abs(np.delete(corr[i, : len(corr) - 3], i))
                if i < len(corr) - 3
                else abs(corr[i, : len(corr) - 3])
            )
        )
        params.append(
            ParameterReliability(
                v.name,
                label(v, strongest, r.outcome == GeometryOutcome.MULTIMODAL),
                v,
                None,
                None,
                strongest,
            )
        )
    return replace(
        a,
        parameters=tuple(params),
        correlations=r.correlations,
        rank_draws=r.rank_draws,
        grazing_mass=r.grazing_mass,
        eigenvalues=tuple(map(float, np.linalg.eigvalsh(geometry))),
        predictive=r.checks,
    )


def sensitivity(
    base: StrategyAttempt, others: tuple[StrategyAttempt, ...]
) -> tuple[ParameterReliability, ...]:
    if not others:
        return base.parameters
    result = []
    for v in base.parameters:
        estimates = [
            p.estimate
            for a in others
            for p in a.parameters
            if p.name == v.name and p.estimate is not None
        ]
        if len(estimates) != len(others) or v.estimate is None:
            result.append(replace(v, state="sensitivity_unknown"))
            continue
        ref = v.estimate
        _, lo, hi = ref.intervals[1]
        shift = max(abs(e.median - ref.median) for e in estimates) / max(
            1e-15, (hi - lo) / 2
        )
        _, lo, hi = ref.intervals[3]
        ratios = [
            (e.intervals[3][2] - e.intervals[3][1]) / max(1e-15, hi - lo)
            for e in estimates
        ]
        ratio = max(ratios, key=lambda x: abs(x - 1))
        state = "prior_sensitive" if shift >= 0.5 or not 0.67 < ratio < 1.5 else v.state
        result.append(replace(v, state=state, prior_shift=shift, width_ratio=ratio))
    return tuple(result)
