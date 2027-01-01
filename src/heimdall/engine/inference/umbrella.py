"""Independent window chains, checked before any posterior reconstruction is released."""

from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d  # type: ignore[import-untyped]
from scipy.signal import find_peaks  # type: ignore[import-untyped]

from heimdall.core import GeometryOutcome as Outcome
from heimdall.core import (
    InvalidInput,
    PhysicalFit,
    PriorComparison,
    TransitAssessment,
    UmbrellaConfig,
    UmbrellaResult,
    WeightedEstimate,
    WindowAudit,
)

from ..arrays import NumericalCurve
from ..modeling.fitting import prepare
from ..modeling.transit import AnnularTransit, Vector
from .adaptation import Walk, advance, fingerprint, initialize, restore, save
from .continuum import LocalDensity
from .diagnostics import diagnose
from .predictive import predictive_checks
from .reconstruction import reconstruct
from .regions import optimize_regions
from .summaries import derived

LEVELS = (0.50, 0.68, 0.90, 0.95, 0.99)
_DEFAULT = UmbrellaConfig()


def classify(estimates: tuple[WeightedEstimate, ...], multimodal: bool) -> Outcome:
    if multimodal:
        return Outcome.MULTIMODAL
    contraction = min(v.contraction for v in estimates[2:5])
    if contraction < 0.1:
        return Outcome.PRIOR
    if contraction < 0.5:
        return Outcome.DEGENERATE
    return Outcome.IDENTIFIED


def summarize_windows(
    target: LocalDensity,
    result: UmbrellaResult,
    prior: Vector,
    samples: Vector,
    w: Vector,
) -> UmbrellaResult:
    x = samples.reshape(-1, samples.shape[-1])
    names = target.names + ("inclination_degrees", "duration_hours", "ingress_hours")
    values = derived(x)
    base = derived(prior)
    estimates = []
    for j, name in enumerate(names):
        col = values[:, j]
        order = col.argsort()

        cumulative = w[order].cumsum()

        def q(p: float, idx: Vector = col[order], cdf: Vector = cumulative) -> float:
            return float(np.interp(p, cdf, idx))

        bands = tuple(
            (level, q((1 - level) / 2), q((1 + level) / 2)) for level in LEVELS
        )
        width = np.ptp(np.quantile(base[:, j], [0.025, 0.975]))
        estimates.append(
            WeightedEstimate(
                name,
                q(0.5),
                bands,
                float(1 - (bands[3][2] - bands[3][1]) / max(1e-15, width)),
            )
        )
    centered = values - w @ values
    cov = (centered.T * w) @ centered
    sd = np.sqrt(np.maximum(1e-30, cov.diagonal()))
    rng = np.random.default_rng([target.config.sampler.seed, 112])
    # One posterior draw per independent reconstruction for SBC.
    ranks = []
    for replica, weights in zip(samples, w.reshape(len(samples), -1), strict=True):
        draw = replica.reshape(-1, x.shape[1])[
            rng.choice(len(weights), p=weights / weights.sum())
        ]
        ranks.append(tuple(map(float, draw)))
    reps = x[rng.choice(len(x), target.config.sampler.predictive_draws * 4, p=w)]
    predictive, checks = predictive_checks(target, reps, rng)
    hist = np.histogram(x[:, 2], bins=48, weights=w)[0]
    smooth = gaussian_filter1d(hist, 1.5)
    peaks = find_peaks(np.r_[0.0, smooth, 0.0], prominence=0.15 * smooth.max())[0]
    return replace(
        result,
        outcome=classify(tuple(estimates), len(peaks) > 1),
        estimates=tuple(estimates),
        grazing_mass=float(w @ (x[:, 2] + x[:, 3] >= 1)),
        correlations=tuple(tuple(map(float, row)) for row in cov / np.outer(sd, sd)),
        predictive=predictive,
        checks=checks,
        rank_draws=tuple(ranks),
    )


def _run(
    curve: NumericalCurve,
    source: TransitAssessment,
    c: UmbrellaConfig,
    folder: Path | None,
) -> UmbrellaResult:
    result = UmbrellaResult(source, c, Outcome.FAILURE)
    f = source.fit
    model = AnnularTransit()
    if f.backend != model.identity:
        raise InvalidInput("Supply an annular transit assessment")
    p = prepare(curve, f.candidate, f.duration_hours, f.config, model)
    if isinstance(p, PhysicalFit):
        return replace(result, outcome=Outcome.INSUFFICIENT, reason=p.status.value)
    cfg = c.model.inference.sampler
    try:
        target = LocalDensity(p, c.model)
        prior = target.prior_sample(np.random.default_rng([cfg.seed, 111]))
        starts, options = optimize_regions(target, source, prior)
        result = replace(result, starts=starts)
        key = fingerprint(target, c, options)
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
        states: dict[tuple[int, int], Walk] = {}
        previous = 0.0
        for n in (cfg.draws, *c.stages):
            windows = []
            blocks = []
            for j, center in enumerate(c.centers):
                runs = []
                for i in range(cfg.chains):
                    path = (
                        folder / f"{key}-{j}-{i}-{n}.npz"
                        if folder is not None
                        else None
                    )
                    if path is not None and path.exists():
                        state = restore(path, target, n)
                    else:
                        first = (j, i) not in states
                        state = (
                            initialize(target, c, options, i, j)
                            if first
                            else states[j, i]
                        )
                        advance(state, target, c, j, n, first)
                        if path is not None:
                            save(path, state)
                    states[j, i] = state
                    runs.append(state)
                block = np.stack([a.draws for a in runs])
                blocks.append(block)
                expanded = derived(block.reshape(-1, block.shape[-1])).reshape(
                    cfg.chains, n, -1
                )
                checks = tuple(diagnose(v, cfg) for v in expanded.transpose(2, 0, 1))
                windows.append(
                    WindowAudit(center, tuple(a.accepted / n for a in runs), checks)
                )
            samples = np.stack(blocks, axis=1)
            audit, weights = reconstruct(samples, c)
            result = replace(
                result,
                windows=tuple(windows),
                budgets=(*result.budgets, n),
                reconstruction=audit,
            )
            stats = [v for window in windows for v in window.diagnostics]
            if not all(v.passed for v in stats):
                result = replace(result, outcome=Outcome.EXPLORATION)
            elif weights is None or not audit.stable:
                result = replace(result, outcome=Outcome.NORMALIZATION)
            else:
                return summarize_windows(target, result, prior, samples, weights)
            current = min(min(v.bulk_ess, v.tail_ess) for v in stats)
            if current < previous * c.min_growth:
                return replace(result, reason="Effective sample size stalled")
            previous = current
        return result
    except (
        ValueError,
        ArithmeticError,
        np.linalg.LinAlgError,
        RuntimeError,
        KeyError,
        OSError,
        EOFError,
        BadZipFile,
    ) as exc:
        return replace(result, outcome=Outcome.FAILURE, reason=str(exc))


def compare(base: UmbrellaResult, other: UmbrellaResult) -> PriorComparison:
    if base.grazing_mass is None or other.grazing_mass is None:
        return PriorComparison(other.outcome)

    def limits(r: UmbrellaResult) -> Vector:
        return np.array(
            [
                [s.median, *(v for band in s.intervals for v in band[1:])]
                for s in r.estimates[2:5]
            ]
        )

    a, b = limits(base), limits(other)
    width = np.maximum(1e-15, a[:, 8] - a[:, 7])
    ratio = (b[:, 8] - b[:, 7]) / width
    return PriorComparison(
        other.outcome,
        float(
            np.max(abs(a[:, 0] - b[:, 0]) / np.maximum(1e-15, (a[:, 4] - a[:, 3]) / 2))
        ),
        float(ratio[np.argmax(abs(ratio - 1))]),
        abs(base.grazing_mass - other.grazing_mass),
        float(np.max(abs(a - b).mean(axis=1) / width)),
    )


def infer_umbrella(
    curve: NumericalCurve,
    source: TransitAssessment,
    config: UmbrellaConfig = _DEFAULT,
    *,
    checkpoint_dir: Path | None = None,
) -> UmbrellaResult:
    result = _run(curve, source, config, checkpoint_dir)
    comparisons = tuple(
        compare(
            result,
            _run(
                curve,
                source,
                replace(config, model=replace(config.model, inference=alt), refits=()),
                checkpoint_dir,
            ),
        )
        for alt in config.refits
    )
    stable = None
    if comparisons and all(v.shift is not None for v in comparisons):
        stable = all(
            v.shift is not None
            and v.shift < 0.5
            and v.mass_change is not None
            and v.mass_change < 0.1
            and v.width_ratio is not None
            and 0.67 < v.width_ratio < 1.5
            for v in comparisons
        )
    return replace(result, comparisons=comparisons, prior_stable=stable)
