"""Candidate-local strategies with one likelihood and explicit attempt history."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Protocol
from zipfile import BadZipFile

import numpy as np

from heimdall.core import (
    GeometryOutcome,
    GeometryState,
    InvalidInput,
    NestedRun,
    ParameterReliability,
    PhysicalFit,
    StrategyAttempt,
    StrategyConfig,
    StrategyResult,
    TransitAssessment,
    UmbrellaResult,
)
from heimdall.core import InferenceStrategy as Method

from ..arrays import NumericalCurve
from ..modeling.fitting import prepare
from ..modeling.transit import AnnularTransit, Vector
from .continuum import LocalDensity
from .reconstruction import reconstruct
from .regions import optimize_regions
from .strategy_cache import cached_chain
from .strategy_diagnostics import describe, failures, inspect_window, sensitivity
from .umbrella import summarize_windows

_DEFAULT = StrategyConfig()


class NestedBackend(Protocol):
    """Return independently weighted physical draws and evidence metadata."""

    def __call__(
        self, target: LocalDensity, seed: int
    ) -> tuple[Vector, Vector, NestedRun]: ...


class ProfiledDensity(LocalDensity):
    calls = 0

    def evaluate(
        self, x: Vector, rng: np.random.Generator | None = None
    ) -> tuple[float, Vector, Vector]:
        self.calls += 1
        return super().evaluate(x, rng)


def route(a: TransitAssessment) -> tuple[Method, str]:
    geometry = a.geometry
    if geometry and geometry.state in (GeometryState.POSSIBLE, GeometryState.GRAZING):
        return Method.UMBRELLA, "contact_geometry"
    if (
        len(
            {
                m.orbit.radius_ratio + m.orbit.impact >= 1
                for m in a.modes
                if m.delta_chi_square <= 10
            }
        )
        > 1
    ):
        return Method.TEMPERED, "competing_modes"
    if geometry and geometry.state == GeometryState.RESOLVED:
        return Method.METROPOLIS, "resolved_geometry"
    return Method.DIFFERENTIAL, "weak_geometry"


def _nested(
    target: LocalDensity, backend: NestedBackend, a: StrategyAttempt
) -> tuple[StrategyAttempt, Vector, Vector]:
    cfg = target.config.sampler
    weights = []
    quantiles = []
    runs = []
    samples = []
    masses = []
    for i in range(2):
        x, w, run = backend(target, cfg.seed + i)
        if not (
            x.ndim == 2
            and x.shape == (len(w), len(target.names))
            and w.shape == (len(x),)
            and np.all(w >= 0)
            and run.calls > 0
            and np.isclose(run.effective_size, 1 / (w @ w))
            and np.isclose(w.sum(), 1.0)
            and all(target.valid(row) for row in x)
            and np.isfinite(
                [run.effective_size, run.log_evidence, run.evidence_error]
            ).all()
        ):
            raise InvalidInput("Invalid nested result")
        runs.append(run)
        masses.append(float(w @ (x[:, 2] + x[:, 3] >= 1)))
        samples.append(x)
        weights.append(w / w.sum())
        marginal = []
        for column in x.T:
            order = column.argsort()
            marginal.append(
                np.interp([0.025, 0.5, 0.975], w[order].cumsum(), column[order])
            )
        quantiles.append(marginal)
    u, v = runs
    q = np.array(quantiles).transpose(2, 0, 1)
    shift = np.max(
        abs(q[1, 0] - q[1, 1]) / np.maximum(1e-15, (q[2] - q[0]).mean(axis=0))
    )
    flags = tuple(
        code
        for code, bad in (
            ("nested_budget", any(r.calls >= r.limit for r in runs)),
            (
                "nested_precision",
                any(
                    r.effective_size < max(400, cfg.min_bulk)
                    or not 0 <= r.evidence_error < 0.5
                    for r in runs
                ),
            ),
            (
                "nested_disagreement",
                shift >= 0.1
                or abs(masses[0] - masses[1]) >= 0.05
                or abs(u.log_evidence - v.log_evidence)
                >= 3 * np.hypot(u.evidence_error, v.evidence_error),
            ),
        )
        if bad
    )
    # Give both repeats half the mass, retaining their original quadrature weights.
    size = max(map(len, samples))
    cube = np.stack(
        [np.pad(x, ((0, size - len(x)), (0, 0)), mode="edge") for x in samples]
    )[:, None, :, :]
    mass = np.concatenate([np.pad(w, (0, size - len(w))) for w in weights]) / 2
    return replace(a, nested=tuple(runs), failures=flags), cube, mass


def _attempt(
    target: ProfiledDensity,
    source: TransitAssessment,
    c: StrategyConfig,
    method: Method,
    reason: str,
    backend: NestedBackend | None,
    folder: Path | None,
) -> StrategyAttempt:
    a = StrategyAttempt(method, reason, ())
    cfg = target.config.sampler
    prior = target.prior_sample(np.random.default_rng([cfg.seed, 111]))
    if method == Method.NESTED:
        if backend is None:
            return replace(a, failures=("backend_unavailable",))
        a, samples, weights = _nested(target, backend, a)
    else:
        start_calls = target.calls
        _, starts = optimize_regions(target, source, prior)
        a = replace(a, setup_calls=target.calls - start_calls)
        audits = []
        blocks = []
        biased = method == Method.UMBRELLA
        for j, center in enumerate(c.windows.centers if biased else (None,)):
            chains = [
                cached_chain(target, starts, i, j, method, c, folder)
                for i in range(cfg.chains)
            ]
            audits.append(inspect_window(target, chains, center))
            blocks.append(np.stack([run.samples for run in chains]))
        samples = np.stack(blocks, axis=1)
        issues = failures(tuple(audits), method)
        if biased:
            audit, w = reconstruct(samples, c.windows)
            a = replace(a, reconstruction=audit)
            if w is None or not audit.stable:
                return replace(
                    a,
                    windows=tuple(audits),
                    failures=(*issues, "window_normalization_failure"),
                )
            weights = w
            audits = [
                replace(window, mass=mass)
                for window, mass in zip(audits, audit.normalizers, strict=True)
            ]
        else:
            n = cfg.chains * cfg.draws
            weights = np.full(n, 1 / n)
            occupancy = (samples[:, 0, :, 2] + samples[:, 0, :, 3] >= 1).mean(axis=1)
            if np.ptp(occupancy) > 0.15 or (
                reason == "competing_modes"
                and np.all(occupancy == occupancy[0])
                and occupancy[0] in (0.0, 1.0)
            ):
                issues = (*issues, "mode_disagreement")
        a = replace(a, windows=tuple(audits), failures=issues)
    if a.failures:
        return a
    summary = summarize_windows(
        target,
        UmbrellaResult(source, c.windows, GeometryOutcome.FAILURE),
        prior,
        samples,
        weights,
    )
    return describe(a, summary)


def infer_strategy(
    curve: NumericalCurve,
    source: TransitAssessment,
    config: StrategyConfig = _DEFAULT,
    *,
    nested: NestedBackend | None = None,
    checkpoint_dir: Path | None = None,
) -> StrategyResult:
    f = source.fit
    model = AnnularTransit()
    if f.backend != model.identity:
        raise InvalidInput("Expected an annular assessment")
    p = prepare(curve, f.candidate, f.duration_hours, f.config, model)
    method, reason = (
        route(source)
        if config.strategy == Method.AUTOMATIC
        else (config.strategy, "explicit")
    )
    if isinstance(p, PhysicalFit):
        return StrategyResult(
            source,
            config,
            (StrategyAttempt(method, reason, ("insufficient_support",)),),
            (),
            (),
        )

    def run(c: StrategyConfig, m: Method, why: str) -> StrategyAttempt:
        start = perf_counter()
        try:
            attempt = _attempt(
                ProfiledDensity(p, c.windows.model),
                source,
                c,
                m,
                why,
                nested,
                checkpoint_dir,
            )
        except (
            ValueError,
            KeyError,
            OSError,
            BadZipFile,
            EOFError,
            RuntimeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ) as exc:
            attempt = StrategyAttempt(m, why, ("numerical_failure", str(exc)))
        return replace(attempt, elapsed_seconds=perf_counter() - start)

    attempts = [run(config, method, reason)]
    if attempts[0].failures and config.fallback and config.fallback != method:
        attempts.append(run(config, config.fallback, "failed_primary"))
    base = attempts[-1]
    alternatives = tuple(
        run(
            replace(
                config,
                windows=replace(
                    config.windows,
                    model=replace(config.windows.model, inference=inf),
                    refits=(),
                ),
            ),
            base.strategy,
            "prior_refit",
        )
        for inf in config.windows.refits
        if not base.failures
    )
    params = sensitivity(base, alternatives)
    if base.failures:
        params = tuple(
            ParameterReliability(v.name, "unresolved", None, None, None, None)
            for v in source.parameters
        )
    return StrategyResult(source, config, tuple(attempts), alternatives, params)
