"""Opt-in Phase 10.1 assessment. Preserve the box and upstream decisions."""

from dataclasses import astuple, replace
from math import asin, pi, sqrt
from typing import Any

import numpy as np

from heimdall.core import (
    AssessmentConfig,
    CircularTransit,
    ConstraintState,
    FitStatus,
    GeometryDiagnostics,
    GeometryState,
    ModelingAssessment,
    OrbitMode,
    ParameterAssessment,
    PhysicalFit,
    PhysicalFitConfig,
    PhysicalUncertainty,
    TransitAssessment,
    TransitCandidate,
    VettingResult,
)

from ..arrays import NumericalCurve
from ..refinement import RefinementContext
from .fitting import _Problem, prepare
from .optimization import explore, optimize
from .profiles import Scan, intervals, scan
from .transit import AnnularTransit, TransitModel, Vector
from .uncertainty import errors

_SETTINGS = AssessmentConfig()
_DEFAULT_MODEL = AnnularTransit()
_NAMES = tuple(CircularTransit.__dataclass_fields__)


def _failed(fit: PhysicalFit, settings: AssessmentConfig) -> TransitAssessment:
    return TransitAssessment(
        fit,
        settings,
        tuple(
            ParameterAssessment(
                name,
                ConstraintState.INSUFFICIENT,
                PhysicalUncertainty.UNAVAILABLE,
                (),
                (),
                None,
            )
            for name in _NAMES
        ),
    )


def _geometry(
    p: _Problem,
    best: Any,
    orbit: CircularTransit,
    modes: tuple[OrbitMode, ...],
    cov: Vector,
) -> GeometryDiagnostics:
    k, b, a = orbit.radius_ratio, orbit.impact, orbit.scaled_axis
    outer = orbit.duration_hours / 48
    inner = (
        orbit.period_days
        / (2 * pi)
        * asin(sqrt(max(0.0, (1 - k) ** 2 - b * b) / (a * a - b * b)))
    )
    ingress = (outer - inner) * 86400
    t = p.t - p.d * (best.x[1] + best.x[0] * (p.cycles[p.group] - p.pivot) / p.span)
    half = p.exposure / 172800
    # Count independent exposure centers in each contact interval. Full support
    # requires the entire exposure to lie between second and third contact.
    left = int(np.sum((t >= -outer) & (t < -inner)))
    right = int(np.sum((t > inner) & (t <= outer)))
    full = int(np.sum(abs(t) + half <= inner))
    ratio = float(np.max(p.exposure) / ingress)
    correlations: tuple[tuple[float, ...], ...] = ()
    possible = any(m.orbit.impact + m.orbit.radius_ratio >= 1 for m in modes)
    if cov.size:
        sd = np.sqrt(np.diag(cov))
        correlations = tuple(
            tuple(map(float, row)) for row in cov / np.maximum(np.outer(sd, sd), 1e-100)
        )
        possible |= (
            b + k + 1.96 * sqrt(max(0.0, cov[2, 2] + cov[3, 3] + 2 * cov[2, 3])) >= 1
        )
    if b + k >= 1:
        state = GeometryState.GRAZING
    elif possible:
        state = GeometryState.POSSIBLE
    elif not cov.size or not full or not min(left, right):
        state = GeometryState.UNRESOLVED
    elif ratio > 1 or min(left, right) < len(p.cycles):
        state = GeometryState.PARTIAL
    else:
        state = GeometryState.RESOLVED
    return GeometryDiagnostics(
        state,
        len(p.cycles),
        ingress,
        left,
        right,
        full,
        ratio,
        tuple(map(float, np.linalg.svd(best.jac, compute_uv=False))),
        correlations,
    )


def _experiments(
    curve: NumericalCurve, p: _Problem, best: Any, settings: AssessmentConfig
) -> tuple[tuple[str, CircularTransit | None], ...]:
    output = []
    for experiment in settings.experiments:
        result = None
        try:
            q = prepare(
                curve, p.fit.candidate, p.fit.duration_hours, experiment.config, p.model
            )
            # Identical rows and timing imply identical support.
            assert isinstance(q, _Problem)
            trial = optimize(q, best.x, axis=experiment.axis_constraint)
            if trial.success:
                result = q.predict(trial.x, experiment.config.samples)[0]
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            # A bad auxiliary assumption must not erase a valid primary fit.
            result = None
        output.append((experiment.name, result))
    return tuple(output)


def _assess(
    curve: NumericalCurve, p: _Problem, settings: AssessmentConfig
) -> TransitAssessment:
    starts = explore(p)
    fit = p.finish(starts)
    if fit.solution is None:
        return _failed(fit, settings)
    best = min((s for s in starts if s.success), key=lambda s: s.cost)
    d = p.d
    dp = 0.25 * d / p.span
    dt = 0.25 * d + abs(p.pivot) * dp
    c = fit.candidate
    bounds = (
        (c.period_days - dp, c.period_days + dp),
        (c.epoch_bjd_tdb - dt, c.epoch_bjd_tdb + dt),
        (0.0001, 0.5),
        (0.0, 1.5),
        (1.0, 1.5 / np.sin(pi * d * 0.55 / (c.period_days + dp))),
    )
    scales = np.array([(b - a) for a, b in bounds])
    restarted = False
    profiles: dict[int, Scan] = {}
    while True:
        assert fit.solution
        cov = np.array(fit.solution.covariance)
        sigma = np.sqrt(np.diag(cov)) if cov.size else scales * 0.02
        if not settings.profile_steps:
            break
        trials = []
        for j, step in enumerate(np.clip(sigma, scales * 1e-7, scales * 0.1)):
            profiles[j], minimum = scan(p, best, j, float(step), settings.profile_steps)
            if minimum is not best.x and not restarted:
                trials.append(optimize(p, minimum))
        improvements = [s for s in trials if s.success and s.cost < best.cost - 0.0005]
        if not improvements:
            break
        restarted = True
        starts.extend(improvements)
        best = min(improvements, key=lambda s: s.cost)
        fit = p.finish(starts)
    assert fit.solution
    orbit = fit.solution.orbit
    modes = tuple(
        OrbitMode(
            p.predict(s.x, fit.config.samples)[0],
            float(2 * (s.cost - best.cost)),
            s.strategy,
        )
        for s in starts
        if s.success and s.cost - best.cost <= 2
    )
    geometry = _geometry(p, best, orbit, modes, cov)
    estimates = errors(p, best, settings, cov) if cov.size else {}
    experiments = _experiments(curve, p, best, settings)
    parameters = []
    for j, name in enumerate(_NAMES):
        value = astuple(orbit)[j]
        shifts = [abs(astuple(o)[j] - value) for _, o in experiments if o]
        sensitivity = max(shifts, default=None)
        points = profiles.get(j, ())
        bands = intervals(
            value, bounds[j], {key: float(v[j]) for key, v in estimates.items()}, points
        )
        main = [b for b in bands if b.method == "envelope" and b.level == 0.68]
        geometry_issue = j >= 2 and geometry.state != GeometryState.RESOLVED
        if any(len(b.regions) > 1 for b in bands) or any(
            abs(astuple(m.orbit)[j] - value) > scales[j] * 0.05 for m in modes
        ):
            state = ConstraintState.MULTIMODAL
        elif not cov.size:
            state = ConstraintState.DEGENERATE
        elif min(value - bounds[j][0], bounds[j][1] - value) < scales[j] * 1e-5:
            state = ConstraintState.BOUNDARY
        elif not main[0].informative or (
            j >= 2 and estimates["envelope"][j] > max(0.0001, value) * 0.5
        ):
            state = ConstraintState.UNIDENTIFIABLE
        elif (
            geometry_issue
            or fit.events < 3
            or (sensitivity or 0) > sigma[j]
            or any(delta is not None and delta < -0.001 for _, delta in points)
            or any(
                b.method == "profile" and b.level == 0.68 and not b.informative
                for b in bands
            )
            or set(fit.solution.warnings)
            & {"correlated_residuals", "integration_error", "poor_fit"}
        ):
            state = ConstraintState.WEAK
        else:
            state = ConstraintState.WELL_CONSTRAINED
        calibration = (
            PhysicalUncertainty.UNCALIBRATED
            if state == ConstraintState.WELL_CONSTRAINED
            else PhysicalUncertainty.UNRELIABLE
        )
        parameters.append(
            ParameterAssessment(
                name,
                state,
                calibration if bands else PhysicalUncertainty.UNAVAILABLE,
                bands,
                points,
                sensitivity,
            )
        )
    return TransitAssessment(
        fit, settings, tuple(parameters), geometry, modes, experiments, restarted
    )


def assess_transit(
    curve: NumericalCurve,
    candidate: TransitCandidate,
    duration_hours: float,
    config: PhysicalFitConfig,
    settings: AssessmentConfig = _SETTINGS,
    model: TransitModel = _DEFAULT_MODEL,
) -> TransitAssessment:
    """Use adaptive profiles in place of the Phase 10 two-point radius diagnostic."""
    p = prepare(curve, candidate, duration_hours, replace(config, profile=False), model)
    if isinstance(p, PhysicalFit):
        return _failed(p, settings)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _assess(curve, p, settings)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return _failed(replace(p.fit, status=FitStatus.NUMERICAL), settings)


def assess_candidates(
    curve: NumericalCurve,
    vetting: VettingResult,
    config: PhysicalFitConfig,
    settings: AssessmentConfig = _SETTINGS,
    model: TransitModel = _DEFAULT_MODEL,
) -> ModelingAssessment:
    RefinementContext(curve, vetting.refinement.handoff)
    peaks = (v.source.preferred for v in vetting.candidates)
    return ModelingAssessment(
        vetting,
        tuple(
            assess_transit(
                curve, p.candidate, p.duration_hours, config, settings, model
            )
            for p in peaks
        ),
    )
