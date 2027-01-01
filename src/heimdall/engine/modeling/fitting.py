"""Profile out the per-event continuum during a bounded circular-orbit fit."""

from dataclasses import replace
from math import pi, sin, sqrt
from typing import Any

import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]

from heimdall.core import (
    Baseline,
    CircularTransit,
    FitStatus,
    InvalidInput,
    PhysicalBaseline,
    PhysicalFit,
    PhysicalFitConfig,
    PhysicalModelingResult,
    PhysicalSolution,
    RadiusProfile,
    RefinementConfig,
    TransitCandidate,
    VettingResult,
)

from ..arrays import NumericalCurve
from ..refinement import RefinementContext, predict_windows
from ..refinement.baseline import LocalSeries, reconstruct
from .transit import AnnularTransit, TransitModel, Vector


class _Problem:
    def __init__(
        self,
        curve: NumericalCurve,
        data: LocalSeries,
        fit: PhysicalFit,
        model: TransitModel,
        errors: Vector,
    ):
        self.fit, self.model = fit, model
        self.d = fit.duration_hours / 24
        self.cycles, self.group = np.unique(data.cycles, return_inverse=True)
        self.span = int(self.cycles[-1] - self.cycles[0])
        self.pivot = float(self.cycles[0]) + self.span / 2
        windows = [w for w in data.windows if w.reason is None]
        self.levels = np.array([w.intercept for w in windows], float)
        self.slopes = np.array([w.slope_per_day for w in windows], float)
        self.t = (
            curve.times[data.indices]
            - np.array([w.center_bjd for w in windows])[self.group]
        )
        self.indices = data.indices
        self.y = curve.fluxes[data.indices]
        self.dy = errors[data.indices]
        if fit.config.exposure_seconds is None:
            exposure = np.zeros(len(curve.times))
            for segment in curve.segments:
                exposure[segment.start : segment.stop] = (
                    segment.report.observation.exposure_seconds
                )
            self.exposure = exposure[data.indices]
        else:
            self.exposure = np.full(
                len(self.t), fit.config.exposure_seconds, dtype=float
            )
        # Keep first-to-fourth contact shorter than half the shortest trial orbit.
        self.lower = np.array([-0.25, -0.25, 0.0001, 0, 0.55])
        self.upper = np.array(
            [
                0.25,
                0.25,
                0.5,
                0.9999,
                min(
                    1.7, 0.49 * (fit.candidate.period_days / self.d - 0.25 / self.span)
                ),
            ]
        )
        self.nuisance = {
            PhysicalBaseline.FIXED: 0,
            PhysicalBaseline.CONSTANT: 1,
            PhysicalBaseline.LINEAR: 2,
        }[fit.config.baseline]

    def coordinates(self, x: Vector) -> Vector:
        """Parameterize by duration and b/(1+k), keeping every trial transiting."""
        drift, shift, k, fraction, width = x
        dp = drift * self.d / self.span
        p = self.fit.candidate.period_days + dp
        b = fraction * (1 + k)
        axis = sqrt(b * b + ((1 + k) ** 2 - b * b) / sin(pi * self.d * width / p) ** 2)
        return np.array([p, shift * self.d - self.pivot * dp, k, b, axis])

    def predict(self, x: Vector, n: int) -> tuple[CircularTransit, Vector]:
        p, dt, k, b, axis = map(float, self.coordinates(x))
        orbit = CircularTransit(p, self.fit.candidate.epoch_bjd_tdb + dt, k, b, axis)
        # Use small relative offsets so numerical derivatives survive BJD rounding.
        offsets = self.t - self.d * (
            x[1] + x[0] * (self.cycles[self.group] - self.pivot) / self.span
        )
        config = self.fit.config
        m = self.model.evaluate(
            orbit, offsets, self.exposure, config.limb, config.dilution, n
        )
        if m.shape != offsets.shape or not np.all((m > 0) & (m <= 1)):
            raise FloatingPointError("Invalid transit flux")
        return orbit, m

    def residual(self, m: Vector) -> tuple[Vector, Vector, Vector]:
        # Weighted least squares for y = m * (level + slope * time).
        g, t = self.group, self.t
        levels, slopes = self.levels, self.slopes
        if self.nuisance:
            w = (m / self.dy) ** 2
            wy = m * self.y / self.dy**2
            total = np.bincount(g, w)
            ybar = np.bincount(g, wy) / total
            tbar = np.bincount(g, t * w) / total
            slopes = np.zeros_like(total)
            if self.nuisance == 2:
                u = t - tbar[g]
                slopes = np.bincount(g, u * wy) / np.bincount(g, u * u * w)
            levels = ybar - slopes * tbar
        baseline = levels[g] + slopes[g] * t
        if not np.all(baseline > 0):
            raise FloatingPointError("Nonpositive continuum")
        return self.y - m * baseline, levels, slopes

    def objective(self, x: Vector) -> Vector:
        m = self.predict(x, self.fit.config.samples)[1]
        return np.asarray(self.residual(m)[0] / self.dy)

    def profile(
        self, x: Vector, sigma: float, cost: float
    ) -> tuple[RadiusProfile, ...]:
        points = []
        free = np.array([0, 1, 3, 4])
        for k in (x[2] - sigma, x[2] + sigma):
            delta = None
            if self.lower[2] < k < self.upper[2]:
                trial = least_squares(
                    lambda v, radius=k: self.objective(np.insert(v, 2, radius)),
                    x[free],
                    bounds=(self.lower[free], self.upper[free]),
                    max_nfev=self.fit.config.max_evaluations,
                )
                if trial.success:
                    delta = float(2 * (trial.cost - cost))
            points.append(RadiusProfile(float(k), delta))
        return tuple(points)

    def solve(self) -> PhysicalFit:
        fit = self.fit
        k = np.clip(
            sqrt(fit.candidate.fractional_depth / (1 - fit.config.dilution)),
            0.0002,
            0.49,
        )
        starts = [
            least_squares(
                self.objective,
                [0, 0, k, b, 1],
                bounds=(self.lower, self.upper),
                max_nfev=fit.config.max_evaluations,
            )
            for b in (0.15, 0.65, 0.92)
        ]
        return self.finish(starts)

    def finish(self, starts: list[Any]) -> PhysicalFit:
        fit = replace(
            self.fit,
            start_chi_squares=tuple(
                float(2 * s.cost) if s.success else None for s in starts
            ),
        )
        valid = [s for s in starts if s.success]
        if not valid:
            return replace(fit, status=FitStatus.LIMIT)
        best = min(valid, key=lambda s: s.cost)
        x = best.x
        orbit, m = self.predict(x, fit.config.samples)
        fine = self.predict(x, 2 * fit.config.samples + 1)[1]
        integration = float(np.max(abs(fine - m)) * 1e6)
        residual, levels, slopes = self.residual(m)
        box = self.residual(
            1 - fit.candidate.fractional_depth * (abs(self.t) <= self.d / 2)
        )[0]
        dof = len(m) - 5 - self.nuisance * fit.events
        chi = float(2 * best.cost / dof)
        adjacent = np.diff(self.group) == 0
        norm = float(residual @ residual)
        lag = (
            float(np.sum(residual[:-1][adjacent] * residual[1:][adjacent]) / norm)
            if norm
            else 0.0
        )
        _, singular, vt = np.linalg.svd(best.jac, full_matrices=False)
        condition = (
            float(singular[0] / max(singular[-1], 1e-100)) if singular[0] else 1e100
        )
        warnings = []
        for flag, issue in (
            (fit.events < 3, "sparse_events"),
            (orbit.duration_hours * 3600 < 3 * np.max(self.exposure), "underresolved"),
            (orbit.impact + orbit.radius_ratio >= 1, "grazing"),
            (np.any(np.minimum(x - self.lower, self.upper - x) < 1e-5), "boundary"),
            (
                any(s.cost - best.cost < 1 and abs(s.x[3] - x[3]) > 0.1 for s in valid),
                "ambiguous_geometry",
            ),
            (abs(lag) > 0.2, "correlated_residuals"),
            (chi > 2, "poor_fit"),
            (integration > 1, "integration_error"),
        ):
            if flag:
                warnings.append(issue)
        covariance: tuple[tuple[float, ...], ...] = ()
        profile: tuple[RadiusProfile, ...] = ()
        if condition > 1e7:
            warnings.append("degenerate")
        else:
            # Propagate the profiled Jacobian back into physical coordinates.
            transform = np.column_stack(
                [
                    (self.coordinates(x + h) - self.coordinates(x - h)) / 2e-6
                    for h in np.eye(5) * 1e-6
                ]
            )
            factor = transform @ vt.T / singular
            cov = (factor @ factor.T) * max(1.0, chi)
            covariance = tuple(tuple(map(float, row)) for row in cov)
            if fit.config.profile:
                profile = self.profile(x, sqrt(cov[2, 2]), best.cost)
                if any(
                    p.delta_chi_square is None or p.delta_chi_square < -0.001
                    for p in profile
                ):
                    warnings.append("profile_unresolved")
        baselines = tuple(
            (int(c), float(a), float(b))
            for c, a, b in zip(self.cycles, levels, slopes, strict=True)
        )
        solution = PhysicalSolution(
            orbit,
            baselines,
            sqrt(norm / len(m)) * 1e6,
            sqrt(float(np.mean(box**2))) * 1e6,
            chi,
            lag,
            integration,
            condition,
            covariance,
            profile,
            tuple(warnings),
        )
        return replace(fit, status=FitStatus.CONVERGED, solution=solution)


_MODEL = AnnularTransit()


def fit_transit(
    curve: NumericalCurve,
    candidate: TransitCandidate,
    duration_hours: float,
    config: PhysicalFitConfig,
    model: TransitModel = _MODEL,
) -> PhysicalFit:
    """Fit original normalized rows with measured uncertainties and exposure times."""
    prepared = prepare(curve, candidate, duration_hours, config, model)
    if isinstance(prepared, PhysicalFit):
        return prepared
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return prepared.solve()
    except (ArithmeticError, np.linalg.LinAlgError, ValueError):
        return replace(prepared.fit, status=FitStatus.NUMERICAL)


def prepare(
    curve: NumericalCurve,
    candidate: TransitCandidate,
    duration_hours: float,
    config: PhysicalFitConfig,
    model: TransitModel = _MODEL,
) -> PhysicalFit | _Problem:
    if curve.detrending or not 0 < duration_hours < float("inf"):
        raise InvalidInput("Expected normalized input and a positive finite duration")
    if config.exposure_seconds is None and not curve.segments:
        raise InvalidInput("Supply exposure seconds for unsegmented data")
    fit = PhysicalFit(
        candidate, duration_hours, config, model.identity, FitStatus.SUPPORT, 0, 0
    )
    # A broad eclipse may be retained by vetting but cannot initialize this
    # detached-orbit search with room for the timing bounds.
    if duration_hours >= 10 * candidate.period_days or len(curve.times) < 2:
        return fit
    try:
        windows = predict_windows(
            curve, candidate, duration_hours, 1.5, RefinementConfig()
        )
    except OverflowError:
        return replace(fit, status=FitStatus.TOO_MANY)
    data = reconstruct(curve, windows, Baseline.LINEAR)
    fit = replace(fit, events=len(np.unique(data.cycles)), samples=len(data.indices))
    errors = curve.uncertainties
    if fit.events < 2 or errors is None:
        return fit
    return _Problem(curve, data, fit, model, errors)


def fit_candidates(
    curve: NumericalCurve,
    vetting: VettingResult,
    config: PhysicalFitConfig,
    model: TransitModel = _MODEL,
) -> PhysicalModelingResult:
    """Append physical diagnostics in vetting order, retaining all prior evidence."""
    RefinementContext(curve, vetting.refinement.handoff)
    peaks = (v.source.preferred for v in vetting.candidates)
    return PhysicalModelingResult(
        vetting,
        tuple(
            fit_transit(curve, p.candidate, p.duration_hours, config, model)
            for p in peaks
        ),
    )
