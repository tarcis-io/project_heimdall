"""Gaussian integration of local continua with proper independent normal priors."""

from math import log, pi

import numpy as np
from scipy.linalg import cholesky_banded, solve_banded  # type: ignore[import-untyped]

from heimdall.core import NoiseLaw, PhysicalBaseline, PopulationConfig

from ..modeling.fitting import _Problem
from ..modeling.transit import Vector
from .target import TransitDensity


class LocalDensity(TransitDensity):
    def __init__(self, p: _Problem, settings: PopulationConfig):
        super().__init__(p, settings.inference)
        self.settings = settings
        self.joint = settings.baseline != PhysicalBaseline.FIXED
        if self.joint:
            self.baseline = np.ones_like(p.y)
        if settings.infer_ar:
            self.names += ("rho",)
            self.lower = np.append(self.lower, 0.0)
            self.upper = np.append(self.upper, 0.99)
            self.width = self.upper - self.lower
        self.same = np.diff(p.group) == 0
        self.cadence = np.median(np.diff(p.t)[self.same])
        self.steps = abs(np.diff(p.t)) / self.cadence
        if settings.moving_average:
            # Four equal taps on a cadence grid, independent between events.
            grid = np.cumsum(np.maximum(1, np.rint(self.steps)))
            grid = np.insert(grid, 0, 0.0)
            band = np.zeros((4, len(p.y)))
            band[0] = 1
            for j in range(1, 4):
                band[j, :-j] = (p.group[j:] == p.group[:-j]) * np.maximum(
                    0, 1 - (grid[j:] - grid[:-j]) / 4
                )
            self.factor = cholesky_banded(band, lower=True)

    def __call__(self, x: Vector) -> tuple[float, float]:
        if not self.valid(x):
            return -np.inf, -np.inf
        ll = self.evaluate(x)[0]
        return ll, ll + self.weight(x)

    def evaluate(
        self, x: Vector, rng: np.random.Generator | None = None
    ) -> tuple[float, Vector, Vector]:
        p = self.p
        m, jitter = self.predict(x)
        law = self.config.likelihood.law
        if law == NoiseLaw.STUDENT:
            return (
                self.noise.log_density(p.y - m, jitter),
                m,
                self.noise.replicate(rng, jitter)
                if rng is not None
                else np.zeros_like(m),
            )
        sigma = np.hypot(p.dy, jitter)
        norm = float(np.log(sigma).sum())
        z = np.zeros_like(m) if rng is None else rng.standard_normal(len(m))
        design = m * self.settings.continuum_sd
        a = np.column_stack((p.y - m, design, design * p.t / p.d)) / sigma[:, None]
        if self.settings.moving_average:
            f = self.factor
            a = solve_banded((3, 0), f, a)
            norm += float(np.log(f[0]).sum())
            noise = f[0] * z
            for j in range(1, 4):
                noise[j:] += f[j, :-j] * z[:-j]
            z = noise
        if law == NoiseLaw.AR1:
            rho = (
                np.where(self.same, x[-1] ** self.steps, 0.0)
                if self.settings.infer_ar
                else self.noise.rho
            )
            s = np.sqrt(1 - rho * rho)
            a[1:] = (a[1:] - rho[:, None] * a[:-1]) / s[:, None]
            norm += float(np.log(s).sum())
            if rng is not None:
                for i, r in enumerate(rho):
                    z[i + 1] = r * z[i] + s[i] * z[i + 1]
        r, u, v = a.T
        cost = r @ r
        if self.joint:
            if self.settings.baseline == PhysicalBaseline.CONSTANT:
                v = np.zeros_like(u)

            def total(w: Vector) -> Vector:
                return np.bincount(p.group, weights=w)

            # LDL' factorization per event, in prior-standardized units.
            d = 1 + total(u * u)
            cross = total(u * v) / d
            e = 1 + total((v - cross[p.group] * u) ** 2) + cross * cross
            h = total(r * u)
            q = total(r * v) - cross * h
            cost += np.sum(np.log(d * e) - h * h / d - q * q / e)
            if rng is not None:
                slope = q / e + rng.normal(size=len(d)) / np.sqrt(e)
                level = h / d - cross * slope + rng.normal(size=len(d)) / np.sqrt(d)
                if self.settings.baseline == PhysicalBaseline.CONSTANT:
                    slope.fill(0)
                m = m + design * (level[p.group] + slope[p.group] * p.t / p.d)
        return float(-norm - 0.5 * (cost + len(r) * log(2 * pi))), m, z * sigma
