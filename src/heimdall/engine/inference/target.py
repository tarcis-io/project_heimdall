"""Physical coordinates avoid implicit optimizer-coordinate priors."""

from dataclasses import astuple
from math import pi, sin, sqrt

import numpy as np
from scipy.special import ndtr, ndtri  # type: ignore[import-untyped]

from heimdall.core import (
    CircularTransit,
    InferenceConfig,
    InvalidInput,
    NoiseLaw,
    PhysicalPrior,
    QuadraticLimbDarkening,
    TransitAssessment,
)

from ..modeling.fitting import _Problem
from ..modeling.transit import Vector
from .likelihood import ObservationNoise


class TransitDensity:
    def __init__(self, p: _Problem, config: InferenceConfig):
        self.p = p
        self.config = config
        self.noise = ObservationNoise(p, config.likelihood)
        self.baseline = (
            np.ones_like(p.y)
            if config.likelihood.unit_baseline
            else p.levels[p.group] + p.slopes[p.group] * p.t
        )
        c = p.fit.candidate
        dp = 0.25 * p.d / p.span
        dt = 0.25 * p.d + abs(p.pivot) * dp
        self.cycles = p.cycles[p.group]
        self.ends = p.cycles[[0, -1]]
        priors = {
            v.name: v
            for v in (
                PhysicalPrior("period_days", c.period_days - dp, c.period_days + dp),
                PhysicalPrior(
                    "epoch_bjd_tdb", c.epoch_bjd_tdb - dt, c.epoch_bjd_tdb + dt
                ),
                PhysicalPrior("radius_ratio", 0.0001, 0.5),
                PhysicalPrior("impact", 0, 1.5),
                PhysicalPrior(
                    "scaled_axis", 1, 1.5 / sin(0.3 * pi * p.d / (c.period_days + dp))
                ),
            )
        }
        if config.likelihood.law == NoiseLaw.JITTER:
            priors["jitter"] = PhysicalPrior("jitter", 0.0, float(10 * np.median(p.dy)))
        priors.update({v.name: v for v in config.priors})
        self.names = tuple(priors)
        self.lower = np.array([v.lower for v in priors.values()], float)
        self.upper = np.array([v.upper for v in priors.values()], float)
        self.width = self.upper - self.lower
        self.normal = [
            (i, v.gaussian)
            for i, v in enumerate(priors.values())
            if v.gaussian is not None
        ]
        self.fixed = dict(
            u1=p.fit.config.limb.u1,
            u2=p.fit.config.limb.u2,
            dilution=p.fit.config.dilution,
            jitter=0.0,
        )

    def valid(self, x: Vector) -> bool:
        if not np.all((self.lower <= x) & (x <= self.upper)):
            return False
        period, epoch, k, b, a = x[:5]
        c = self.p.fit.candidate
        shifts = (period - c.period_days) * self.ends + (epoch - c.epoch_bjd_tdb)
        extra = self.fixed | dict(zip(self.names[5:], x[5:], strict=True))
        u, v = extra["u1"], extra["u2"]
        return bool(
            period > 0
            and 0 < k < 1
            and 0 <= b < 1 + k < a
            and 0 <= u <= 2
            and -u / 2 <= v <= 1 - u
            and 0 <= extra["dilution"] < 1
            and extra["jitter"] >= 0
            and np.max(abs(shifts)) <= 0.5 * self.p.d
            and 0.3 * self.p.d
            <= CircularTransit(*x[:5]).duration_hours / 24
            <= 2 * self.p.d
        )

    def density_weight(self, x: Vector) -> float:
        if self.config.density is None:
            return 0.0
        mean, sd = self.config.density
        rho = 3 * pi * x[4] ** 3 / (6.67430e-11 * (86400 * x[0]) ** 2)
        # An independent density measurement contributes a likelihood factor.
        return float(-0.5 * ((rho - mean) / sd) ** 2)

    def weight(self, x: Vector) -> float:
        return self.density_weight(x) - sum(
            0.5 * ((float(x[i]) - mean) / sd) ** 2 for i, (mean, sd) in self.normal
        )

    def prior_sample(self, rng: np.random.Generator) -> Vector:
        # Draw each truncated Gaussian by inverse CDF, then condition on the
        # joint transit domain. Resample the optional density constraint.
        pool = rng.uniform(self.lower, self.upper, size=(4096, len(self.names)))
        for j, (mean, sd) in self.normal:
            limits = ndtr((np.array([self.lower[j], self.upper[j]]) - mean) / sd)
            pool[:, j] = mean + sd * ndtri(rng.uniform(*limits, size=len(pool)))
        valid = np.array([x for x in pool if self.valid(x)])
        if len(valid) < 16:
            raise InvalidInput("Insufficient prior support in the transit window")
        logw = np.array([self.density_weight(x) for x in valid])
        w = np.exp(logw - logw.max())
        return np.asarray(valid[rng.choice(len(valid), size=512, p=w / w.sum())])

    def predict(self, x: Vector) -> tuple[Vector, float]:
        p = self.p
        c = p.fit.candidate
        args = self.fixed | dict(zip(self.names[5:], x[5:], strict=True))
        t = p.t - ((x[0] - c.period_days) * self.cycles + (x[1] - c.epoch_bjd_tdb))
        m = p.model.evaluate(
            CircularTransit(*x[:5]),
            t,
            p.exposure,
            QuadraticLimbDarkening(args["u1"], args["u2"]),
            args["dilution"],
            p.fit.config.samples,
        )
        return np.asarray(self.baseline * m), args["jitter"]

    def __call__(self, x: Vector) -> tuple[float, float]:
        if not self.valid(x):
            return -np.inf, -np.inf
        flux, jitter = self.predict(x)
        ll = self.noise.log_density(self.p.y - flux, jitter)
        return ll, ll + self.weight(x)

    def seeds(self, assessment: TransitAssessment, prior: Vector) -> Vector:
        p = self.p
        k = float(
            np.clip(
                sqrt(p.fit.candidate.fractional_depth / (1 - p.fit.config.dilution)),
                0.001,
                0.49,
            )
        )
        candidates = [np.array(astuple(m.orbit)) for m in assessment.modes]
        for f in (0.05, 0.55, 0.9, 0.98):
            trial = p.coordinates(np.array([0.0, 0.0, k, f, 1.0]))
            trial[1] += p.fit.candidate.epoch_bjd_tdb
            candidates.append(trial)
        # Rank physical modes and prior-supported fallbacks independently of truth.
        options = list(prior[:16])
        for v in candidates:
            x = np.median(prior, axis=0)
            x[:5] = v
            if self.valid(x):
                options.append(x)
        ranked = sorted(options, key=lambda z: self(z)[1], reverse=True)
        # Keep separated modes when supported. Never weight chains by fit cost.
        best = self(ranked[0])[1]
        close = [x for x in ranked if self(x)[1] >= best - 20]
        return np.array(
            [close[i % len(close)] for i in range(self.config.sampler.chains)]
        )

    def proposal(self, x: Vector) -> Vector:
        # Whiten a random walk using local flux derivatives and a broad ridge.
        step = self.width * 1e-5
        gradient = []
        y = self.predict(x)[0]
        for j, h in enumerate(np.diag(step)):
            h = h if self.valid(x + h) else -h
            diff = self.predict(x + h)[0] - y if self.valid(x + h) else np.zeros_like(y)
            gradient.append(diff / (h[j] * self.p.dy))
        matrix = np.array(gradient) * self.width[:, None]
        u, s, _ = np.linalg.svd(matrix, full_matrices=False)
        return np.asarray(self.width[:, None] * u / np.hypot(s, 25.0))
