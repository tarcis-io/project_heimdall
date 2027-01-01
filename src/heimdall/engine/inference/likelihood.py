"""Normalized noise densities and matching predictive noise on supported rows."""

from math import lgamma, log, pi

import numpy as np

from heimdall.core import LikelihoodConfig, NoiseLaw

from ..modeling.fitting import _Problem
from ..modeling.transit import Vector


class ObservationNoise:
    def __init__(self, p: _Problem, config: LikelihoodConfig):
        self.config = config
        self.dy = p.dy
        # Stationary AR(1) on standardized errors. Reset at each new event
        # and decay over missing cadence centers inside an event.
        gaps = np.diff(p.t)
        same = np.diff(p.group) == 0
        self.rho = np.where(
            same, config.correlation ** (np.abs(gaps) / np.median(gaps[same])), 0.0
        )
        self.innovation = np.sqrt(1 - self.rho**2)

    def log_density(self, residual: Vector, jitter: float) -> float:
        sigma = np.hypot(self.dy, jitter)
        z = residual / sigma
        norm = -np.sum(np.log(sigma))
        n = len(z)
        if self.config.law == NoiseLaw.STUDENT:
            v = self.config.degrees
            return float(
                norm
                + n * (lgamma((v + 1) / 2) - lgamma(v / 2) - 0.5 * log(v * pi))
                - (v + 1) / 2 * np.sum(np.log1p(z * z / v))
            )
        if self.config.law == NoiseLaw.AR1:
            z[1:] = (z[1:] - self.rho * z[:-1]) / self.innovation
            norm -= np.sum(np.log(self.innovation))
        return float(norm - 0.5 * (n * log(2 * pi) + z @ z))

    def replicate(self, rng: np.random.Generator, jitter: float) -> Vector:
        z = rng.standard_normal(len(self.dy))
        if self.config.law == NoiseLaw.STUDENT:
            z = rng.standard_t(self.config.degrees, len(z))
        if self.config.law == NoiseLaw.AR1:
            for i, r in enumerate(self.rho):
                z[i + 1] = r * z[i] + self.innovation[i] * z[i + 1]
        return np.asarray(z * np.hypot(self.dy, jitter))
