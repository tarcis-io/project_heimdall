"""Known moments in transformed coordinates, including a Jacobian cancellation test."""

import json

import numpy as np

from heimdall.core import (
    Coordinates,
    InferenceConfig,
    InferenceStrategy,
    PopulationConfig,
    SamplerConfig,
    StrategyConfig,
    UmbrellaConfig,
)
from heimdall.engine.inference.continuum import LocalDensity
from heimdall.engine.inference.coordinates import decode, encode
from heimdall.engine.inference.strategy_kernel import run_chain
from heimdall.engine.modeling.transit import Vector

from .posterior import Row


class KnownDensity(LocalDensity):
    def __init__(self, index: int, budget: SamplerConfig):
        self.index = index
        self.config = InferenceConfig(budget)
        self.names = ("period", "time", "k", "b", "axis")
        self.origin = encode(np.array([3.0, 0.0, 0.1, 0.5, 8.0]), Coordinates.DURATION)
        self.scale = np.array([0.002, 0.001, 0.01, 0.004, 0.01])
        self.lower = np.full(5, -np.inf)
        self.upper = np.full(5, np.inf)
        self.corr = (0, 0.4, 0.8, 0.95)[index % 4]
        self.kind = (index // 4) % 3

    def valid(self, x: Vector) -> bool:
        return True

    def proposal(self, x: Vector) -> Vector:
        return np.array([(self.point(h) - self.point(-h)) / 2 for h in np.eye(5)]).T

    def point(self, z: Vector) -> Vector:
        return decode(self.origin + self.scale * z, Coordinates.DURATION)[0]

    def standardized(self, x: Vector) -> Vector:
        return np.asarray((encode(x, Coordinates.DURATION) - self.origin) / self.scale)

    def weight(self, x: Vector) -> float:
        return -decode(encode(x, Coordinates.DURATION), Coordinates.DURATION)[1]

    def evaluate(
        self, x: Vector, rng: np.random.Generator | None = None
    ) -> tuple[float, Vector, Vector]:
        z = self.standardized(x)
        z[1] = (z[1] - self.corr * z[0]) / np.sqrt(1 - self.corr**2)
        ll = -0.5 * float(z[:4] @ z[:4])
        if self.kind == 0:
            ll -= 0.5 * z[4] ** 2
        elif self.kind == 1:
            # Student t with eight degrees of freedom and unit variance.
            ll -= 4.5 * np.log1p(z[4] ** 2 / 6)
        else:
            ll += np.logaddexp(
                -0.5 * ((z[4] - 0.8) / 0.6) ** 2, -0.5 * ((z[4] + 0.8) / 0.6) ** 2
            )
        return float(ll), x, x


def analytic(i: int, method: InferenceStrategy, draws: int = 3000) -> Row:
    budget = SamplerConfig(chains=2, warmup=512, draws=draws, seed=113500 + i)
    target = KnownDensity(i, budget)
    config = StrategyConfig(method, UmbrellaConfig(PopulationConfig(target.config)))
    start = np.stack([target.point(np.full(5, s)) for s in (-0.5, 0.5)])
    runs = [
        run_chain(target, start, j, 0, method, config) for j in range(budget.chains)
    ]
    values = np.array([target.standardized(x) for r in runs for x in r.samples])
    return dict(
        index=i,
        method=method,
        mean_error=float(np.max(abs(values.mean(axis=0)))),
        variance_error=float(np.max(abs(values.var(axis=0) - 1))),
        correlation_error=float(
            abs(np.asarray(np.corrcoef(values.T))[0, 1] - target.corr)
        ),
        calls=sum(r.profile.calls for r in runs),
    )


if __name__ == "__main__":
    for i in range(24):
        for strategy in (
            InferenceStrategy.METROPOLIS,
            InferenceStrategy.DIFFERENTIAL,
            InferenceStrategy.TEMPERED,
        ):
            print(json.dumps(analytic(i, strategy), allow_nan=False), flush=True)
