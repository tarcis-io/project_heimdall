"""Independent Gaussian random walks. Proposal adaptation stops at warm-up."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from heimdall.core import InvalidInput, SamplerConfig

from ..modeling.transit import Vector

type Density = Callable[[Vector], tuple[float, float]]


@dataclass(frozen=True, slots=True)
class Chain:
    draws: Vector
    likelihood: Vector
    posterior: Vector
    acceptance: float


class PosteriorSampler(Protocol):
    @property
    def identity(self) -> str: ...

    def run(
        self,
        target: Density,
        start: Vector,
        proposal: Vector,
        settings: SamplerConfig,
        seed: np.random.SeedSequence,
    ) -> Chain: ...


class Metropolis:
    identity = f"independent-rwm-2/numpy-{np.__version__}"

    def run(
        self,
        target: Density,
        start: Vector,
        proposal: Vector,
        settings: SamplerConfig,
        seed: np.random.SeedSequence,
    ) -> Chain:
        rng = np.random.default_rng(seed)
        x = start.copy()
        ll, lp = target(x)
        if not np.isfinite(lp):
            raise InvalidInput("Invalid sampler start")
        n = settings.draws
        samples = np.empty((n, len(x)))
        likelihood = np.empty(n)
        posterior = np.empty(n)
        scale = 2.38 / np.sqrt(len(x))
        warm = np.empty((settings.warmup, len(x)))
        ridge = 0.02 * (proposal @ proposal.T)
        accepted = 0
        for i in range(-settings.warmup, n):
            trial = x + scale * (
                proposal @ rng.standard_normal(size=(proposal.shape[1],))
            )
            trial_ll, q = target(trial)
            take = bool(np.isfinite(q) and -rng.exponential() < q - lp)
            if take:
                x, ll, lp = trial, trial_ll, q
            if i < 0:
                completed = settings.warmup + i + 1
                warm[completed - 1] = x
                if completed % 100 == 0 and i <= -100:
                    # Learn correlations only during warm-up. The ridge keeps
                    # directions explored even with repeated rejected states.
                    sample = warm[completed // 4 : completed]
                    proposal = np.linalg.cholesky(np.cov(sample, rowvar=False) + ridge)
                scale *= np.exp((take - 0.234) / (settings.warmup + i + 1) ** 0.6)
            else:
                samples[i] = x
                likelihood[i] = ll
                posterior[i] = lp
                accepted += int(take)
        return Chain(samples, likelihood, posterior, accepted / n)


def _axis(y: Vector) -> tuple[Vector, float]:
    """Map chord scale to a/R★ and return log |da/d(scale)|."""
    x = y.copy()
    k, b, theta = y[2:5]
    if not (0 < theta and 0 < k < 1 and 0 <= b < 1 + k):
        return x, -np.inf
    chord = max(0.1, 1 - b * b)
    x[4] = np.sqrt(b * b + chord / theta**2)
    return x, float(np.log(chord / (x[4] * theta**3)))


class ContactMetropolis:
    """Move in chord scale, retaining a physical-coordinate target."""

    identity = f"chord-rwm-1/numpy-{np.__version__}"

    def run(
        self,
        target: Density,
        start: Vector,
        proposal: Vector,
        settings: SamplerConfig,
        seed: np.random.SeedSequence,
    ) -> Chain:
        b, a = start[3:5]
        chord = max(0.1, 1 - b * b)
        radius = a * a - b * b
        theta = np.sqrt(chord / radius)
        y = start.copy()
        y[4] = theta
        # Linear pushforward of the local proposal only. The actual acceptance
        # probability uses the exact change of variables at each proposal.
        basis = proposal.copy()
        # At high impact the planet center never crosses the stellar limb.
        # Continue the scale with a positive floor, preserving invertibility.
        slope = b / chord if chord > 0.1 else 0.0
        basis[4] = theta * (
            (b / radius - slope) * proposal[3] - a / radius * proposal[4]
        )

        def transformed(v: Vector) -> tuple[float, float]:
            x, jac = _axis(v)
            if not np.isfinite(jac):
                return -np.inf, -np.inf
            ll, lp = target(x)
            return ll, lp + jac

        run = Metropolis().run(transformed, y, basis, settings, seed)
        samples = run.draws.copy()
        posterior = run.posterior.copy()
        for j, v in enumerate(run.draws):
            samples[j], jac = _axis(v)
            posterior[j] -= jac
        return Chain(samples, run.likelihood, posterior, run.acceptance)
