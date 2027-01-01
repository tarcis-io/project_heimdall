"""Sequential differential evolution with optional likelihood tempering."""

from dataclasses import dataclass

import numpy as np

from heimdall.core import Mixing, SamplerConfig

from ..modeling.transit import Vector
from .continuum import LocalDensity
from .coordinates import decode, encode
from .diagnostics import diagnose
from .sampling import Chain


@dataclass(frozen=True, slots=True)
class Population:
    chain: Chain
    swaps: tuple[float, ...]
    trips: int


def run_population(
    target: LocalDensity, starts: Vector, index: int, seed: np.random.SeedSequence
) -> Population:
    s = target.settings
    cfg = s.inference.sampler
    rng = np.random.default_rng(seed)
    w = s.walkers
    beta = 1 / np.array(s.temperatures)
    n = len(beta)
    size = len(target.names)
    # Only one tagged cold walker per independent population enters R-hat.
    draws = np.empty((cfg.draws, size))
    scores = np.empty((cfg.draws, 2))
    scale = target.proposal(starts[0])
    # Freeze the local proposal in transformed units before warmup.
    origin = encode(starts[0], s.coordinates)
    local = np.array(
        [(encode(starts[0] + 1e-5 * h, s.coordinates) - origin) * 1e5 for h in scale.T]
    )
    state = np.empty((n, w, size))
    values = np.empty((n, w, 3))
    for i in range(n):
        for j in range(w):
            x = starts[(index + j + i) % len(starts)]
            state[i, j] = encode(x, s.coordinates)
            values[i, j] = (*target(x), decode(state[i, j], s.coordinates)[1])
    accepted = trips = 0
    swaps = np.zeros(n - 1)
    # Labels track cold -> hottest -> cold, including intervening swaps.
    labels = np.zeros((n, w), int)
    labels[0] = 1
    donors = [[j for j in range(w) if j != i] for i in range(w)]
    for step in range(cfg.warmup + cfg.draws):
        for i, b in enumerate(beta):
            for j in range(w):
                a, c = rng.choice(donors[j], 2, replace=False)
                jump = state[i, a] - state[i, c]
                # Both donor orders are equiprobable conditional on other walkers.
                delta = np.asarray(rng.standard_normal(local.shape[0])) @ local
                if rng.random() < 0.75:
                    delta = 0.05 * delta + jump * (2.38 / np.sqrt(2 * size))
                y = state[i, j] + delta
                try:
                    x, jac = decode(y, s.coordinates)
                except ValueError:
                    continue
                ll, post = target(x)
                if not np.isfinite(post):
                    continue
                l0, p0, j0 = values[i, j]
                if np.log(rng.random()) < post - p0 + (b - 1) * (ll - l0) + jac - j0:
                    state[i, j] = y
                    values[i, j] = ll, post, jac
                    accepted += int(i == 0 and step >= cfg.warmup)
        for i in range(n - 1):
            for j in range(w):
                if np.log(rng.random()) < (beta[i] - beta[i + 1]) * (
                    values[i + 1, j, 0] - values[i, j, 0]
                ):
                    for arr in (state, values, labels):
                        arr[[i, i + 1], j] = arr[[i + 1, i], j]
                    swaps[i] += 1
        if n > 1:
            labels[-1, labels[-1] == 1] = 2
            trips += int(np.sum(labels[0] == 2))
            labels[0] = 1
        if step >= cfg.warmup:
            draws[step - cfg.warmup] = decode(state[0, 0], s.coordinates)[0]
            scores[step - cfg.warmup] = values[0, 0, :2]
    return Population(
        Chain(draws, scores[:, 0], scores[:, 1], accepted / (w * cfg.draws)),
        tuple(map(float, swaps / (w * (cfg.warmup + cfg.draws)))),
        trips,
    )


def mixing(
    runs: list[Population], cfg: SamplerConfig, competitive: bool, passed: bool
) -> Mixing:
    samples = np.stack([p.chain.draws for p in runs])
    indicator = (samples[:, :, 2] + samples[:, :, 3] >= 1).astype(float)
    occupancy = indicator.mean(axis=1)
    switches = np.count_nonzero(np.diff(indicator), axis=1)
    a, b = np.array_split(indicator, 2, axis=1)
    drift = float(np.max(abs(a.mean(axis=1) - b.mean(axis=1))))
    spread = float(np.ptp(occupancy))
    changes = bool(np.ptp(indicator))
    ess = diagnose(indicator, cfg).bulk_ess if changes else None
    mixed = (
        not competitive
        and not changes
        or (
            ess is not None
            and ess >= cfg.min_bulk
            and switches.min() >= 4
            and drift <= 0.15
            and spread <= 0.15
        )
    )
    travel = all(not p.swaps or p.trips > 0 for p in runs)
    mass = float(indicator.mean()) if passed and mixed and travel else None
    return Mixing(
        tuple(map(float, occupancy)),
        tuple(map(int, switches)),
        drift,
        spread,
        ess,
        tuple(p.swaps for p in runs),
        tuple(p.trips for p in runs),
        mass,
    )
