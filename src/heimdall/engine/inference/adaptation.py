"""A frozen random walk per window with exact stage-boundary continuation."""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import asinh, log
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from heimdall.core import InvalidInput, UmbrellaConfig

from ..modeling.transit import Vector
from .continuum import LocalDensity
from .geometry import forward, inverse
from .reconstruction import membership


@dataclass
class Walk:
    rng: np.random.Generator
    proposal: Vector
    draws: Vector
    accepted: int = 0


def save(path: Path, state: Walk) -> None:
    """Use atomic replacement and numeric arrays without executable objects."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(
            tmp,
            draws=state.draws,
            proposal=state.proposal,
            accepted=state.accepted,
            rng=json.dumps(state.rng.bit_generator.state),
            key=path.stem,
        )
    Path(tmp.name).replace(path)


def restore(path: Path, target: LocalDensity, limit: int) -> Walk:
    with np.load(path, allow_pickle=False) as data:
        rng = np.random.default_rng(0)
        draws, matrix, count = data["draws"], data["proposal"], int(data["accepted"])
        size = len(target.names)
        if not (
            str(data["key"]) == path.stem
            and matrix.shape == (size, size)
            and np.isfinite(matrix).all()
            and draws.shape == (len(draws), size)
            and 0 <= count <= len(draws) == limit
            and len(draws) > 0
            and all(target.valid(x) for x in draws)
        ):
            raise InvalidInput("Invalid window checkpoint")
        rng.bit_generator.state = json.loads(str(data["rng"]))
        return Walk(rng, matrix, draws, count)


def fingerprint(target: LocalDensity, c: UmbrellaConfig, options: Vector) -> str:
    p = target.p
    h = sha256(
        repr(
            (
                "window-1",
                np.__version__,
                p.fit.config,
                p.fit.candidate,
                p.d,
                p.model.identity,
                c,
            )
        ).encode()
    )
    for a in (p.t, p.y, p.dy, p.cycles, p.group, p.exposure, target.baseline, options):
        h.update(a.tobytes())
    return h.hexdigest()


def initialize(
    target: LocalDensity, c: UmbrellaConfig, options: Vector, index: int, window: int
) -> Walk:
    cfg = c.model.inference.sampler
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, index, window]))
    scores = np.array([target(x)[1] for x in options]) + np.log(
        np.maximum(1e-300, membership(options, c)[:, window])
    )
    order = np.argsort(-scores)
    supported = order[scores[order] >= scores.max() - 15]
    x = options[supported[index % len(supported)]]
    y = forward(x, c.chart)
    # Local derivative in the new chart, then freeze the scale after warmup.
    local = np.array(
        [(forward(x + 1e-3 * h, c.chart) - y) * 1000 for h in target.proposal(x).T]
    )
    return Walk(rng, local, np.array([x]))


def advance(
    state: Walk, target: LocalDensity, c: UmbrellaConfig, j: int, n: int, first: bool
) -> None:
    cfg = c.model.inference.sampler
    warm = cfg.warmup if first else 0
    old = 0 if first else len(state.draws)
    draws = np.empty((n, len(target.names)))
    draws[:old] = state.draws[:old]
    centers = tuple(asinh(v) for v in c.centers)

    def score(x: Vector, jac: float) -> float:
        post = target(x)[1]
        if not np.isfinite(post):
            return -np.inf
        g = asinh((1 - x[3]) / x[2])
        logits = [-0.5 * ((g - v) / c.bandwidth) ** 2 for v in centers]
        return float(post + jac + logits[j] - np.logaddexp.reduce(logits))

    x = state.draws[-1]
    y = forward(x, c.chart)
    value = score(x, inverse(y, c.chart)[1])
    history = []
    for step in range(old - warm, n):
        z = y + np.asarray(state.rng.standard_normal(len(x))) @ state.proposal
        try:
            trial, jac = inverse(z, c.chart)
            next_score = score(trial, jac)
            if log(state.rng.random()) < next_score - value:
                x, y, value = trial, z, next_score
                state.accepted += int(step >= 0)
        except (ArithmeticError, ValueError):
            pass
        if step < 0:
            history.append(y)
            if len(history) % 64 == 0:
                ridge = state.proposal.T @ state.proposal
                cov = np.cov(np.array(history).T)
                state.proposal = np.linalg.cholesky(
                    (2.38**2 / len(x)) * cov + 0.08 * ridge + 1e-22 * np.eye(len(x))
                ).T
        else:
            draws[step] = x
    state.draws = draws
