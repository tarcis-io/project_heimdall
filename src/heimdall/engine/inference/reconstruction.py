"""Partition-of-unity umbrellas and stationary overlap reconstruction."""

import numpy as np

from heimdall.core import Reconstruction, UmbrellaConfig

from ..modeling.transit import Vector


def membership(x: Vector, c: UmbrellaConfig) -> Vector:
    gamma = (1 - x[..., 3]) / x[..., 2]
    logits = (
        -0.5
        * ((np.arcsinh(gamma)[..., None] - np.arcsinh(c.centers)) / c.bandwidth) ** 2
    )
    values = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return np.asarray(values / values.sum(axis=-1, keepdims=True))


def stationary(matrix: Vector, threshold: float) -> Vector | None:
    # Each conditional expectation of the partition is a row of F.
    # With Z_i = E_pi[bias_i], Z F = Z and sum(Z) = 1.
    edges = matrix >= threshold
    reach = edges | np.eye(len(matrix), dtype=bool)
    for j in range(len(matrix)):
        reach |= reach[:, j, None] & reach[None, j, :]
    if not reach.all():
        return None
    system = matrix.T - np.eye(len(matrix))
    system[-1] = 1.0
    rhs = np.zeros(len(matrix))
    rhs[-1] = 1.0
    return np.asarray(np.linalg.solve(system, rhs))


def reconstruct(
    samples: Vector, c: UmbrellaConfig
) -> tuple[Reconstruction, Vector | None]:
    # Axes are independent repetitions, windows, draws, parameters.
    matrices = membership(samples, c).mean(axis=2)
    pooled = matrices.mean(axis=0)
    overlap = tuple(tuple(map(float, row)) for row in pooled)
    zs = []
    for matrix in matrices:
        z = stationary(matrix, c.min_overlap)
        if z is None:
            return Reconstruction(overlap, (), (), 0.0, 1.0, False, False), None
        zs.append(z)
    norms = np.array(zs)
    weights = np.broadcast_to(norms[:, :, None], samples.shape[:-1]).copy()
    weights /= weights.sum()
    masses = (norms * (samples[..., 2] + samples[..., 3] >= 1).mean(axis=2)).sum(axis=1)
    sd = float(masses.std(ddof=1))
    errors = norms.std(axis=0, ddof=1)
    ess = float(1 / np.sum(weights**2))
    stable = bool(
        max(sd, errors.max()) <= c.max_mass_error
        and ess >= c.model.inference.sampler.min_bulk
    )
    return Reconstruction(
        overlap,
        tuple(map(float, norms.mean(axis=0))),
        tuple(map(float, errors)),
        ess,
        sd,
        True,
        stable,
    ), weights.ravel()
