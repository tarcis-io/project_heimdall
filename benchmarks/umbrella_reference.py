"""Independent nested sampling on rectangular SBC priors and grazing controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from heimdall.engine.inference.continuum import LocalDensity
from heimdall.engine.modeling.fitting import _Problem, prepare

from .physical import CONFIG
from .population_validation import SHORT, simulated
from .posterior import Row

CASES = (*range(50, 90), *range(305, 315))


def reference(i: int) -> Row:
    from importlib import import_module

    dynesty = import_module("dynesty")

    curve, box, hours, _, settings, _ = simulated(i, SHORT)
    p = prepare(curve, box, hours, replace(CONFIG, exposure_seconds=540.0, samples=3))
    assert isinstance(p, _Problem)
    target = LocalDensity(p, settings)
    # Only uniform bounded priors here. Joint support is imposed by the likelihood.
    assert not target.normal and settings.inference.density is None

    def likelihood(x: NDArray[np.float64]) -> float:
        return target(x)[0]

    sampler = dynesty.NestedSampler(
        likelihood,
        lambda u: target.lower + target.width * u,
        5,
        nlive=100,
        sample="rslice" if i >= 250 else "unif",
        rstate=np.random.default_rng(1125000 + i),
    )
    sampler.run_nested(dlogz=0.1, maxcall=120000, print_progress=False)
    r = sampler.results
    w = np.exp(r.logwt - r.logz[-1])
    w /= w.sum()
    q = []
    for col in r.samples.T:
        order = col.argsort()
        q.append(
            np.interp([0.025, 0.5, 0.975], np.cumsum(w[order]), col[order]).tolist()
        )
    mean = w @ r.samples
    delta = r.samples - mean
    cov = (delta.T * w) @ delta
    std = np.sqrt(np.diag(cov))
    return dict(
        index=i,
        calls=int(sum(r.ncall)),
        ess=float(1 / (w @ w)),
        logz_error=float(r.logzerr[-1]),
        intervals=q,
        correlation=(cov / np.outer(std, std)).tolist(),
        mass=float(w @ (r.samples[:, 2] + r.samples[:, 3] >= 1)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        for row in pool.map(reference, CASES):
            print(json.dumps(row, allow_nan=False), flush=True)
