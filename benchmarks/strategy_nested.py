"""Optional dynesty adapter. Uniform base measure and physical-domain conditioning."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib import import_module
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from heimdall.core import NestedRun
from heimdall.engine.inference.continuum import LocalDensity
from heimdall.engine.modeling.fitting import _Problem, prepare

from .physical import CONFIG
from .population_validation import SHORT, simulated
from .posterior import Row
from .umbrella_reference import CASES

type Vector = NDArray[np.float64]


def sample(
    target: LocalDensity, seed: int, dynamic: bool, live: int, limit: int
) -> tuple[Vector, Vector, Row]:
    dynesty = import_module("dynesty")
    # Gaussian prior factors enter the integrand once. The evidence is
    # relative to the bounded uniform measure, only comparable for like priors.
    sampler = dynesty.DynamicNestedSampler if dynamic else dynesty.NestedSampler
    start = perf_counter()
    method = "rslice" if target.width[2] > 0.1 else "unif"
    engine = sampler(
        lambda x: target(x)[1],
        lambda u: target.lower + target.width * u,
        len(target.names),
        nlive=live,
        sample=method,
        rstate=np.random.default_rng(seed),
    )
    if dynamic:
        engine.run_nested(
            nlive_init=live,
            nlive_batch=live,
            dlogz_init=0.25,
            maxbatch=2,
            n_effective=800,
            maxcall=limit,
            print_progress=False,
        )
    else:
        engine.run_nested(dlogz=0.1, maxcall=limit, print_progress=False)
    r = engine.results
    w = np.exp(r.logwt - r.logz[-1])
    w /= w.sum()
    calls = int(sum(r.ncall))
    q = []
    for col in r.samples.T:
        ix = col.argsort()
        q.append(np.interp([0.025, 0.5, 0.975], w[ix].cumsum(), col[ix]).tolist())
    row = dict(
        seed=seed,
        dynamic=dynamic,
        live=live,
        method=method,
        calls=calls,
        limit=limit,
        seconds=round(perf_counter() - start, 5),
        ess=float(1 / (w @ w)),
        logz=float(r.logz[-1]),
        error=float(r.logzerr[-1]),
        mass=float(w @ (r.samples[:, 2] + r.samples[:, 3] >= 1)),
        intervals=q,
        batches=int(np.max(r.samples_batch)) + 1 if dynamic else 1,
    )
    return np.asarray(r.samples), np.asarray(w), row


def agreement(a: Row, b: Row) -> Row:
    x, y = (np.array(r["intervals"], float) for r in (a, b))
    width = np.maximum(1e-15, ((x[:, 2] - x[:, 0]) + (y[:, 2] - y[:, 0])) / 2)
    shift = float(np.max(abs(x[:, 1] - y[:, 1]) / width))
    mass = abs(a["mass"] - b["mass"])
    z = abs(a["logz"] - b["logz"]) / max(1e-15, np.hypot(a["error"], b["error"]))
    passed = (
        all(
            r["calls"] < r["limit"] and r["ess"] >= 400 and r["error"] < 0.5
            for r in (a, b)
        )
        and shift < 0.1
        and mass < 0.05
        and z < 3
    )
    return dict(
        median_shift=shift,
        mass_change=mass,
        evidence_sigma=float(z),
        passed=bool(passed),
    )


def experiment(job: tuple[int, bool, int]) -> Row:
    i, dynamic, live = job
    curve, box, hours, _, settings, _ = simulated(i, SHORT)
    p = prepare(curve, box, hours, replace(CONFIG, exposure_seconds=540.0, samples=3))
    assert isinstance(p, _Problem)
    target = LocalDensity(p, settings)
    runs = [
        sample(
            target,
            11300000 + 10 * i + 2 * int(dynamic) + j + live * 10000,
            dynamic,
            live,
            60000 if i < 250 else 150000,
        )[2]
        for j in range(2)
    ]
    return dict(index=i, runs=runs, **agreement(*runs))


JOBS = [(i, d, 100) for i in CASES for d in (False, True)] + [
    (i, d, 250) for i in (55, 56) for d in (False, True)
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        for row in pool.map(experiment, JOBS):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


def dynamic_backend(
    target: LocalDensity, seed: int
) -> tuple[Vector, Vector, NestedRun]:
    """Opt-in adapter for infer_strategy. Remove zero-mass rejected prior draws."""
    x, w, r = sample(target, seed, True, 100, 150000)
    mask = w > 0
    return (
        x[mask],
        w[mask],
        NestedRun(r["calls"], r["limit"], r["ess"], r["logz"], r["error"]),
    )
