"""End-to-end blind runs with independent Phase 15.1 replay and JSON checks."""

import argparse
import json
import sys
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from heimdall.core import (
    ExecutionProfile,
    ScienceConfig,
    ScienceResult,
    SystemRecoveryResult,
)
from heimdall.engine import (
    NumericalCurve,
    SciencePipeline,
    adaptive_profile,
    search_adaptive,
)
from heimdall.worker import load_science, save_science

from .multisignal_trials import match
from .physical import CONFIG
from .physical_injections import strip_flux
from .posterior import Row
from .science_inputs import CASES, PLAN, Case, sample

CFG = ScienceConfig(ExecutionProfile.VALIDATION)


def score(
    case: Case, result: ScienceResult, prior: SystemRecoveryResult | None = None
) -> Row:
    detected = [s.candidate for s in result.signals]
    pairs = match(detected, case.refs)
    errors = []
    for j, k in pairs.items():
        s = result.signals[j]
        ref = case.refs[k]
        row: Row = dict(
            reference=k,
            period_error=abs(s.candidate.period_days / ref.period_days - 1),
            duration_error=abs(s.duration_hours / ref.duration_hours - 1),
        )
        if case.orbits and prior and j < len(prior.signals):
            # Intervals refer to a weighted central deficit, not peak depth.
            # Apply that same measurement to the noiseless injected planet on
            # the selected pass's exact cadence grid, without refitting timing.
            hit = prior.signals[j]
            profile = hit.source.source.original.evidence.profile
            if hit.candidate == s.candidate and profile:
                original = prior.baseline.original
                if hit.branch:
                    original = prior.branches[hit.branch - 1].proposal.residual
                elif hit.iteration > 1:
                    removal = prior.baseline.iterations[hit.iteration - 2].removal
                    assert removal is not None
                    original = removal.residual
                x = case.orbits[k]
                curve = NumericalCurve(original)
                strip = strip_flux(
                    x,
                    curve.times - x.epoch_bjd_tdb,
                    case.products[0].exposure_seconds,
                    CONFIG.limb,
                    0,
                )
                isolated = adaptive_profile(
                    curve.with_fluxes(tuple(strip)), profile, CFG.adaptive
                )
                adaptive = next(
                    a
                    for a in result.stages
                    if a.name == "adaptive_profile" and a.pass_number == s.pass_number
                )
                observed = json.loads(adaptive.evidence)[s.rank - 1]
                ppm = isolated.depth_ppm
                if ppm is not None and observed["depth_ppm"] is not None:
                    row["target_ppm"] = ppm
                    row["depth_error_ppm"] = observed["depth_ppm"] - ppm
                    row["intervals"] = [
                        dict(
                            method=b["method"],
                            level=b["level"],
                            covered=b["low_ppm"] <= ppm <= b["high_ppm"],
                        )
                        for b in observed["intervals"]
                    ]
        errors.append(row)
    return dict(
        matches=sorted(pairs.values()), references=len(case.refs), errors=errors
    )


def trial(key: str) -> Row:
    import resource

    start = perf_counter()
    case = sample(key)
    pipe = SciencePipeline(CFG)
    result = pipe.run(case.products[0], *case.products[1:])
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with TemporaryDirectory() as directory:
        path = Path(directory) / "report.json"
        save_science(result, path)
        if result != load_science(path, CFG):
            raise ValueError("Serialization mismatch")
    prior = None
    baseline = None
    repeat = None
    if not key.startswith(("short-", "invalid-")):
        prepared = pipe.prepare(case.products[0], *case.products[1:])
        prior = search_adaptive(prepared.curve)
        baseline = [asdict(a.candidate) for a in prior.signals]
        if key in PLAN["repeat"]:
            repeat = pipe.run(prepared).fingerprint == result.fingerprint
    return dict(
        case=key,
        name=case.name,
        state=result.state,
        inputs=json.loads(result.observations),
        environment=json.loads(result.environment),
        config=CFG.fingerprint,
        fingerprint=result.fingerprint,
        repeat=repeat,
        baseline=baseline,
        candidates=[asdict(s.candidate) for s in result.signals],
        follow=sum(s.follow_up for s in result.signals),
        warnings=result.limitations,
        failures=[a.name for a in result.stages if a.state == "failed"],
        skipped=[a.name for a in result.stages if a.state == "skipped"],
        passes=sum(a.name == "pass" for a in result.stages),
        elapsed=elapsed,
        peak_mib=peak / (1024**2 if sys.platform == "darwin" else 1024),
        **score(case, result, prior),
    )


def run(directory: Path, workers: int) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    with (
        get_context("spawn").Pool(workers, maxtasksperchild=1) as pool,
        (directory / "trials.jsonl").open("w") as f,
    ):
        for row in pool.imap(trial, CASES):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.directory, args.workers)
