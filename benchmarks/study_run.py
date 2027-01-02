"""Parallel, resumable validation. A failure never becomes a reusable result."""

import argparse
import json
import resource
import sys
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from heimdall.core import canonical, digest
from heimdall.engine.science import environment
from heimdall.worker import checkpoint

from .posterior import Row
from .recovery import ROOT
from .study_inputs import PIN, PLAN, Trial, schedule, verify
from .study_trials import STANDARD, trial


def identity(jobs: list[Trial], tier: str) -> Row:
    verify()
    paths = [
        *sorted((ROOT.parent / "src/heimdall").rglob("*.py")),
        *sorted(ROOT.glob("*.py")),
        PIN / "baseline.sha256",
        PIN / "history.json",
        ROOT / "v15_2/calibration.json",
        ROOT / "v15_3/calibration.json",
        ROOT / "v15_3/diagonal.json",
    ]
    code = digest(
        canonical(
            [
                (str(p.relative_to(ROOT.parent)), sha256(p.read_bytes()).hexdigest())
                for p in paths
                if p.name != "study_report.py"
            ]
        )
    )
    for job in jobs:
        if job.product and job.kind == "native":
            for f in job.product["files"]:
                if (
                    sha256((ROOT.parent / f["path"]).read_bytes()).hexdigest()
                    != f["sha256"]
                ):
                    raise ValueError("Observation checksum changed")
    return dict(
        protocol=PLAN,
        tier=tier,
        config=STANDARD.fingerprint,
        code=code,
        environment=json.loads(environment()),
        dataset=digest(canonical([asdict(j) for j in jobs])),
    )


def execute(
    job: Trial, *, root: str, directory: Path, resume: bool, offline: bool
) -> Row:
    key = digest(root + canonical(asdict(job)))
    if resume and (cached := checkpoint(directory, key)):
        return dict(json.loads(cached))
    start = perf_counter()
    data: Row = dict(
        key=key,
        host=job.host,
        split=job.split,
        kind=job.kind,
        index=job.index,
        seed=job.seed,
        noise_ppm=job.product["noise"] if job.product else None,
    )
    try:
        data.update(trial(job, offline))
        data.update(
            seconds=perf_counter() - start,
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
        )
        checkpoint(directory, key, canonical(data))
    except Exception as exc:
        return dict(
            key=key,
            host=job.host,
            split=job.split,
            kind=job.kind,
            index=job.index,
            error=f"{type(exc).__name__}: {exc}",
        )
    return data


def run(directory: Path, workers: int, tier: str, manifest: Path, resume: bool) -> None:
    jobs = schedule(tier, manifest)
    metadata = identity(jobs, tier)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metadata.json").write_text(canonical(metadata) + "\n")
    work = partial(
        execute,
        root=digest(canonical(metadata)),
        directory=directory / "checkpoints",
        resume=resume,
        offline=tier == "offline",
    )
    failed = 0
    with (
        get_context("spawn").Pool(workers, maxtasksperchild=8) as pool,
        (directory / "trials.jsonl").open("w") as f,
    ):
        for i, row in enumerate(pool.imap(work, jobs), 1):
            print(canonical(row), file=f, flush=True)
            failed += "error" in row
            print(
                i,
                len(jobs),
                row["kind"],
                row["index"],
                row.get("error", "ok"),
                flush=True,
            )
    if failed:
        raise SystemExit(f"{failed} failed trials. Inspect the ledger and resume.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tier", choices=PLAN["tiers"], default="offline")
    parser.add_argument("--manifest", type=Path, default=PIN / "products.json")
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
