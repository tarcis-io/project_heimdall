"""Compare three policies and an opt-in timing experiment on common evidence."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import remainder

import numpy as np

from heimdall.core import (
    EligibilityState,
    ReviewRoute,
    Severity,
    TimingReference,
    TransitCandidate,
)
from heimdall.engine import assess_follow_up, recover_timing, timing_alignment

from .eligibility_data import JOBS, PLAN, Job, Sample, sample
from .posterior import Row


def _match(x: TransitCandidate, ref: TimingReference) -> bool:
    return bool(
        abs(x.period_days / ref.period_days - 1) <= PLAN["period_fraction"]
        and abs(remainder(x.epoch_bjd_tdb - ref.epoch_bjd_tdb, ref.period_days)) * 24
        < ref.duration_hours * PLAN["epoch_durations"]
    )


def evaluate(job: Job, data: Sample) -> Row:
    name, curve, review, truth = data
    result = assess_follow_up(review)
    rows = result.candidates
    ranks = [r.source.original.evidence.rank for r in rows]
    scored = [
        i
        for i, r in zip(ranks, rows, strict=True)
        if r.source.decision.score is not None
    ]
    # Run without truth for each scored candidate. Never pick a harmonic using labels.
    attempts = {
        i: recover_timing(curve, r.source)
        for i, r in zip(ranks, rows, strict=True)
        if i in scored
    }
    matches = []
    alternative = []
    timing = []
    if truth:
        ref = TimingReference(*truth)
        phase = (curve.times - ref.epoch_bjd_tdb) / ref.period_days
        covered = (
            abs(phase - np.rint(phase)) * ref.period_days * 24 <= ref.duration_hours / 2
        )
        cycles = tuple(map(int, np.unique(np.rint(phase[covered]))))
        for rank, r in zip(ranks, rows, strict=True):
            x = r.source.original.evidence.group.members[0].peak.candidate
            if _match(x, ref):
                matches.append(rank)
            if rank not in attempts:
                continue
            experiment = attempts[rank]
            fit = experiment.primary
            if _match(fit.candidate or x, ref):
                alternative.append(rank)

            def metrics(candidate: TransitCandidate) -> Row | None:
                if not cycles:
                    return None
                a = timing_alignment(
                    candidate, ref, cycles, future_cycles=PLAN["future_cycles"]
                )
                return {
                    key: round(v, 7) if isinstance(v, float) else v
                    for key, v in asdict(a).items()
                }

            timing.append(
                dict(
                    rank=rank,
                    state=fit.state,
                    before=metrics(x),
                    after=metrics(fit.candidate) if fit.candidate else None,
                    alternatives=[h.state for h in experiment.harmonics],
                )
            )
    base = review.baseline
    groups = len(base.candidates)
    return dict(
        kind=job[0],
        index=job[1],
        name=name,
        groups=groups,
        retained=sorted(ranks) == list(range(1, groups + 1))
        and all(a.source is b for a, b in zip(rows, review.candidates, strict=True)),
        matches=sorted(matches),
        scored=scored,
        legacy=[r.evidence.rank for r in base.candidates if r.score is not None],
        legacy_follow=[
            r.evidence.rank for r in base.candidates if r.queue.value == "follow_up"
        ],
        previous=[
            i
            for i, r in zip(ranks, rows, strict=True)
            if r.source.decision.route == ReviewRoute.FOLLOW_UP
        ],
        follow=[
            i
            for i, r in zip(ranks, rows, strict=True)
            if r.state == EligibilityState.FOLLOW_UP
        ],
        sparse=[
            i
            for i, r in zip(ranks, rows, strict=True)
            if r.source.decision.route == ReviewRoute.SPARSE
        ],
        alias=[
            i
            for i, r in zip(ranks, rows, strict=True)
            if r.source.decision.route == ReviewRoute.ALIAS
        ],
        paths=[r.selected for r in rows if r.state == EligibilityState.FOLLOW_UP],
        blind_risks=[
            f.dimension
            for r in rows
            if r.source.original.evidence.rank == 1
            for f in r.source.evidence.flags
            if f.severity in (Severity.BLOCK, Severity.MAJOR)
        ],
        reason=rows[0].blockers if rows else (),
        alternative=alternative,
        timing=timing,
    )


def trial(job: Job) -> Row:
    return evaluate(job, sample(job))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        for row in pool.map(trial, JOBS):
            print(json.dumps(row, allow_nan=False), flush=True)
