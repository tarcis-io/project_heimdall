"""Paired Phase 15 / 15.1 scoring. The engine never receives truth labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from heimdall.core import AdaptiveSearchConfig, MultiSignalResult, TimingReference
from heimdall.engine import MultiSignalStrategies, recover_system, search_system

from .multisignal_data import Job
from .multisignal_trials import Replay, _transfer, match
from .posterior import Row
from .system_data import JOBS, sample

ARMS = tuple((job, 1) for job in JOBS) + tuple((("double", i), 3) for i in range(24))


def score(
    job: Job,
    width: int,
    name: str,
    base: MultiSignalResult,
    truth: tuple[TimingReference, ...],
    tags: tuple[str, ...],
) -> Row:
    result = recover_system(base, AdaptiveSearchConfig(beam_width=width))
    initial = [s.candidate for s in base.signals]
    final = [s.candidate for s in result.signals]
    before = match(initial, truth)
    after = match(final, truth)
    audits = (*result.assessments, *(a for b in result.branches for a in b.candidates))
    attribution = []
    for i, t in enumerate(truth):
        if i in before.values():
            continue
        options = [a for a in audits if match([a.candidate], (t,))]
        if not options:
            attribution.append(dict(slot=i, legacy=["absent"], recovery=["absent"]))
            continue
        best = max(
            options,
            key=lambda a: (
                a.detected and a.independent,
                a.original.supported,
                a.duration_snr,
            ),
        )
        attribution.append(
            dict(
                slot=i,
                rank=best.rank,
                iteration=best.iteration,
                legacy=best.legacy_rejections,
                recovery=best.recovery_rejections,
                independent=best.independent,
            )
        )
    transfer = None
    alternatives = []
    if job[0] in ("double", "triple", "pair", "three") and before.get(0) == 0:
        transfer = _transfer(base, truth[1], tags[0])
        for b in result.branches:
            if b.searched and b.iteration == 2:
                first = replace(base.iterations[0], removal=b.proposal, stop=None)
                measure = _transfer(
                    replace(base, iterations=(first,)), truth[1], tags[0]
                )
                if measure:
                    alternatives.append(
                        dict(mode=b.proposal.mode, width=b.mask_width, **measure)
                    )
    return dict(
        kind=job[0],
        index=job[1],
        width=width,
        name=name,
        tags=tags,
        truth=len(truth),
        before=sorted(before.values()),
        after=sorted(after.values()),
        preserved=initial == final[: len(initial)],
        initial_count=len(initial),
        selected=len(final),
        assignments=[after.get(i) for i in range(len(final))],
        follow=[i for i, s in enumerate(result.signals) if s.follow_up],
        unsupported=sum(
            b.searched
            and (
                b.stop is not None
                or b.target.supported_cycles < 3
                or b.target.assessment.selected is None
            )
            for b in result.branches
        ),
        duplicates=sum(
            i not in after and bool(match([x], truth)) for i, x in enumerate(final)
        ),
        reassessed=sum(a.original.supported for a in result.signals),
        detected_only=sum(not a.removal_eligible for a in result.signals),
        extras=[
            dict(
                rank=a.rank,
                iteration=a.iteration,
                branch=a.branch,
                original=a.original.supported,
                contrast=a.original.contrast,
                leave=a.leave_one_out,
            )
            for a in result.signals[len(initial) :]
        ],
        attribution=attribution,
        iterations=len(base.iterations),
        extra_searches=result.extra_searches,
        expanded=result.expanded,
        branches=[
            dict(mode=b.proposal.mode, stop=b.stop, retained=b.retained)
            for b in result.branches
        ],
        transfer=transfer,
        alternatives=alternatives,
    )


def trial(arm: tuple[Job, int]) -> Row:
    job, width = arm
    name, curve, cfg, review, truth, tags = sample(job)
    base = search_system(
        curve, cfg, strategies=MultiSignalStrategies(search=Replay(curve, review))
    )
    return score(job, width, name, base, truth, tags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        for row in pool.map(trial, ARMS):
            print(json.dumps(row, allow_nan=False), flush=True)
