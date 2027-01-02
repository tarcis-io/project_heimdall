"""Post-hoc comparison with unmodified stars, kept outside the acceptance gates."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import remainder
from pathlib import Path

from .eligibility_data import JOBS, Job, Sample, sample
from .posterior import Row

type Peak = tuple[float, float, float]


def peaks(data: Sample) -> list[Peak]:
    ordered = sorted(data[2].candidates, key=lambda r: r.original.evidence.rank)
    result = []
    for row in ordered[:3]:
        p = row.original.evidence.group.members[0].peak
        result.append(
            (p.candidate.period_days, p.candidate.epoch_bjd_tdb, p.duration_hours)
        )
    return result


def _read(job: Job) -> list[Peak]:
    return peaks(sample(job))


def coincident(first: Peak, second: Peak) -> bool:
    p, t, h = first
    q, u, w = second
    return abs(p / q - 1) <= 0.01 and abs(remainder(t - u, q)) * 24 <= max(h, w) / 2


def compare(directory: Path, observations: dict[Job, list[Peak]]) -> Row:
    trials = [
        c
        for c in map(json.loads, (directory / "trials.jsonl").read_text().splitlines())
        if c["kind"] == "injection"
    ]
    unmatched = []
    recurring = []
    displaced = []
    recurring_leaders = []
    for c in trials:
        i = c["index"]
        candidates = observations["injection", i]
        controls = observations["control", i % 20]
        other = set(c["follow"]) - set(c["matches"])
        if other:
            unmatched.append(i)
            if any(coincident(candidates[j - 1], b) for j in other for b in controls):
                recurring.append(i)
        if 1 not in c["matches"]:
            displaced.append(i)
            if candidates and any(coincident(candidates[0], b) for b in controls):
                recurring_leaders.append(i)
    return dict(
        searches=len(trials),
        unmatched_follow=unmatched,
        coincident_follow=recurring,
        blind_misses=displaced,
        coincident_leaders=recurring_leaders,
        absent=sum(not c["matches"] for c in trials),
        outside_budget=sum(
            bool(c["matches"]) and min(c["matches"]) > 3 for c in trials
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [j for j in JOBS if j[0] in ("injection", "control")]
    with ProcessPoolExecutor(args.workers) as pool:
        archive = dict(zip(jobs, pool.map(_read, jobs), strict=True))
    audit = compare(args.directory, archive)
    (args.directory / "overlap.json").write_text(json.dumps(audit, indent=2) + "\n")
