"""Audit all planned searches, counting abstentions as missed recoveries."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .posterior import Row
from .priority_trials import JOBS, PIN, PLAN
from .recovery import ROOT


def recovery(cases: list[Row]) -> Row:
    matched = []
    for case in cases:
        matched.append(
            next(
                (
                    i
                    for i, r in enumerate(case["rows"], 1)
                    if r["match"] and r["score"] is not None
                ),
                0,
            )
        )
    return dict(
        searches=len(cases),
        blind_first=sum(
            any(r["rank"] == 1 and r["match"] for r in c["rows"]) for c in cases
        ),
        first=matched.count(1),
        scored=sum(bool(i) for i in matched),
        follow_up=sum(
            any(r["match"] and r["queue"] == "follow_up" for r in c["rows"])
            for c in cases
        ),
    )


def report(directory: Path) -> Row:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError("Phase 13.1 baseline changed")
    data = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    if tuple((r["kind"], r["index"]) for r in data) != JOBS:
        raise ValueError("Incomplete or reordered search population")

    def subset(kind: str) -> list[Row]:
        return [c for c in data if c["kind"] == kind]

    for c in data:
        if sorted(r["rank"] for r in c["rows"]) != list(
            range(1, c["groups"] + 1)
        ) or any((r["score"] is None) != (r["queue"] == "abstain") for r in c["rows"]):
            raise ValueError("Invalid candidate ledger")
    dense = subset("evaluation")
    counts = recovery(dense)
    null = subset("null")
    archive = subset("archive")
    binaries = [archive[5], archive[9]]
    flagged = sum(
        bool(c["rows"])
        and all(r["queue"] != "follow_up" for r in c["rows"])
        and any("vetting" in r["issues"] for r in c["rows"])
        for c in binaries
    )

    def promoted(c: Row) -> bool:
        return any(r["queue"] == "follow_up" for r in c["rows"])

    false = sum(map(promoted, null))
    kept = sum(c["retained"] for c in data)
    gates = dict(
        top_one=counts["first"] / len(dense) >= PLAN["minimum_top_one"],
        binary_review=flagged / len(binaries) >= PLAN["minimum_binary_review"],
        null_follow_up=false / len(null) <= PLAN["maximum_null_follow_up"],
        retention=kept / len(data) >= PLAN["minimum_retention"],
    )
    return dict(
        version=PLAN["version"],
        searches=len(data),
        retained_searches=kept,
        queues=dict(Counter(r["queue"] for c in data for r in c["rows"])),
        alias_searches=sum(any(r["alias"] for r in c["rows"]) for c in data),
        leading_alias=sum(
            bool(c["rows"]) and bool(c["rows"][0]["alias"]) for c in data
        ),
        evaluation=counts,
        by_signal={
            name: recovery([c for c in dense if c["name"] == name])
            for name in ("resolved", "shallow", "grazing")
        },
        correlated=recovery(dense[12:]),
        sparse=recovery(subset("sparse")),
        injections=recovery(subset("blind")[:6]),
        controls_follow_up=sum(map(promoted, subset("blind")[6:])),
        null=dict(
            searches=len(null),
            follow_up=false,
            correlated_follow_up=sum(map(promoted, null[12:])),
            scored=sum(any(r["score"] is not None for r in c["rows"]) for c in null),
        ),
        binary_flags=flagged,
        archive={c["name"]: c["rows"][0] if c["rows"] else None for c in archive},
        gates=gates,
        informative_follow_up=counts["follow_up"] > 0,
        release=False,
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    (directory / "report.json").write_text(
        json.dumps(report(directory), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
