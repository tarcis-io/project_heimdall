"""Review the preregistered search population with paired ranking metrics."""

import json
import sys
from hashlib import sha256
from math import sqrt
from pathlib import Path

from .posterior import Row
from .recovery import ROOT
from .review_trials import JOBS, PIN, PLAN


def rate(hits: int, total: int) -> Row:
    """Descriptive 95% Wilson interval. Reused stars limit independence."""
    z = 1.959963984540054
    p = hits / total
    center = hits + z * z / 2
    half = z * sqrt(hits * (1 - p) + z * z / 4)
    return dict(
        hits=hits,
        total=total,
        rate=p,
        wilson95=[
            max(0, (center - half) / (total + z * z)),
            min(1, (center + half) / (total + z * z)),
        ],
    )


def _rank(case: Row, method: str) -> int:
    order = range(1, case["groups"] + 1) if method == "blind" else case[method]
    return next((j for j, r in enumerate(order, 1) if r in case["matches"]), 0)


def recovery(cases: list[Row]) -> Row:
    result: Row = {}
    for method in ("blind", "legacy", "scored"):
        ranks = [_rank(c, method) for c in cases]
        result[method] = dict(
            top_one=rate(ranks.count(1), len(cases)),
            top_three=rate(sum(1 <= r <= 3 for r in ranks), len(cases)),
            mrr=sum(1 / r for r in ranks if r) / len(cases),
        )
    for route in ("legacy_routes", "follow", "sparse"):
        result[route] = rate(
            sum(bool(set(c["matches"]).intersection(c[route])) for c in cases),
            len(cases),
        )
    result["all_abstain"] = rate(sum(not c["scored"] for c in cases), len(cases))
    return result


def _validate(cases: list[Row]) -> None:
    if tuple((c["split"], c["kind"], c["index"]) for c in cases) != JOBS:
        raise ValueError("Expected every planned trial in order")
    for c in cases:
        ranks = set(range(1, c["groups"] + 1))
        for field in (
            "matches",
            "legacy",
            "legacy_routes",
            "scored",
            "follow",
            "alias",
            "sparse",
            "alternatives",
        ):
            items = c[field]
            if len(items) != len(set(items)) or not set(items) <= ranks:
                raise ValueError("Invalid search ranks")
        routes = c["follow"] + c["alias"] + c["sparse"]
        if (
            len(set(routes)) != len(routes)
            or not set(routes) <= set(c["scored"])
            or not set(c["legacy_routes"]) <= set(c["legacy"])
        ):
            raise ValueError("Inconsistent review routes")


def _losses(cases: list[Row]) -> list[Row]:
    losses = []
    for c in cases:
        if _rank(c, "blind") != 1 or _rank(c, "scored") == 1:
            continue
        leader = next(iter(c["scored"]), None)
        alias = leader in c["alternatives"] or leader in c["alias"]
        losses.append(
            dict(
                kind=c["kind"],
                index=c["index"],
                leader=leader,
                alias=alias,
                reason=c["blind_reason"],
                risks=c["blind_risks"],
                explained=bool(c["blind_risks"] or c["blind_route"] == "abstain"),
            )
        )
    return losses


def report(directory: Path) -> Row:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError("Phase 14 baseline changed")
    cases = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    _validate(cases)
    dev = [c for c in cases if c["split"] == "development"]
    held = [c for c in cases if c["split"] == "evaluation"]
    dense = [c for c in held if c["kind"] in ("resolved", "shallow", "grazing")]
    signals = [c for c in held if c["kind"] != "null"]
    null = [c for c in held if c["kind"] == "null"]
    binary = [
        c
        for c in dev
        if c["kind"] == "binary" or c["kind"] == "archive" and c["index"] in (5, 9)
    ]
    groups = {
        kind: recovery([c for c in signals if c["kind"] == kind])
        for kind in ("resolved", "shallow", "grazing", "sparse", "injection")
    }
    groups["dense"] = recovery(dense)
    groups["correlated"] = recovery([c for c in dense if c["index"] % 4 >= 2])
    groups["gapped"] = recovery([c for c in dense if c["index"] & 4])
    for label, index in (("long", 0), ("short", 1)):
        groups[label] = recovery([c for c in dense if c["index"] % 2 == index])
    for name in ("pi Men", "16 Cyg A"):
        groups[name] = recovery([c for c in signals if c["name"] == name])
    false = rate(sum(bool(c["follow"]) for c in null), len(null))
    metrics = {
        k: groups[k]["scored"]["top_one"]
        for k in ("resolved", "shallow", "grazing", "dense", "injection", "correlated")
    }
    metrics.update(
        sparse_review=groups["sparse"]["sparse"],
        positive_follow_up=groups["dense"]["follow"],
        binary_review=rate(
            sum(not c["follow"] and c["groups"] > 0 for c in binary), len(binary)
        ),
        retention=rate(sum(c["retained"] for c in cases), len(cases)),
    )
    gates = {k: metrics[k]["rate"] >= limit for k, limit in PLAN["minimum"].items()}
    losses = _losses(signals)
    gates["null_follow_up"] = false["rate"] <= PLAN["maximum_null_follow_up"]
    gates["alias_losses"] = (
        sum(c["alias"] and not c["explained"] for c in losses)
        <= PLAN["maximum_unexplained_alias_losses"]
    )
    total = sum(c["groups"] for c in cases)
    scored = sum(len(c["scored"]) for c in cases)
    return dict(
        version=PLAN["version"],
        searches=len(cases),
        groups=total,
        scored=scored,
        abstentions=total - scored,
        abstention_fraction=1 - scored / total,
        development=dict(
            dense=recovery([c for c in dev if c["kind"] == "evaluation"]),
            sparse=recovery([c for c in dev if c["kind"] == "sparse"]),
            injections=recovery(
                [c for c in dev if c["kind"] == "blind" and c["index"] < 6]
            ),
            archive={
                c["name"]: c["blind_route"]
                for c in dev
                if c["kind"] in ("archive", "binary")
            },
            control_follow_up=sum(
                bool(c["follow"])
                for c in dev
                if c["kind"] == "blind" and c["index"] >= 6
            ),
        ),
        evaluation=groups,
        null_follow_up=false,
        legacy_null_follow_up=rate(sum(c["legacy_follow"] for c in null), len(null)),
        null_scored=rate(sum(bool(c["scored"]) for c in null), len(null)),
        correlated_null_follow_up=rate(
            sum(bool(c["follow"]) for c in null if c["index"] % 4 >= 2), len(null) // 2
        ),
        displacements=losses,
        metrics=metrics,
        gates=gates,
        release=False,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    (path / "report.json").write_text(
        json.dumps(report(path), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
