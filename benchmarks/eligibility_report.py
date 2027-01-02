"""Fixed-denominator Phase 14.2 audit. Diagnostic timing never reranks a candidate."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from .eligibility_data import JOBS, PIN, PLAN, PRODUCTS
from .posterior import Row
from .recovery import ROOT
from .review_report import rate


def _rank(c: Row, order: str = "scored", truth: str = "matches") -> int:
    ranks = range(1, c["groups"] + 1) if order == "blind" else c[order]
    return next((i for i, r in enumerate(ranks, 1) if r in c[truth]), 0)


def _cohort(cases: list[Row]) -> Row:
    n = len(cases)
    result: Row = {}
    for name, order, truth in (
        ("blind", "blind", "matches"),
        ("legacy", "legacy", "matches"),
        ("review", "scored", "matches"),
        ("optional_timing", "scored", "alternative"),
    ):
        ranks = [_rank(c, order, truth) for c in cases]
        result[name] = dict(
            top_one=rate(ranks.count(1), n),
            top_three=rate(sum(0 < i <= 3 for i in ranks), n),
            mrr=sum(1 / i for i in ranks if i) / n,
        )
    for key in ("legacy_follow", "previous", "follow", "sparse"):
        result[key] = rate(sum(bool(set(c[key]) & set(c["matches"])) for c in cases), n)
    result["unmatched"] = rate(
        sum(bool(set(c["follow"]) - set(c["matches"])) for c in cases), n
    )
    result["abstained"] = rate(sum(not c["scored"] for c in cases), n)
    result["paths"] = dict(Counter(path for c in cases for path in c["paths"]))
    result["leading_alias"] = rate(
        sum(bool(c["scored"] and c["scored"][0] in c["alias"]) for c in cases), n
    )
    result["timing_losses"] = sum(
        _rank(c) == 1 and _rank(c, truth="alternative") != 1 for c in cases
    )
    return result


def _alignment(cases: list[Row]) -> Row:
    n = len(cases)
    first = [c["timing"][0] for c in cases if c["timing"]]
    summary: Row = {"primary_states": dict(Counter(t["state"] for t in first))}
    for key in ("before", "after"):
        # No timing solution leaves the original ephemeris in the comparison.
        trials = [t[key] or t["before"] for t in first if t["before"]]
        aligned = [t for t in trials if t["harmonic"] is None]
        summary[key] = dict(
            midpoint=rate(
                sum(abs(t["midpoint"]) <= PLAN["midpoint_durations"] for t in aligned),
                n,
            ),
            rms=rate(sum(t["rms"] <= PLAN["rms_durations"] for t in aligned), n),
            measured=len(aligned),
            median_absolute={
                metric: median(abs(t[metric]) for t in aligned) if aligned else None
                for metric in (
                    "original_epoch",
                    "midpoint",
                    "period_error_seconds",
                    "drift",
                    "rms",
                    "maximum",
                    "future",
                )
            },
        )
    return summary


def _validate(cases: list[Row]) -> None:
    if tuple((c["kind"], c["index"]) for c in cases) != JOBS:
        raise ValueError("Incomplete or reordered trial population")
    if len(set((x["mission"], x["id"]) for x in PRODUCTS)) != 30 or any(
        x["name"] in ("pi Men", "16 Cyg A") for x in PRODUCTS
    ):
        raise ValueError("Targets overlap")
    for c in cases:
        ranks = set(range(1, c["groups"] + 1))
        for field in (
            "scored",
            "legacy",
            "matches",
            "legacy_follow",
            "previous",
            "follow",
            "alias",
            "sparse",
            "alternative",
        ):
            if len(set(c[field])) != len(c[field]) or not set(c[field]) <= ranks:
                raise ValueError("Invalid candidate rank")
        if (
            not set(c["follow"]) <= set(c["scored"])
            or set(c["follow"]) & set(c["sparse"] + c["alias"])
            or len(c["paths"]) != len(c["follow"])
        ):
            raise ValueError("Unsupported eligibility route")
        if (
            c["kind"] not in ("control", "binary", "null")
            and [t["rank"] for t in c["timing"]] != c["scored"]
        ):
            raise ValueError("Incomplete timing comparison")


def report(directory: Path) -> Row:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError("Phase 14.1 changed")
    cases = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    _validate(cases)

    def group(*names: str) -> list[Row]:
        return [c for c in cases if c["kind"] in names]

    dense = group("resolved", "shallow", "grazing")
    injections = group("injection")
    signal = dense + injections
    populations = {
        kind: _cohort(group(kind))
        for kind in ("replay", "resolved", "shallow", "grazing", "sparse", "injection")
    }
    populations.update(
        dense=_cohort(dense),
        correlated=_cohort([c for c in dense if c["index"] % 4 >= 2]),
        long_grazing=_cohort([c for c in group("grazing") if c["index"] % 2 == 0]),
        grazing_injection=_cohort([c for c in injections if c["index"] // 20 % 2]),
    )
    controls = {
        kind: rate(sum(bool(c["follow"]) for c in group(kind)), len(group(kind)))
        for kind in ("null", "binary", "control")
    }
    alignment = {
        name: _alignment(data)
        for name, data in (
            ("dense", dense),
            ("injection", injections),
            ("replay", group("replay")),
        )
    }
    lost = [c for c in signal if _rank(c) == 1 and _rank(c, truth="alternative") != 1]
    aliases = [
        c
        for c in signal + group("sparse")
        if _rank(c, "blind") == 1
        and _rank(c) != 1
        and c["scored"]
        and c["scored"][0] in c["alias"]
    ]
    metrics = {
        k: populations[k]["review"]["top_one"]
        for k in ("dense", "resolved", "shallow", "grazing", "correlated", "injection")
    }
    metrics.update(
        retention=rate(sum(c["retained"] for c in cases), len(cases)),
        sparse=populations["sparse"]["sparse"],
        binary=rate(
            sum(bool(c["groups"]) and not c["follow"] for c in group("binary")),
            len(group("binary")),
        ),
        follow=populations["dense"]["follow"],
        grazing_follow=populations["grazing"]["follow"],
        midpoint=alignment["dense"]["after"]["midpoint"],
        rms=alignment["dense"]["after"]["rms"],
    )
    gates = {
        name: metrics[name]["rate"] >= limit for name, limit in PLAN["minimum"].items()
    }
    maxima = PLAN["maximum"]
    gates.update(
        null=controls["null"]["rate"] <= maxima["null"],
        timing_regression=len(lost) / len(signal) <= maxima["timing_regression"],
        unexplained_alias_losses=sum(
            not c["blind_risks"] and 1 in c["scored"] for c in aliases
        )
        <= maxima["unexplained_alias_losses"],
        replay_epoch_improvement=populations["replay"]["optional_timing"]["top_one"][
            "hits"
        ]
        > populations["replay"]["review"]["top_one"]["hits"],
    )
    stars = {}
    for item in PRODUCTS[:20]:
        rows = [c for c in injections if c["name"] == item["name"]]
        stars[item["name"]] = dict(
            mission=item["mission"],
            trials=len(rows),
            original=sum(_rank(c) == 1 for c in rows),
            optional=sum(_rank(c, truth="alternative") == 1 for c in rows),
            follow=sum(bool(set(c["matches"]) & set(c["follow"])) for c in rows),
        )
    return dict(
        version=PLAN["version"],
        searches=len(cases),
        groups=sum(c["groups"] for c in cases),
        abstentions=sum(c["groups"] - len(c["scored"]) for c in cases),
        cohorts=populations,
        controls=controls,
        stars=stars,
        alignment=alignment,
        metrics=metrics,
        gates=gates,
        timing_losses=[(c["kind"], c["index"]) for c in lost],
        alias_displacements=[(c["kind"], c["index"]) for c in aliases],
        release=False,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    (path / "report.json").write_text(
        json.dumps(report(path), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
