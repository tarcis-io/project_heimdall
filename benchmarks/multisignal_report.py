"""Rebuild the Phase 15 audit from the complete ordered trial ledger."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from heimdall.core import RemovalMode, StopReason

from .multisignal_data import PIN, PLAN, baseline_job
from .multisignal_trials import EXPERIMENTS
from .posterior import Row
from .review_report import rate


def _validate(rows: list[Row]) -> None:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        digest, filename = line.split()
        if sha256((PIN.parents[1] / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed baseline: {filename}")
    prior = {
        (r["kind"], r["index"]): r
        for r in map(
            json.loads, (PIN.parent / "v14_2/trials.jsonl").read_text().splitlines()
        )
    }
    for row, (job, mode) in zip(rows, EXPERIMENTS, strict=True):
        if (row["kind"], row["index"], row["mode"]) != (*job, mode):
            raise ValueError("Unexpected experiment order")
        if job[0] in ("single", "injection", "null", "binary"):
            old = prior[baseline_job(job)]
            if (row["name"], bool(row["first"]), row["history"][0]["groups"]) != (
                old["name"],
                bool(old["matches"]),
                old["groups"],
            ):
                raise ValueError(f"Changed initial search for {job}")
        for key in ("matched", "first", "any_rank"):
            ids = row[key]
            if ids != sorted(set(ids)) or not set(ids) <= set(range(row["truth"])):
                raise ValueError("Invalid one-to-one matching")
        ids = row["assignments"]
        if (
            sorted(i for i in ids if i is not None) != row["matched"]
            or len(ids) != len(row["periods"])
            or not set(row["follow"]) <= set(range(len(ids)))
        ):
            raise ValueError("Inconsistent selected-signal assignments")
        path = row["history"]
        if not (
            1 <= len(path) <= 3
            and row["stop"] in StopReason
            and [s["accepted"] for s in path] == [True] * (len(path) - 1) + [False]
            and len(row["matched"])
            <= len(row["periods"])
            == sum(s["selected"] is not None for s in path)
            and set(row["first"]) <= set(row["any_rank"])
        ):
            raise ValueError("Inconsistent residual history")


def _summary(rows: list[Row]) -> Row:
    n = len(rows)
    total = sum(r["truth"] for r in rows)
    out: Row = dict(
        trials=n,
        passes=sum(len(r["history"]) for r in rows),
        stops=dict(Counter(r["stop"] for r in rows)),
        accepted=dict(
            Counter(h["mode"] for r in rows for h in r["history"] if h["accepted"])
        ),
        associations=dict(
            Counter(a for r in rows for h in r["history"] for a in h["associations"])
        ),
        selected=rate(sum(bool(r["periods"]) for r in rows), n),
        follow=rate(sum(bool(r["follow"]) for r in rows), n),
        extra_follow=sum(any(i > 0 for i in r["follow"]) for r in rows),
        unmatched_follow=sum(r["unmatched_follow"] for r in rows),
    )
    if total:
        for key in ("first", "any_rank", "matched"):
            out[key] = dict(
                signals=rate(sum(len(r[key]) for r in rows), total),
                complete=rate(sum(len(r[key]) == r["truth"] for r in rows), n),
            )
        out["matched_follow"] = rate(
            sum(r["assignments"][i] is not None for r in rows for i in r["follow"]),
            total,
        )
        out["residual_matches"] = sum(
            v is not None for r in rows for v in r["assignments"][1:]
        )
        if all(r["kind"] in ("double", "triple") for r in rows):
            out["secondary"] = rate(sum(1 in r["matched"] for r in rows), n)
        out["new_groups"] = sum(len(set(r["any_rank"]) - set(r["first"])) for r in rows)
        out["new_selected"] = sum(
            len(set(r["matched"]) - set(r["first"])) for r in rows
        )
        out["missing_selected"] = sum(
            len(set(r["first"]) - set(r["matched"])) for r in rows
        )
        out["median_epoch_error_durations"] = (
            median([v for r in rows for v in r["epoch_errors"]])
            if any(r["matched"] for r in rows)
            else None
        )
    transfer = [r["transfer"] for r in rows if r["transfer"]]
    if transfer:
        out["transfer"] = dict(
            measured=len(transfer),
            above_five_percent=rate(
                sum(t["attenuation"] > 0.05 for t in transfer), len(transfer)
            ),
            lost_support=rate(
                sum(t["lost_fraction"] > 0 for t in transfer), len(transfer)
            ),
            signed=median(t["attenuation"] for t in transfer),
            median_attenuation=median(max(0.0, t["attenuation"]) for t in transfer),
            lost_fraction=median(t["lost_fraction"] for t in transfer),
        )
    return out


def report(directory: Path) -> Row:
    rows = list(map(json.loads, (directory / "trials.jsonl").read_text().splitlines()))
    _validate(rows)
    main = [r for r in rows if r["mode"] == RemovalMode.HYBRID]
    cases = {k: [r for r in main if r["kind"] == k] for k in PLAN["counts"]}
    cohorts = {k: _summary(v) for k, v in cases.items()}
    systems = cases["double"] + cases["triple"]
    synthetic = cases["single"] + systems
    real = cases["injection"]
    sub = {
        tag: _summary([r for r in systems if tag in r["tags"]])
        for tag in (
            "shallow",
            "grazing",
            "resolved",
            "overlap",
            "near_resonance",
            "ordinary",
            "red",
            "white",
        )
    }
    sub["single_shallow"] = _summary(
        [r for r in cases["single"] if "shallow" in r["tags"]]
    )
    for tag, subset in {
        "grazing_injection": [r for r in real if r["index"] // 20 % 2],
        "central_injection": [r for r in real if not r["index"] // 20 % 2],
        "Kepler": [r for r in real if r["index"] % 20 < 10],
        "TESS": [r for r in real if r["index"] % 20 >= 10],
    }.items():
        sub[tag] = _summary(subset)
    selected = sum(len(r["periods"]) for r in synthetic)
    metrics = dict(
        preservation=sum(r["preserved"] for r in rows) / len(rows),
        baseline=sum(r["baseline"] for r in rows) / len(rows),
        double=cohorts["double"]["matched"]["complete"]["rate"],
        triple=cohorts["triple"]["matched"]["complete"]["rate"],
        injection=cohorts["injection"]["matched"]["signals"]["rate"],
        grazing_injection=sub["grazing_injection"]["matched"]["signals"]["rate"],
        shallow=sub["single_shallow"]["matched"]["signals"]["rate"],
        null_follow=cohorts["null"]["follow"]["rate"],
        duplicates=sum(r["duplicates"] for r in synthetic) / selected,
        median_attenuation=_summary(systems)["transfer"]["median_attenuation"],
        unsupported=sum(r["unsupported"] for r in rows),
    )
    gates = {k: metrics[k] >= v for k, v in PLAN["minimum"].items()}
    gates.update({k: metrics[k] <= v for k, v in PLAN["maximum"].items()})
    return dict(
        version=PLAN["version"],
        trials=len(rows),
        cohorts=cohorts,
        subgroups=sub,
        combined_systems=_summary(systems),
        purity=rate(sum(len(r["matched"]) for r in synthetic), selected),
        paired={
            mode.value: _summary(
                [
                    r
                    for r in rows
                    if r["kind"] == "double"
                    and r["index"] < PLAN["paired_removal_cases"]
                    and r["mode"] == mode
                ]
            )
            for mode in RemovalMode
        },
        stars={
            name: _summary([r for r in real if r["name"] == name])
            for name in sorted({r["name"] for r in real})
        },
        metrics=metrics,
        gates=gates,
        release=PLAN["automatic_release"] and all(gates.values()),
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = report(path)
    (path / "report.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(result["gates"])
