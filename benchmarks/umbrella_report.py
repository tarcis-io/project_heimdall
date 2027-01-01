"""Phase 11.2 release gates. Screens never count as failed scientific trials."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from heimdall.core import GeometryChart, GeometryOutcome

from .geometry_report import rate
from .posterior import Row
from .recovery import ROOT
from .umbrella_reference import CASES
from .umbrella_validation import BALANCED, FOLLOWUP, MATCHED, REAL, RESOLVED, SELECT

PIN = ROOT / "v11_2"
PLAN = json.loads((PIN / "plan.json").read_text())
PARAMS = ("period", "epoch", "radius", "impact", "axis")


def read(directory: Path, stage: str) -> list[Row]:
    return [
        json.loads(line)
        for line in (directory / f"{stage}.jsonl").read_text().splitlines()
    ]


def baseline() -> bool:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        expected, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != expected:
            return False
    return True


def gate(score: Row, low: float, high: float = 1.0) -> Row:
    status = "inconclusive"
    if score["total"] >= PLAN["minimum_cases"]:
        a, b = score["wilson95"]
        if a >= low and b <= high:
            status = "pass"
        elif b < low or a > high:
            status = "fail"
    return {"measured": score, "target": [low, high], "status": status}


def summary(rows: list[Row]) -> Row:
    costs = [r["proposals"] / r["ess"] for r in rows if r["ess"] > 0]
    return {
        "n": len(rows),
        "outcomes": dict(Counter(r["status"] for r in rows)),
        "available": rate(sum(r["mass"] is not None for r in rows), len(rows)),
        "computational": rate(
            sum(
                r["mass"] is not None or r["status"] == GeometryOutcome.NORMALIZATION
                for r in rows
            ),
            len(rows),
        ),
        "prior_assessed": sum(r["stable"] is not None for r in rows),
        "median_proposals_per_min_bulk_ess": median(costs) if costs else None,
    }


def coverage(rows: list[Row]) -> Row:
    valid = [r for r in rows if r["mass"] is not None and r["period_match"]]
    output: Row = {}
    for j, name in enumerate(PARAMS):
        informative = [r for r in valid if r["estimates"][j]["contraction"] > 0.5]
        levels: Row = {}
        for i, level in enumerate(PLAN["coverage"]):

            def limits(r: Row, column: int = j, index: int = i) -> tuple[float, float]:
                _, lo, hi = r["estimates"][column]["intervals"][index]
                return (lo, hi)

            hits = [r for r in valid if limits(r)[0] <= r["truth"][j] <= limits(r)[1]]
            levels[level] = {
                "conditional": rate(len(hits), len(valid)),
                "informative": rate(
                    sum(r in informative for r in hits), len(informative)
                ),
                "end_to_end": rate(len(hits), len(rows)),
                "width": median(limits(r)[1] - limits(r)[0] for r in valid)
                if valid
                else None,
            }
        ranks: list[int] = [sum(r["rank"][j] == k for r in valid) for k in range(3)]
        output[name] = {
            "levels": levels,
            "availability": rate(len(informative), len(rows)),
            "bias": median(r["estimates"][j]["median"] - r["truth"][j] for r in valid)
            if valid
            else None,
            "contraction": median(r["estimates"][j]["contraction"] for r in valid)
            if valid
            else None,
            "ranks": ranks,
            "rank_cdf": (np.cumsum(ranks) / len(valid)).tolist() if valid else None,
        }
    return output


def agreement(rows: list[Row], refs: list[Row]) -> Row:
    by_index = {r["index"]: r for r in rows}
    pairs: list[Row] = []
    usable = [
        v
        for v in refs
        if v["calls"] < 120000 and v["ess"] >= 400 and (v["logz_error"] < 0.5)
    ]
    for v in usable:
        r = by_index[v["index"]]
        if r["mass"] is None:
            continue
        a = np.array(
            [
                [p["intervals"][3][1], p["median"], p["intervals"][3][2]]
                for p in r["estimates"]
            ]
        )
        b = np.array(v["intervals"])
        diff = abs(a - b) / np.maximum(1e-15, b[:, 2:] - b[:, :1])
        pairs.append(
            {
                "index": r["index"],
                "max_median_shift": float(diff[:, 1].max()),
                "mean_quantile_distance": float(diff.mean()),
                "max_endpoint_shift": float(diff[:, [0, 2]].max()),
                "mass_delta": abs(v["mass"] - r["mass"]),
                "max_correlation_delta": float(
                    np.max(abs(np.array(r["corr"])[:5, :5] - v["correlation"]))
                ),
            }
        )
    return {"attempted": len(refs), "reference_usable": len(usable), "pairs": pairs}


def targets(groups: dict[str, list[Row]], stats: Row, cal: Row) -> Row:
    grazing = groups["grazing"]
    resolved = groups["resolved"]
    usable = [r for r in grazing if r["mass"] is not None]
    hits = sum(r["mass"] >= PLAN["risk_threshold"] for r in usable)
    measures = {k: stats[k]["computational"] for k in ("resolved", "full", "grazing")}
    measures.update(
        conditional_risk=rate(hits, len(usable)),
        end_to_end_risk=rate(hits, len(grazing)),
        resolved_availability=rate(
            sum(r["status"] == GeometryOutcome.IDENTIFIED for r in resolved),
            len(resolved),
        ),
    )
    gates = {k: gate(measures[k], v) for k, v in PLAN["rates"].items()}
    for name, bound in PLAN["errors"].items():
        cohort = resolved if name.startswith("resolved") else groups["full"]
        j = 3 if name == "impact" else 2
        errors = [
            abs(r["estimates"][j]["median"] - r["truth"][j])
            / (r["truth"][j] if j == 2 else 1.0)
            for r in cohort
            if r["status"] == GeometryOutcome.IDENTIFIED
        ]
        value = median(errors) if errors else None
        gates[name] = {
            "total": len(errors),
            "measured": value,
            "target": bound,
            "status": "inconclusive"
            if value is None or len(errors) < PLAN["minimum_cases"]
            else "pass"
            if value <= bound
            else "fail",
        }
    for key in ("sbc", "fixed", "grazing"):
        for param in ("radius", "impact", "axis"):
            for level, bounds in PLAN["coverage"].items():
                gates[f"{key}_{param}_{level}"] = gate(
                    cal[key][param]["levels"][level]["informative"], *bounds
                )
    return gates


def report(directory: Path, full: bool = False) -> Row:
    screen, boundary, long, archive, raw, matched, refs = [
        read(directory, f)
        for f in (
            "screen",
            "boundary",
            "full" if full else "long",
            "archive",
            "injections",
            "matched",
            "reference",
        )
    ]
    if not full:
        long.extend(read(directory, "balanced"))
        long.extend(read(directory, "resolved"))
    followup = read(directory, "followup")
    all_rows = screen + boundary + long + archive + raw + matched + followup
    repeated = {r["index"]: r for r in followup}
    latest = [repeated.get(r["index"], r) for r in raw]
    held = [r for r in long if r["index"] // 5 % 5 != 0]
    fixed = [r for r in held if r["index"] >= 250]
    groups: dict[str, list[Row]] = {
        "sbc": [r for r in held if r["index"] < 250],
        "fixed": fixed,
        "resolved": [r for r in fixed if r["group"] == "resolved"],
        "full": [r for r in fixed if sum(r["truth"][2:4]) < 1],
        "grazing": [r for r in fixed if sum(r["truth"][2:4]) >= 1],
        "injections": latest,
        "noise_mismatch": [r for r in fixed if 450 <= r["index"] < 550],
        "matched_ma4": [r for r in fixed if 550 <= r["index"] < 650],
        "sensitivity": [r for r in fixed if r["index"] >= 650],
    }
    stats = {k: summary(v) for k, v in groups.items()}
    cal = {k: coverage(v) for k, v in groups.items()}
    gates = targets(groups, stats, cal)
    old = {
        r["index"]: r
        for stage in ("long", "extended")
        for r in read(ROOT / "v11_1", stage)
    }
    paired = [r for r in long if r["index"] in old]
    checks = {
        "frozen": baseline(),
        "retention": (directory / "retention.json").read_bytes()
        == (ROOT / "v9_1/retention.json").read_bytes(),
        "screen": [r["index"] for r in screen] == list(range(776)),
        "boundary": [r["index"] for r in boundary] == list(range(876, 926)),
        "long": [r["index"] for r in long]
        == list(range(750) if full else (*SELECT, *BALANCED, *RESOLVED)),
        "baseline_truth": all(r["truth"] == old[r["index"]]["truth"] for r in paired),
        "independent_seeds": len(set(r["seed"] for r in screen + boundary + raw))
        == len(screen + boundary + raw),
        "paired": all(r["truth"] == screen[r["index"]]["truth"] for r in long),
        "followup": [r["index"] for r in followup] == list(FOLLOWUP),
        "expected_support": all(
            r["status"] != GeometryOutcome.FAILURE
            and (r["status"] == GeometryOutcome.INSUFFICIENT) == (r["index"] == 765)
            for r in all_rows
        ),
        "real": [r["index"] for r in archive] == list(REAL),
        "references": [r["index"] for r in refs] == list(CASES),
        "injections": [r["index"] for r in raw] == list(range(776, 876)),
        "replay": set(PLAN["replay"]) <= {r["index"] for r in long},
        "difficult": [int(r["name"]) for r in screen[750:756]] == PLAN["difficult"],
        "charts": [(r["index"], r["chart"]) for r in matched]
        == [(i, c.value) for i in MATCHED for c in GeometryChart],
        "preserved": all(r["preserved"] for r in all_rows),
        "no_release": not any(r["eligible"] for r in all_rows),
        "safe": all(
            r["mass"] is None
            and (not r.get("estimates"))
            or (
                r["mass"] is not None
                and r["normalization"]["connected"]
                and r["normalization"]["stable"]
                and (
                    r["status"]
                    in (
                        GeometryOutcome.IDENTIFIED,
                        GeometryOutcome.MULTIMODAL,
                        GeometryOutcome.DEGENERATE,
                        GeometryOutcome.PRIOR,
                    )
                )
            )
            for r in all_rows
        ),
    }
    return {
        "version": "11.2",
        "checks": checks,
        "calibrated": False,
        "readiness": "experimental",
        "stages": {
            "screen": summary(screen),
            "boundary": summary(boundary),
            "long": summary(long),
            "archive": summary(archive),
            "followup": summary(followup),
            "raw_screen": summary(raw),
            "validation_only": summary(held),
            "difficult": summary(screen[750:756]),
        },
        "charts": {
            k.value: summary([r for r in matched if r["chart"] == k])
            for k in GeometryChart
        },
        "period_matches": rate(sum(r["period_match"] for r in raw), len(raw)),
        "validation": stats,
        "calibration": cal,
        "baseline_comparison": {
            "paired_cases": len(paired),
            "phase111_explored": sum(
                old[r["index"]]["quality"]["exploration"] for r in paired
            ),
            "phase112_reconstructed": sum(r["mass"] is not None for r in paired),
            "fixed_replays": [
                {
                    "index": r["index"],
                    "status": r["status"],
                    "ess": r["ess"],
                    "mass": r["mass"],
                }
                for r in long
                if r["index"] in PLAN["replay"]
            ],
        },
        "reference": agreement(long, refs),
        "gates": gates,
    }


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    full = "--full" in sys.argv
    result = report(directory, full)
    (directory / ("full-report.json" if full else "report.json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if not all(result["checks"].values()):
        raise SystemExit("Phase 11.2 regression failed")
