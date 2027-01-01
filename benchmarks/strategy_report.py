"""Frozen Phase 11.3 decision criteria. Sampling failures stay in availability rates."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from .geometry_report import rate
from .posterior import Row
from .recovery import ROOT
from .strategy_nested import JOBS, agreement
from .strategy_trials import DEEP, MATCH, STANDARD
from .umbrella_report import coverage, gate, read

PIN = ROOT / "v11_3"
PLAN = json.loads((PIN / "plan.json").read_text())


def baseline() -> bool:
    return all(
        sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest
        for digest, name in (
            line.split() for line in (PIN / "baseline.sha256").read_text().splitlines()
        )
    )


def flatten(row: Row) -> Row:
    a = row["results"][0]
    matched = (
        row["truth"] is not None and abs(row["period"] / row["truth"][0] - 1) < 0.005
    )
    return {
        **a,
        "index": row["index"],
        "period_match": matched,
        "group": row["group"],
        "truth": row["truth"],
    }


def diagnostics(rows: list[Row]) -> Row:
    windows = [w for a in rows for w in a["windows"]]
    by_name: dict[str, Counter[str]] = {}
    for window in windows:
        for name, values in window["diagnostics"].items():
            by_name.setdefault(name, Counter()).update(values[-1])
    labels: dict[str, Counter[str]] = {}
    for row in rows:
        for parameter, state in row["state"].items():
            labels.setdefault(parameter, Counter())[state] += 1
    costs = []
    for a in rows:
        if a["windows"]:
            ess = min(
                min(d[1], d[2]) for w in a["windows"] for d in w["diagnostics"].values()
            )
            costs.append(a["calls"] / ess)
    return {
        "n": len(rows),
        "available": rate(sum(not a["failures"] for a in rows), len(rows)),
        "strategies": dict(Counter(a["strategy"] for a in rows)),
        "failure_counts": dict(Counter(s for a in rows for s in a["failures"])),
        "window_count": len(windows),
        "parameter_failures": by_name,
        "parameter_states": labels,
        "total_calls": sum(a["calls"] for a in rows),
        "refit_calls": sum(v["calls"] for a in rows for v in a["refits"]),
        "median_calls_per_min_ess": median(costs) if costs else None,
        "median_seconds": median(a["seconds"] for a in rows) if rows else None,
        "median_calls": median(a["calls"] for a in rows) if rows else None,
        "sensitivity_assessed": sum(
            bool(a["refits"]) and all(not v["failures"] for v in a["refits"])
            for a in rows
        ),
    }


def decisions(cohorts: dict[str, list[Row]], cal: Row) -> Row:
    gates: Row = {}
    for name in ("resolved", "full", "grazing"):
        group = cohorts[name]
        gates[name] = gate(
            rate(sum(not a["failures"] for a in group), len(group)), PLAN["rates"][name]
        )
    grazing = cohorts["grazing"]
    valid = [a for a in grazing if a["mass"] is not None]
    hits = sum(a["mass"] >= PLAN["risk_threshold"] for a in valid)
    for name, den in (
        ("conditional_risk", len(valid)),
        ("end_to_end_risk", len(grazing)),
    ):
        gates[name] = gate(rate(hits, den), PLAN["rates"][name])
    resolved = cohorts["resolved"]
    gates["resolved_availability"] = gate(
        rate(
            sum(
                all(
                    a["state"].get(key) == "constrained"
                    for key in ("radius_ratio", "impact", "scaled_axis")
                )
                for a in resolved
            ),
            len(resolved),
        ),
        PLAN["rates"]["resolved_availability"],
    )
    for name, bound in PLAN["errors"].items():
        rows = resolved if name == "resolved_radius" else cohorts["full"]
        j = 3 if name == "impact" else 2
        errors = [
            abs(a["estimates"][j]["median"] - a["truth"][j])
            / (1 if j == 3 else a["truth"][j])
            for a in rows
            if a["state"].get("impact" if j == 3 else "radius_ratio") == "constrained"
        ]
        value = median(errors) if errors else None
        gates[name] = {
            "target": bound,
            "total": len(errors),
            "measured": value,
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


def nested_summary(rows: list[Row], validation: list[Row]) -> Row:
    result: Row = {}
    for dynamic, live in ((False, 100), (True, 100), (False, 250), (True, 250)):
        selected = [
            r
            for r in rows
            if r["runs"][0]["dynamic"] == dynamic and r["runs"][0]["live"] == live
        ]
        valid = [r for r in selected if r["passed"]]
        paired = []
        for r in valid:
            m = validation[r["index"]]
            if m["mass"] is None:
                continue
            x, y = r["runs"]
            shifts = []
            for a, b, v in zip(
                x["intervals"], y["intervals"], m["estimates"], strict=True
            ):
                shifts.append(
                    abs((a[1] + b[1]) / 2 - v["median"])
                    / max(1e-15, (a[2] + b[2] - a[0] - b[0]) / 2)
                )
            paired.append(
                dict(
                    index=r["index"],
                    max_shift=max(shifts),
                    mass_change=abs(m["mass"] - (x["mass"] + y["mass"]) / 2),
                )
            )
        name = ("dynamic" if dynamic else "static") + str(live)
        # Count each truth once, using the first run after repeated validation.
        held = [r for r in valid if (r["index"] // 5) % 5 != 0]
        reference_coverage: Row = {}
        for group, subset in (
            ("sbc", [r for r in held if r["index"] < 250]),
            ("fixed", [r for r in held if r["index"] >= 250]),
        ):
            reference_coverage[group] = {}
            for j, param in enumerate(("period", "epoch", "radius", "impact", "axis")):
                hits = 0
                for r in subset:
                    lo, _, hi = r["runs"][0]["intervals"][j]
                    hits += int(lo <= validation[r["index"]]["truth"][j] <= hi)
                reference_coverage[group][param] = rate(hits, len(subset))
        result[name] = {
            "conditional_95": reference_coverage,
            "repeat_agreement": rate(len(valid), len(selected)),
            "paired": paired,
            "median_calls": median(x["calls"] for r in selected for x in r["runs"]),
            "call_limits": sum(
                x["calls"] >= x["limit"] for r in selected for x in r["runs"]
            ),
            "median_seconds": median(x["seconds"] for r in selected for x in r["runs"]),
            "fixed_passed": [r["index"] for r in valid if r["index"] >= 250],
        }
    return result


def report(directory: Path) -> Row:
    validation, real, matched, nested, analytic = [
        read(directory, k)
        for k in ("validation", "real", "matched", "nested", "analytical")
    ]
    deep = read(directory, "deep")
    fallback = read(directory, "fallback")
    rows = [flatten(r) for r in validation]
    held = [r for r in rows if (r["index"] // 5) % 5 != 0]
    fixed = [r for r in held if r["index"] >= 250]
    raw = [flatten(r) for r in real]
    groups: dict[str, list[Row]] = {
        "sbc": [r for r in held if r["index"] < 250],
        "fixed": fixed,
        "resolved": [r for r in fixed if r["group"] == "resolved"],
        "grazing": [r for r in fixed if sum(r["truth"][2:4]) >= 1],
        "full": [r for r in fixed if sum(r["truth"][2:4]) < 1],
        "boundary": [r for r in fixed if r["group"] == "boundary"],
        "noise_mismatch": [r for r in fixed if 450 <= r["index"] < 550],
        "matched_ma4": [r for r in fixed if 550 <= r["index"] < 650],
        "sensitivity": [r for r in fixed if r["index"] >= 650],
        "injections": raw[26:],
        "archive": raw[6:26],
        "difficult": raw[:6],
    }
    cal = {k: coverage(v) for k, v in groups.items() if k != "archive"}
    gates = decisions(groups, cal)
    methods = ("metropolis", "differential_evolution", "tempered", "umbrella")
    attempts = [a for r in validation + real + matched + deep for a in r["results"]]
    profiles = attempts + [a for r in attempts for a in r["refits"]]
    earlier = read(ROOT / "v11_2", "screen")
    old = [
        r for key in ("long", "balanced", "resolved") for r in read(ROOT / "v11_2", key)
    ]
    checks = {
        "frozen": baseline(),
        "thresholds": (
            STANDARD.max_rhat == PLAN["rhat"]
            and STANDARD.min_bulk == PLAN["bulk"]
            and STANDARD.min_tail == PLAN["tail"]
            and STANDARD.max_relative_mcse == PLAN["relative_mcse"]
            and len(MATCH) == PLAN["comparison_cases"]
        ),
        "fallback": [r["index"] for r in fallback] == [55, 56]
        and all(
            r["preserved"]
            and not r["eligible"]
            and (
                len(r["reference_calls"]) == 2
                if r["primary"]["failures"]
                else r["last"] == r["primary"]["strategy"]
            )
            for r in fallback
        ),
        "retention": (directory / "retention.json").read_bytes()
        == (ROOT / "v11_2/retention.json").read_bytes(),
        "paired": [r["index"] for r in validation] == list(range(750))
        and all(
            a["truth"] == b["truth"] and a["seed"] == b["seed"]
            for a, b in zip(validation, earlier[:750], strict=True)
        ),
        "real": [r["index"] for r in real] == list(range(750, 876)),
        "difficult": [int(r["name"]) for r in real[:6]] == PLAN["difficult"],
        "deep": [r["index"] for r in deep] == list(DEEP)
        and all(tuple(a["strategy"] for a in r["results"]) == methods for r in deep),
        "comparison": [r["index"] for r in matched] == list(MATCH)
        and all(tuple(a["strategy"] for a in r["results"]) == methods for r in matched),
        "reference": [
            (r["index"], r["runs"][0]["dynamic"], r["runs"][0]["live"]) for r in nested
        ]
        == JOBS
        and all(
            len(r["runs"]) == 2
            and r["runs"][0]["seed"] != r["runs"][1]["seed"]
            and r["passed"] == agreement(*r["runs"])["passed"]
            and all(
                r["runs"][0][k] == r["runs"][1][k] for k in ("dynamic", "live", "limit")
            )
            for r in nested
        ),
        "analytic": [(r["index"], r["method"]) for r in analytic]
        == [(i, m) for i in range(24) for m in methods[:3]]
        and all(
            r["mean_error"] < 0.25
            and r["variance_error"] < 0.35
            and r["correlation_error"] < 0.2
            for r in analytic
        ),
        "no_invalid_mass": all(
            (v["mass"] is None) == bool(v["failures"]) for v in profiles
        ),
        "no_promotion": all(
            r["preserved"]
            and not r["eligible"]
            and bool(r["failures"]) == ("estimates" not in r)
            for r in attempts
        ),
        "support": all(
            not any("numerical_failure" in a["failures"] for a in r["results"])
            and (
                ("insufficient_support" in r["results"][0]["failures"])
                == (r["index"] == 765)
            )
            for r in validation + real + matched + deep
        ),
    }
    return {
        "version": "11.3",
        "checks": checks,
        "validation": {k: diagnostics(v) for k, v in groups.items()},
        "gates": gates,
        "calibration": cal,
        "reference": nested_summary(nested, rows),
        "fallback": [
            {"index": r["index"], "last": r["last"], "failures": r["failures"]}
            for r in fallback
        ],
        "comparisons": {
            m: diagnostics(
                [a for r in matched for a in r["results"] if a["strategy"] == m]
            )
            for m in methods
        },
        "extended_comparisons": {
            m: diagnostics(
                [a for r in deep for a in r["results"] if a["strategy"] == m]
            )
            for m in methods
        },
        "paired_baseline": {
            "total": len(old),
            "previous": sum(r["mass"] is not None for r in old),
            "current": sum(rows[r["index"]]["mass"] is not None for r in old),
        },
        "replays": [
            {k: rows[i][k] for k in ("index", "strategy", "mass", "failures")}
            for i in PLAN["replay"]
        ],
        "period_recovery": rate(
            sum(r["period_match"] for r in raw[26:]), len(raw[26:])
        ),
        "decision": {
            "calibrated": False,
            "scientific_release": False,
            "phase12_requires_posterior": "blocked",
            "independent_work": "eligible" if all(checks.values()) else "blocked",
        },
    }


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = report(directory)
    (directory / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if not all(result["checks"].values()):
        raise SystemExit("Phase 11.3 invariant failure")
