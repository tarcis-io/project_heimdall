"""Reproducible Phase 8.1 acceptance report from simulation and archive JSONL."""

import json
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

from .refinement_summary import matched, middle, summarize

type Row = dict[str, Any]


def transitions(quality: list[Row], stages: tuple[str, ...]) -> Row:
    result = {}
    for a, b in pairwise(stages):
        pairs = [(q[a], q[b]) for q in quality if q[a] and q[b]]
        result[f"{a}_to_{b}"] = dict(
            paired=len(pairs),
            deeper=sum(y["depth_ppm"] > x["depth_ppm"] for x, y in pairs),
            higher_snr=sum(y["snr"] > x["snr"] for x, y in pairs),
            event_count_changed=sum(x["events"] != y["events"] for x, y in pairs),
            median_change_ppm=middle(y["depth_ppm"] - x["depth_ppm"] for x, y in pairs),
            median_snr_change=middle(y["snr"] - x["snr"] for x, y in pairs),
        )
    return result


def diagnostics(group: list[Row]) -> Row:
    primary = [c for r in group for c in r["candidates"][:1]]
    quality = [c["quality"] for c in primary]
    failed = [
        w
        for c in primary
        if c["status"] == "insufficient_support"
        for w in c["quality"]["support"]
    ]
    return dict(
        trials=len(group),
        primary=len(primary),
        fallback=sum(c["fallback"] for c in primary),
        reliability=Counter(q["reliability"] for q in quality),
        reasons=Counter(reason for q in quality for reason in q["reasons"]),
        stability=Counter(q["stability"] for q in quality),
        validation=Counter(q["validation"] for q in quality),
        failed_windows=Counter(w["classification"] for w in failed),
        additional_windows_with_expansion=sum(
            w["expanded_usable"] and w["classification"] not in ("full", "limited")
            for w in failed
        ),
        transitions=transitions(quality, ("blind", "fixed", "once", "iterative")),
    )


def acceptance(rows: list[Row], archive: list[Row]) -> Row:
    baseline = summarize(rows)
    if any(
        (r["config"], r["settings"]) != (rows[0]["config"], rows[0]["settings"])
        for r in archive
    ) or len({r["target"] for r in archive}) != len(archive):
        raise ValueError(
            "Expected unique targets and matching refinement configuration"
        )
    result: Row = dict(config=rows[0]["config"], settings=rows[0]["settings"])
    for mission, cohorts in baseline.items():
        result[mission] = {}
        for kind, summary in cohorts.items():
            group = [r for r in rows if r["mission"] == mission and r["kind"] == kind]
            report = diagnostics(group)
            result[mission][kind] = report
            report["deeper"] = summary["deeper"]
            report["higher_snr"] = summary["higher_snr"]
            if kind == "null":
                continue
            primary = [c for r in group for c in r["candidates"][:1]]
            report.update(
                before=summary["before"]["top_one"],
                after=summary["after"]["top_one"],
                preferred=sum(matched(c, "preferred") for c in primary),
                paired=summary["paired"],
                lost_timing=summary["lost_timing"],
                lost_preferred=sum(
                    matched(c, "before") and not matched(c, "preferred")
                    for c in primary
                ),
                preferred_selected=sum(
                    any(matched(c, "preferred") for c in r["candidates"]) for r in group
                ),
            )
            errors = [
                (
                    abs(
                        c["quality"]["iterative"]["depth_ppm"]
                        - 1e4 * r["truth"]["depth_percent"]
                    ),
                    c["quality"]["uncertainty"],
                )
                for r in group
                for c in r["candidates"][:1]
                if matched(c, "before") and c["fit"]
            ]
            report["depth_coverage"] = {
                key: {str(n): sum(e <= n * u[key] for e, u in errors) for n in (1, 2)}
                for key in ("measurement_ppm", "combined_ppm")
            }
            for control in ("shift", "period", "harmonic"):
                q = [
                    c["quality"]
                    for r in group
                    for c in r["controls"]
                    if c["kind"] == control
                ]
                report[control] = dict(
                    **summary[control],
                    validation=Counter(i["validation"] for i in q),
                    transitions=transitions(q, ("fixed", "once", "iterative")),
                )
    catalog = {}
    for r in archive:
        c = r["candidates"][0]
        q = c["quality"]
        catalog[r["target"]] = dict(
            reference=r["truth"]["name"] if r["truth"] else None,
            before=matched(c, "before"),
            after=matched(c, "after"),
            preferred=matched(c, "preferred"),
            stability=q["stability"],
            validation=q["validation"],
            reliability=q["reliability"],
            reasons=q["reasons"],
        )
    result["catalog"] = catalog
    all_candidates = [c for r in rows + archive for c in r["candidates"]]
    expected = {
        (mission, kind, base + offset + i)
        for mission, base in (("TESS", 1200000), ("Kepler", 2200000))
        for kind, offset, n in (("injection", 0, 120), ("null", 100000, 60))
        for i in range(n)
    }
    result["checks"] = dict(
        complete_cohorts={(r["mission"], r["kind"], r["seed"]) for r in rows}
        == expected,
        preserved_supported=all(
            result.get(m, {}).get("injection", {}).get("paired") == count
            and result[m]["injection"]["lost_timing"] == 0
            for m, count in (("Kepler", 58), ("TESS", 51))
        ),
        preferred_retains_matches=all(
            matched(c, "preferred") for c in all_candidates if matched(c, "before")
        ),
        catalog_retained=sum(c["after"] and c["preferred"] for c in catalog.values())
        == 10,
        failures_fall_back=all(c["fallback"] for c in all_candidates if not c["fit"]),
    )
    return result


if __name__ == "__main__":
    trials, products = (
        [json.loads(line) for line in Path(name).read_text().splitlines()]
        for name in sys.argv[1:]
    )
    report = acceptance(trials, products)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(report["checks"].values()):
        raise SystemExit("Phase 8.1 acceptance failed. Inspect the saved report.")
