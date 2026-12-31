"""Paired errors and reinforcement diagnostics for Phase 8 JSON lines."""

import json
import sys
from collections import Counter
from collections.abc import Iterable
from statistics import median
from typing import Any

type Row = dict[str, Any]


def middle(values: Iterable[float]) -> float | None:
    sample = list(values)
    return median(sample) if sample else None


def matched(c: Row, stage: str) -> bool:
    return (c[stage] or {}).get("status") == "recovered"


def cohort(rows: list[Row]) -> Row:
    primary = [r["candidates"][0] for r in rows if r["candidates"]]
    available = [c for c in primary if c["fit"]]
    summary: Row = dict(
        trials=len(rows),
        primary=len(primary),
        fits=len(available),
        statuses=Counter(c["status"] for c in primary),
        median_seconds=middle(r["seconds"] for r in rows),
        deeper=sum(c["delta_ppm"] > 0 for c in available),
        higher_snr=sum(c["fit"]["snr"] > c["initial"]["snr"] for c in available),
        median_change_ppm=middle(c["delta_ppm"] for c in available),
        median_mask_span_ppm=middle(
            c["mask_span"] for c in available if c["mask_span"] is not None
        ),
        median_baseline_span_ppm=middle(
            c["baseline_span"] for c in available if c["baseline_span"] is not None
        ),
    )
    if rows[0]["kind"] == "null":
        return summary
    paired = [
        (r["truth"], c)
        for r in rows
        for c in r["candidates"][:1]
        if matched(c, "before") and c["fit"]
    ]
    summary["paired"] = len(paired)
    for stage, box in (("before", "initial"), ("after", "fit")):
        summary[stage] = dict(
            top_one=sum(matched(c, stage) for c in primary),
            selected=sum(any(matched(c, stage) for c in r["candidates"]) for r in rows),
            median_abs_depth_error_ppm=middle(
                abs(
                    t["depth_percent"] * 1e4
                    - c[box]["candidate"]["fractional_depth"] * 1e6
                )
                for t, c in paired
            ),
            median_abs_duration_error_minutes=middle(
                abs(t["duration_hours"] - c[box]["duration_hours"]) * 60
                for t, c in paired
            ),
            median_relative_period_error=middle(
                c[stage]["relative_error"] for _, c in paired
            ),
            median_epoch_error_minutes=middle(
                c[stage]["epoch_error_hours"] * 60 for _, c in paired
            ),
        )
    summary["depth_improved"] = sum(
        abs(c["fit"]["candidate"]["fractional_depth"] - t["depth_percent"] / 100)
        < abs(c["initial"]["candidate"]["fractional_depth"] - t["depth_percent"] / 100)
        for t, c in paired
    )
    summary["lost_timing"] = sum(not matched(c, "after") for _, c in paired)
    for kind in ("shift", "period", "harmonic"):
        tests = [c for r in rows for c in r["controls"] if c["kind"] == kind]
        fits = [c for c in tests if c["after"] is not None]
        summary[kind] = dict(
            tested=len(tests),
            positive=len(fits),
            deeper=sum(c["after"] > c["before"] for c in fits),
            snr_at_least_8=sum(c["snr"] >= 8 for c in fits),
        )
    return summary


def summarize(rows: list[Row]) -> Row:
    if (
        not rows
        or len(set(r["seed"] for r in rows)) != len(rows)
        or any(
            (r["settings"], r["config"]) != (rows[0]["settings"], rows[0]["config"])
            for r in rows
        )
    ):
        raise ValueError("Expected a single refinement procedure and distinct seeds")
    return {
        mission: {
            kind: cohort(group)
            for kind in ("injection", "null")
            if (
                group := [
                    r for r in rows if r["mission"] == mission and r["kind"] == kind
                ]
            )
        }
        for mission in sorted({r["mission"] for r in rows})
    }


if __name__ == "__main__":
    print(
        json.dumps(
            summarize([json.loads(line) for line in sys.stdin]),
            indent=2,
            allow_nan=False,
        )
    )
