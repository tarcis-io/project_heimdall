"""Separate phase-fold availability, accuracy and descriptive standard errors."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from .geometry_report import rate
from .posterior import Row
from .profile_trials import JOBS, PIN, PLAN
from .recovery import ROOT


def frozen() -> bool:
    return all(
        sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest
        for digest, name in (
            line.split() for line in (PIN / "baseline.sha256").read_text().splitlines()
        )
    )


def metrics(rows: list[Row], key: str) -> Row:
    measured = [r for r in rows if r[key] and r[key]["depth"] is not None]
    known = [r for r in measured if r["reference"] is not None]
    errors = [abs(r[key]["depth"] / r["reference"] - 1) for r in known]
    widths = [r for r in known if r[key]["sem"] is not None]
    hits = sum(
        abs(r[key]["depth"] - r["reference"]) <= 1.96 * r[key]["sem"] for r in widths
    )
    return dict(
        total=len(rows),
        measured=len(measured),
        truth_pairs=len(known),
        median_absolute_fractional_error=median(errors) if errors else None,
        median_sem_ppm=median(r[key]["sem"] for r in widths) if widths else None,
        nominal_95_hits=hits,
        nominal_95_total=len(widths),
        states=dict(
            Counter(r[key]["state"] if r[key] else "missing_fold" for r in rows)
        ),
    )


def assess(m: Row) -> Row:
    available = rate(m["measured"], m["total"])
    coverage = rate(m["nominal_95_hits"], m["nominal_95_total"])

    def gate(value: Row, bounds: list[float]) -> str:
        if value["total"] < PLAN["minimum_evaluation"]:
            return "inconclusive"
        a, b = value["wilson95"]
        lo, hi = bounds
        if a >= lo and b <= hi:
            return "pass"
        return "fail" if a > hi or b < lo else "inconclusive"

    return dict(
        availability=gate(available, [PLAN["availability_target"], 1.0]),
        error="inconclusive"
        if m["truth_pairs"] < PLAN["minimum_evaluation"]
        else "pass"
        if m["median_absolute_fractional_error"]
        <= PLAN["median_absolute_fractional_error_target"]
        else "fail",
        coverage=gate(coverage, PLAN["nominal_95_bounds"]),
        conditional_95=coverage,
        measured=available,
    )


def report(directory: Path) -> Row:
    rows = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    synthetic = [r for r in rows if r["kind"] == "synthetic"]
    dense = [r for r in synthetic if not r["sparse"]]
    mission = [r for r in rows if r["kind"] == "injections"]
    posterior = [r for r in rows if r["kind"] == "posterior"]
    archive = [r for r in rows if r["kind"] == "archive"]
    groups = dict(
        synthetic=synthetic,
        sparse=[r for r in synthetic if r["sparse"]],
        dense=dense,
        correlated=[r for r in dense if r["red"]],
        white=[r for r in dense if not r["red"]],
        **{
            g: [r for r in dense if r["group"] == g]
            for g in ("resolved", "grazing", "shallow")
        },
    )
    summaries = {
        name: {key: metrics(v, key) for key in ("primary", "refined")}
        for name, v in groups.items()
    }
    checks = dict(
        frozen=frozen(),
        complete=[(r["kind"], r["index"]) for r in rows] == JOBS,
        independent=all(r["invariant"] for r in rows),
        retained=all(r["retained"] for r in rows),
        withholding=all(
            p["withheld"] for r in rows for p in (r["primary"], r["refined"]) if p
        ),
        sparse=all(r["primary"]["depth"] is None for r in groups["sparse"]),
        inference={r["posterior"] for r in posterior} == {"experimental", "failed"},
        timing=all(r["comparisons"] == (2 if r["refined"] else 0) for r in rows),
        controls=archive[18]["group"] == "known_signal"
        and archive[17]["group"] == "unmodified"
        and sum(r["group"] == "binary" for r in archive) == 2,
    )
    return dict(
        version=PLAN["version"],
        checks=checks,
        synthetic=summaries,
        gates={name: assess(v["primary"]) for name, v in summaries.items()},
        archive=metrics(archive, "primary"),
        injections={
            name: {
                key: metrics([r for r in mission if name in ("all", r["name"])], key)
                for key in ("primary", "refined")
            }
            for name in ("all", "16 Cyg A", "pi Men")
        },
        posterior=dict(Counter(r["posterior"] for r in posterior)),
        timing=dict(Counter(r["timing"] for r in rows)),
        median_profile_ms=1000 * median(r["seconds"] for r in rows),
        release=False,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = report(folder)
    (folder / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if not all(result["checks"].values()):
        raise SystemExit("Phase 13 invariant failure")
