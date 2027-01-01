"""Separate pipeline integrity checks, sampling diagnostics and scientific gates."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from .geometry_report import rate
from .posterior_controls import DIFFICULT, GRAZING, RESOLVED
from .recovery import ROOT

type Row = dict[str, Any]
NAMES = ("period_days", "epoch_bjd_tdb", "radius_ratio", "impact", "scaled_axis")
LEVELS = (0.68, 0.90, 0.95)


def read(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def intervals(rows: list[Row]) -> Row:
    """Coverage is conditional on eligibility. Always give the full denominator."""
    output: Row = {}
    for j, name in enumerate(NAMES):
        output[name] = {}
        for i, level in enumerate(LEVELS):
            values = [
                (r["truth"][j], *r["limits"][j][i][:2])
                for r in rows
                if r["truth"] and r["status"] == "converged" and r["limits"][j][i][2]
            ]
            output[name][str(level)] = dict(
                **rate(sum(lo <= truth <= hi for truth, lo, hi in values), len(values)),
                availability=len(values) / len(rows),
                median_width=median(hi - lo for _, lo, hi in values)
                if values
                else None,
            )
    return output


def cohort(rows: list[Row]) -> Row:
    good = [r for r in rows if r["status"] == "converged"]
    known = [r for r in good if r["truth"]]
    return dict(
        total=len(rows),
        convergence=rate(len(good), len(rows)),
        status=Counter(r["status"] for r in rows),
        proposals=sum(
            (r["draws"] + r["warmup"]) * r["chains"] for r in rows if "limits" in r
        ),
        median_radius_error=median(
            abs(r["median"][2] / r["truth"][2] - 1) for r in known
        )
        if known
        else None,
        median_impact_error=median(abs(r["median"][3] - r["truth"][3]) for r in known)
        if known
        else None,
        mode_disagreement=sum(r.get("disagreement", False) for r in rows),
    )


def report(directory: Path) -> Row:
    trials, archive, sbc, controls, grazing = [
        read(directory / (name + ".jsonl"))
        for name in ("trials", "archive", "sbc", "controls", "grazing")
    ]
    replay = trials[:96]
    phase10 = json.loads((ROOT / "v10/injections.json").read_text())["trials"]
    phase101 = read(ROOT / "v10_1/replay.jsonl")
    retention = json.loads((ROOT / "v9_1/retention.json").read_text())
    resolved = controls[: len(RESOLVED)]
    difficult = controls[len(RESOLVED)]
    risk = grazing + [difficult]
    long = trials[128:]
    fixed = resolved + risk + long
    groups = dict(
        replay=replay,
        population=trials[96:120],
        mismatch=trials[120:128],
        long_replay=long,
        resolved=resolved,
        grazing=risk,
        prior_predictive=sbc,
        archive=archive[:10],
        blind=archive[10:],
        long_archive=controls[-2:],
    )
    stats = {k: cohort(v) for k, v in groups.items()}
    all_rows = trials + archive + sbc + controls + grazing
    invalid = sum(
        not (r["status"] == "converged" and lo < hi)
        for r in all_rows
        for bands in r.get("limits", [])
        for lo, hi, eligible in bands
        if eligible
    )
    checks = dict(
        paired=len(trials) == 136
        and len(replay) == len(phase10) == len(phase101) == 96
        and all(
            x["seed"] == y["seed"] == z["seed"]
            and x["truth"] == y["truth"] == list(z["truth"].values())
            for x, y, z in zip(replay, phase101, phase10, strict=True)
        ),
        controls=[r["seed"] for r in controls[:-2]]
        == [10100000 + i for i in (*RESOLVED, DIFFICULT)]
        and [r["seed"] for r in grazing] == [10100000 + i for i in GRAZING],
        archive=len(archive) == 18 and all(r["preserved"] for r in archive[10:]),
        upstream=all(retention["checks"].values()),
        prior_predictive=len(sbc) == 24 and all("rank" in r for r in sbc),
        eligible_intervals=not invalid,
        diagnostics=all(
            r["max_rhat"] <= 1.01
            and min(r["min_bulk"], r["min_tail"]) >= 400
            and not r["disagreement"]
            for r in all_rows
            if r["status"] == "converged"
        ),
    )
    # Define risk before looking at posterior truth. Report converged-only
    # detection alongside the unconditional rate, never accepting failed chains.
    valid = [r for r in risk if r["status"] == "converged"]
    recognized = sum(r["grazing"] >= 0.05 for r in valid)
    false = sum(r["status"] != "converged" or r["grazing"] >= 0.05 for r in resolved)
    non_grazing = cohort(resolved + long)
    targets = dict(
        resolved_convergence=stats["resolved"]["convergence"]["rate"] >= 0.95,
        resolved_radius=(
            stats["resolved"]["median_radius_error"]
            if stats["resolved"]["median_radius_error"] is not None
            else 1
        )
        <= 0.03,
        resolved_impact=(
            stats["resolved"]["median_impact_error"]
            if stats["resolved"]["median_impact_error"] is not None
            else 1
        )
        <= 0.1,
        non_grazing_radius=(
            non_grazing["median_radius_error"]
            if non_grazing["median_radius_error"] is not None
            else 1
        )
        <= 0.05,
        conditional_grazing=bool(valid) and recognized >= 0.95 * len(valid),
        false_unresolved=false <= 0.1 * len(resolved),
    )
    coverage = intervals(fixed)
    for level, low, high in (
        (0.68, 0.60, 0.76),
        (0.90, 0.85, 0.95),
        (0.95, 0.91, 0.99),
    ):
        targets[f"coverage_{level}"] = all(
            m[str(level)]["rate"] is not None and low <= m[str(level)]["rate"] <= high
            for m in coverage.values()
        )
    return dict(
        checks=checks,
        experimental_targets=targets,
        summary=stats,
        previous_converged=[
            sum(r["status"] == "converged" for r in rows)
            for rows in (phase10, phase101)
        ],
        conditional_grazing=rate(recognized, len(valid)),
        end_to_end_grazing=rate(recognized, len(risk)),
        false_unresolved=rate(false, len(resolved)),
        invalid_eligible=invalid,
        difficult_seed=difficult["seed"],
        difficult_grazing=difficult.get("grazing"),
        fixed_coverage=coverage,
        prior_predictive_coverage=intervals(sbc),
        ranks={
            name: [sum(r["rank"][j] == i for r in sbc) for i in range(5)]
            for j, name in enumerate(NAMES)
        },
        calibration="uncalibrated",
    )


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    results = report(destination)
    (destination / "report.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    if not all(results["checks"].values()):
        raise SystemExit("Posterior integrity regression")
