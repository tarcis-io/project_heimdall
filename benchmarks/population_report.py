"""Separate screen diagnostics from scientific evidence on held-out trials."""

import json
import sys
from pathlib import Path
from statistics import median

from .geometry_report import rate
from .population_validation import DIFFICULT, EXTENDED, LEVELS, SELECTED
from .posterior import Row
from .recovery import ROOT

PARAMETERS = ("period", "epoch", "radius", "impact", "axis")


def gate(score: Row, low: float, high: float = 1.0) -> Row:
    interval = score["wilson95"]
    state = "inconclusive"
    if interval and score["total"] >= 50:
        left, right = interval
        if right < low or left > high:
            state = "fail"
        elif left >= low and right <= high:
            state = "pass"
    return dict(measured=score, target=[low, high], status=state)


def explored(row: Row) -> bool:
    return bool(row["quality"]["exploration"])


def summary(rows: list[Row]) -> Row:
    usable = [r for r in rows if explored(r)]
    known = [r for r in usable if "truth" in r]
    raw = [r for r in rows if "ess" in r]
    return dict(
        n=len(rows),
        numerical=rate(sum(r["quality"]["numerical"] for r in rows), len(rows)),
        exploration=rate(len(usable), len(rows)),
        abstentions=len(rows) - len(usable),
        median_bulk_ess=median(r["ess"] for r in raw) if raw else None,
        median_proposals_per_ess=median(r["proposals_per_ess"] for r in raw)
        if raw
        else None,
        relative_radius_error=median(r["relative_k"] for r in known) if known else None,
        impact_error=median(abs(r["bias"][3]) for r in known) if known else None,
        prior_comparisons=sum(bool(r["shifts"]) for r in rows),
        prior_assessed=sum(r["quality"]["prior_stable"] is not None for r in rows),
        predictive_passes=sum(r["quality"]["predictive"] is True for r in usable),
    )


def calibration(rows: list[Row]) -> Row:
    valid = [r for r in rows if explored(r) and "intervals" in r]
    output: Row = {}
    for j, name in enumerate(PARAMETERS):
        informative = [r for r in valid if r["informative"][j]]
        levels: Row = {}
        for i, level in enumerate(LEVELS):
            widths = [r["intervals"][i][1][j] for r in valid]
            levels[str(level)] = dict(
                conditional=rate(
                    sum(r["intervals"][i][0][j] for r in valid), len(valid)
                ),
                informative=rate(
                    sum(r["intervals"][i][0][j] for r in informative), len(informative)
                ),
                median_width=median(widths) if widths else None,
            )
        output[name] = dict(
            coverage=levels,
            availability=rate(len(informative), len(rows)),
            median_bias=median(r["bias"][j] for r in valid) if valid else None,
        )
        # Rectangular prior widths are known analytically for SBC.
        if valid and valid[0]["group"] == "sbc":
            width = (0.002, 0.008, 0.03, 0.30, 2.0)[j]
            output[name]["contraction_95"] = 1 - levels["0.95"]["median_width"] / (
                0.95 * width
            )
    return output


def ranks(rows: list[Row], chains: int) -> Row:
    return {
        name: [
            sum(r["rank"][j] == k for r in rows if "rank" in r)
            for k in range(chains + 1)
        ]
        for j, name in enumerate(PARAMETERS)
    }


def report(directory: Path) -> Row:
    screen, long, extended = [
        [
            json.loads(line)
            for line in (directory / f"{stage}.jsonl").read_text().splitlines()
        ]
        for stage in ("screen", "long", "extended")
    ]
    latest = {r["index"]: r for r in screen + long + extended}
    held = [r for r in latest.values() if r["split"] == "validation"]
    fixed = [r for r in held if 250 <= r["index"] < 750]
    sbc = [r for r in held if r["index"] < 250]
    # The 96-draw screen has at most 192 independent samples. It
    # cannot qualify for ESS >= 400 and must not decide scientific gates.
    assessed = [r for r in fixed if r["draws"] > 96]
    resolved = [r for r in assessed if r["group"] == "resolved"]
    full = [r for r in assessed if sum(r["truth"][2:4]) < 1]
    grazing = [r for r in assessed if sum(r["truth"][2:4]) >= 1]
    risk = [r for r in grazing if explored(r)]
    hits = sum(r["mixing"]["grazing_mass"] >= 0.05 for r in risk)
    groups = dict(
        resolved=resolved,
        non_grazing=full,
        grazing=grazing,
        boundary=[r for r in fixed if r["group"] == "boundary"],
        mismatch=[r for r in fixed if 450 <= r["index"] < 550],
        matched_ma4=[r for r in fixed if 550 <= r["index"] < 650],
        sensitivity=[r for r in fixed if r["index"] >= 650],
        sbc=sbc,
        fixed=fixed,
        longer_fixed=assessed,
        screened_only=[r for r in fixed if r["draws"] == 96],
        archive=screen[756:767] + screen[775:],
        blind=screen[767:775],
        difficult=screen[750:756],
    )
    groups_summary = {name: summary(rows) for name, rows in groups.items()}
    coverage = {
        name: calibration(groups[name])
        for name in ("sbc", "fixed", "grazing", "non_grazing")
    }
    gates = {
        name: gate(groups_summary[name]["numerical"], target)
        for name, target in (("resolved", 0.95), ("non_grazing", 0.9), ("grazing", 0.8))
    }
    gates["conditional_grazing_risk"] = gate(rate(hits, len(risk)), 0.95)
    gates["end_to_end_grazing_risk"] = gate(rate(hits, len(grazing)), 0.8)
    gates["false_unresolved"] = gate(
        rate(sum(not explored(r) for r in resolved), len(resolved)), 0, 0.1
    )
    for name, field, limit in (
        ("resolved", "relative_radius_error", 0.03),
        ("non_grazing", "relative_radius_error", 0.05),
        ("non_grazing", "impact_error", 0.1),
    ):
        value = groups_summary[name][field]
        count = sum(explored(r) for r in groups[name])
        gates[f"{name}_{field}"] = dict(
            target=limit,
            measured=value,
            n=count,
            status="inconclusive"
            if count < 50
            else "pass"
            if value <= limit
            else "fail",
        )
    for group, stats in coverage.items():
        for param in ("radius", "impact", "axis"):
            for level, lo, hi in (
                ("0.68", 0.6, 0.76),
                ("0.9", 0.85, 0.95),
                ("0.95", 0.91, 0.99),
            ):
                gates[f"{group}_{param}_{level}"] = gate(
                    stats[param]["coverage"][level]["informative"], lo, hi
                )
    all_rows = screen + long + extended
    checks = dict(
        screen=[r["index"] for r in screen] == list(range(776)),
        long=[r["index"] for r in long] == list(SELECTED),
        extended=[r["index"] for r in extended] == list(EXTENDED),
        difficult=[r["name"] for r in screen[750:756]]
        == [str(10100000 + i) for i in DIFFICULT],
        preserved=all(r["preserved"] for r in all_rows),
        upstream=(directory / "retention.json").read_bytes()
        == (ROOT / "v9_1/retention.json").read_bytes(),
        support=all(
            (
                r["reason"] == "insufficient_support"
                if r["index"] == 765
                else r["reason"] is None
            )
            for r in all_rows
        ),
        no_invalid_eligible=not any(r.get("eligible") for r in all_rows),
        no_failed_promoted=not any(
            explored(r) and (r["reason"] or not r["quality"]["numerical"])
            for r in all_rows
        ),
        no_unresolved_mass=all(
            explored(r) or r["mixing"] is None or r["mixing"]["grazing_mass"] is None
            for r in all_rows
        ),
        paired=all(
            r.get("truth") == screen[r["index"]].get("truth") for r in long + extended
        ),
        disjoint=len({r["seed"] for r in screen}) == len(screen),
    )
    return dict(
        version="11.1",
        calibration="uncalibrated",
        populations=dict(
            sbc=250,
            fixed=500,
            validation_sbc=len(sbc),
            validation_fixed=len(fixed),
            grazing=sum(r["group"] == "grazing" for r in screen),
            boundary=sum(r["group"] == "boundary" for r in screen),
            mismatch=100,
            sensitivity=100,
        ),
        controls=[
            dict(
                name=r["name"],
                group=r["group"],
                reason=r["reason"],
                explored=explored(r),
                mixing=r["mixing"],
            )
            for r in screen[750:]
        ],
        checks=checks,
        stages=dict(
            screen=summary(screen), long=summary(long), extended=summary(extended)
        ),
        validation=groups_summary,
        coverage=coverage,
        ranks=dict(
            screen_diagnostic=ranks(screen[:250], 2),
            validated=ranks([r for r in sbc if explored(r)], 3),
        ),
        gates=gates,
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = report(directory)
    (directory / "report.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    if not all(result["checks"].values()):
        raise SystemExit("Regression check failed")
