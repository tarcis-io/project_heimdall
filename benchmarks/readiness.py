"""Create reusable null profiles, classify blind trials and summarize uncertainty."""

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import median
from typing import Any

from heimdall.core import CalibrationProfile, EmpiricalNull, Mission

from .detection_losses import classify
from .ranking_summary import interval

type Row = dict[str, Any]
GENERATOR = "phase-7.2-v1: equal exponential and 12h moving-block resampled exponential controls"


def procedure(row: Row) -> str:
    return json.dumps(
        row["spec"], sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def fit(rows: list[Row]) -> CalibrationProfile:
    controls = sorted(
        (r for r in rows if r["split"] == "calibration"), key=lambda r: r["seed"]
    )
    if (
        not controls
        or len({procedure(r) for r in controls}) != 1
        or len({r["mission"] for r in controls}) != 1
    ):
        raise ValueError("Expected one mission and one calibration procedure")
    counts = Counter(r["kind"] for r in controls)
    if (
        set(counts) != {"block", "correlated"}
        or counts["block"] != counts["correlated"]
    ):
        raise ValueError("Calibration requires a balanced control mixture")
    return CalibrationProfile(
        Mission(controls[0]["mission"]),
        procedure(controls[0]),
        GENERATOR,
        tuple(r["seed"] for r in controls),
        EmpiricalNull(tuple(r["maximum"] for r in controls)),
    )


def probability(row: Row, profile: CalibrationProfile) -> float:
    return profile.probability(
        row["maximum"],
        mission=Mission(row["mission"]),
        procedure=procedure(row),
        generator=GENERATOR,
        seed=row["seed"],
    )


def strata(row: Row) -> dict[str, str]:
    truth = row["truth"]
    # The two-day comparison is fixed in advance to avoid selecting the best proxy.
    obs = row["stages"][0]["observability"]
    snr = obs["duration_snr"]
    hours = truth["duration_hours"]
    count = obs["events"]
    return dict(
        overall="all",
        kind=row["kind"],
        significance="unavailable"
        if snr is None
        else ("<3", "3-5", "5-7", "7-10", "10-15", "15+")[
            bisect_right((3, 5, 7, 10, 15), snr)
        ],
        duration=("under4", "4-8", "8+")[bisect_right((4, 8), hours)],
        depth_ppm=str(round(truth["depth_percent"] * 10000)),
        events=("under2", "2", "3-4", "5-9", "10+")[bisect_right((2, 3, 5, 10), count)],
    )


def summarize(
    controls: list[Row], injections: list[Row], alpha: float
) -> tuple[CalibrationProfile, Row, list[Row]]:
    if any(r["split"] not in ("calibration", "validation") for r in controls):
        raise ValueError("Unknown control split")
    seeds = [r["seed"] for r in controls + injections]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Trial seeds overlap")
    profile = fit(controls)
    cutoff = profile.cutoff(alpha)
    held = [r for r in controls if r["split"] == "validation"]
    if (
        not held
        or not injections
        or len({tuple(sorted(r["budget"].items())) for r in injections}) != 1
    ):
        raise ValueError("Expected held-out controls and one injection budget")
    checks: dict[str, list[bool]] = defaultdict(list)
    for r in held:
        passed = probability(r, profile) <= alpha
        for key in ("all", r["kind"]):
            checks[key].append(passed)
    summaries: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    outcomes = []
    for row in injections:
        p = probability(row, profile)
        status = classify(row, p <= alpha)
        labels = strata(row)
        for name, group in labels.items():
            summaries[name][group].append(status == "recovered")
        outcomes.append(
            dict(
                seed=row["seed"],
                mission=row["mission"],
                outcome=status,
                probability=p,
                rank=row["rank"],
                selected=row["selected"],
                **labels,
            )
        )
    report = dict(
        mission=profile.mission,
        version=profile.version,
        controls=len(profile.seeds),
        alpha=alpha,
        cutoff_exclusive=cutoff,
        budget=injections[0]["budget"],
        held_out={k: interval(sum(v), len(v)) for k, v in checks.items()},
        completeness={
            k: {name: interval(sum(v), len(v)) for name, v in groups.items()}
            for k, groups in summaries.items()
        },
        losses=Counter(r["outcome"] for r in outcomes),
        handoff_matches=sum(r["selected"] for r in outcomes),
        median_control_s=median(r["seconds"] for r in controls),
        median_paired_s=median(r["seconds"] for r in injections),
    )
    return profile, report, outcomes


def read(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path: Path, rows: Iterable[Row]) -> None:
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("injections", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args()
    controls = read(args.controls)
    injections = read(args.injections)
    args.output.mkdir(exist_ok=True, parents=True)
    for mission in sorted({Mission(r["mission"]) for r in controls + injections}):
        profile, report, outcomes = summarize(
            [r for r in controls if r["mission"] == mission],
            [r for r in injections if r["mission"] == mission],
            args.alpha,
        )
        (args.output / f"{mission}.profile.json").write_text(profile.to_json() + "\n")
        (args.output / f"{mission}.report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        write(args.output / f"{mission}.outcomes.jsonl", outcomes)
        print(
            json.dumps(
                dict(
                    mission=mission,
                    losses=report["losses"],
                    held_out=report["held_out"]["all"],
                )
            )
        )


if __name__ == "__main__":
    main()
