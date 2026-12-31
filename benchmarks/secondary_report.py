"""Empirical maximum calibration, held-out coverage and Phase 9.1 acceptance."""

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from heimdall.core import (
    CalibrationDomain,
    EmpiricalNull,
    ErrorModel,
    ScanKind,
    VettingCalibrationProfile,
    VettingConfig,
)
from heimdall.engine import calibrate_depth, interval_coverage

from .ranking import fixture
from .secondary_controls import CONFIG

type Row = dict[str, Any]
ALPHAS = (0.01, 0.05, 0.10)


def coverage(flags: list[bool]) -> Row | None:
    return asdict(interval_coverage(sum(flags), len(flags))) if flags else None


def domain(mission: str, kind: ScanKind, model: ErrorModel) -> CalibrationDomain:
    raw = fixture(mission)
    return CalibrationDomain(
        mission,
        raw.cadence_seconds,
        f"simulated:{raw.target.catalog_id}:Q/S{raw.sector_or_quarter}:correlated+block:7.2-two-width:8.1-default:masked-MAD-v1",
        CONFIG,
        kind,
        model,
        template=(raw.target.catalog_id, raw.sector_or_quarter),
    )


def load_profile(record: Row) -> VettingCalibrationProfile:
    fields = dict(record["domain"])
    if fields.get("template"):
        fields["template"] = tuple(fields["template"])
    fields["kind"] = ScanKind(fields["kind"])
    fields["estimator"] = ErrorModel(fields["estimator"])
    fields["settings"] = VettingConfig(**fields["settings"])
    return VettingCalibrationProfile(
        CalibrationDomain(**fields), EmpiricalNull(tuple(record["null"]["maxima"]))
    )


def validation_rates(values: list[tuple[Row, float | None]]) -> Row:
    valid = [p for _, p in values if p is not None]
    return dict(
        total=len(values),
        inconclusive=len(values) - len(valid),
        all_trials={
            str(a): coverage([p is not None and p <= a for _, p in values])
            for a in ALPHAS
        },
        measurable={str(a): coverage([p <= a for p in valid]) for a in ALPHAS},
    )


def secondary(mission: str, rows: list[Row]) -> tuple[Row, Row]:
    training = [r for r in rows if r["split"] == "training"]
    validation = [r for r in rows if r["split"] == "validation"]
    profiles = {}
    scans = {}
    for kind in ScanKind:
        for model in ErrorModel:
            key = f"{kind}/{model}"
            specification = domain(mission, kind, model)

            # Keep every control, including unmeasurable maxima at zero.
            def score(r: Row, label: str = key) -> float:
                return (
                    float(r["maxima"].get(label, 0))
                    if r["primary"] >= CONFIG.min_per_group
                    else 0.0
                )

            profile = VettingCalibrationProfile(
                specification, EmpiricalNull(tuple(score(r) for r in training))
            )
            profiles[key] = asdict(profile)
            pairs = [
                (
                    r,
                    profile.evaluate(
                        specification, score(r), r["primary"] >= CONFIG.min_per_group
                    ).probability,
                )
                for r in validation
            ]
            result = validation_rates(pairs)
            result["raw_three_errors"] = sum(
                r["maxima"].get(key, 0) >= 3 for r in validation
            )
            if kind in (ScanKind.FREE, ScanKind.TARGETED):
                result["noise"] = {
                    n: validation_rates([(r, p) for r, p in pairs if r["noise"] == n])
                    for n in ("block", "correlated")
                }
            if kind == ScanKind.FREE:
                result["support"] = {
                    str(n): validation_rates(
                        [
                            (r, p)
                            for r, p in pairs
                            if min(r["support"].get(model, 0), 6) == n
                        ]
                    )
                    for n in (0, 2, 3, 4, 5, 6)
                }
            result["outside_nominal_95"] = [
                a
                for a in ALPHAS
                if (bounds := result["all_trials"][str(a)])
                and not bounds["lower"] <= a <= bounds["upper"]
            ]
            scans[key] = result
    return dict(
        training=len(training),
        validation=len(validation),
        insufficient_primaries=sum(r["primary"] < 2 for r in validation),
        paired_signs={
            model.value: dict(
                both_three_errors=sum(
                    r["maxima"].get(f"unrestricted/{model}", 0) >= 3
                    and r["maxima"].get(f"inverted/{model}", 0) >= 3
                    for r in validation
                ),
                inverted_after_mask=sum(
                    r["maxima"].get(f"secondary_excluded/{model}", 0) >= 3
                    for r in validation
                ),
            )
            for model in ErrorModel
        },
        scans=scans,
    ), profiles


def depths(mission: str, rows: list[Row]) -> Row:
    train = [r for r in rows if r["split"] == "training"]
    val = [r for r in rows if r["split"] == "validation"]
    valid = [r for r in val if "error" in r]
    label = (
        domain(mission, ScanKind.FREE, ErrorModel.EVENT).procedure
        + ":supported-initial-match:iterative"
    )
    profile = calibrate_depth(
        label, tuple(r["error"] / r["sigma"] for r in train if "error" in r)
    )

    def metrics(group: list[Row]) -> Row:
        errors = [abs(r["error"]) for r in group]
        return dict(
            n=len(group),
            median_half_width_ppm=[
                median(r["sigma"] * k for r in group) for k in profile.factors
            ]
            if group
            else [],
            bias_ppm=median(r["error"] for r in group) if group else None,
            coverage={
                str(q): coverage(
                    [e <= r["sigma"] * k for e, r in zip(errors, group, strict=True)]
                )
                for q, k in zip((68, 90, 95), profile.factors, strict=False)
            },
            combined=coverage(
                [e <= r["sigma"] for e, r in zip(errors, group, strict=True)]
            ),
        )

    estimates = metrics(valid)
    return dict(
        outside_nominal_95=[
            level
            for level, bounds in estimates["coverage"].items()
            if bounds and not bounds["lower"] <= int(level) / 100 <= bounds["upper"]
        ],
        profile=asdict(profile),
        training=len(train),
        validation=len(val),
        overall=estimates,
        noise={
            n: metrics([r for r in valid if r["noise"] == n])
            for n in ("block", "correlated")
        },
        reliability={
            k: metrics([r for r in valid if r["rating"] == k])
            for k in sorted({r["rating"] for r in valid})
        },
        support={
            str(n): metrics([r for r in valid if min(r["events"], 6) == n])
            for n in range(7)
        },
    )


def challenge(rows: list[Row]) -> Row:
    output = {}
    for kind in ("binary", "alias", "planet"):
        group = [r for r in rows if r["kind"] == kind]

        def describe(
            data: list[Row], keys: tuple[str, ...] = tuple(group[0]["maxima"])
        ) -> Row:
            return dict(
                trials=len(data),
                primary_insufficient=sum(r["primary"] < 2 for r in data),
                phase_matches=sum(r["phase_match"] for r in data),
                raw_counts={
                    key: sum(r["maxima"][key] >= 3 for r in data) for key in keys
                },
            )

        output[kind] = dict(
            all=describe(group),
            shallow=describe([r for r in group if r["ratio"] * r["depth"] <= 0.001]),
            displaced=describe([r for r in group if r["phase"] != 0.5]),
        )
    return output


def resampling(rows: list[Row]) -> Row:
    output = {}
    for model in ("half", "duration", "correlation"):
        for n in (128, 256, 512):
            runs = [
                run
                for r in rows
                for run in r["runs"]
                if run["model"] == model and run["draws"] == n
            ]
            usable = [run for run in runs if "sigma" in run]
            pairs = [
                (run, ref)
                for r in rows
                for run in r["runs"]
                if run["model"] == model and run["draws"] == n and "sigma" in run
                for ref in r["runs"]
                if ref["model"] == model and ref["draws"] == 512 and "sigma" in ref
            ]
            output[f"{model}/{n}"] = dict(
                median_change_vs_512_ppm=median(
                    abs(run["sigma"] - ref["sigma"]) for run, ref in pairs
                )
                if pairs
                else None,
                trials=len(runs),
                usable=len(usable),
                failed_draws=sum(n - r["fits"] for r in runs),
                within_sigma=coverage([r["within"] for r in usable]),
                percentile95=coverage([r["percentile"] for r in usable]),
                median_sigma_ppm=median(r["sigma"] for r in usable) if usable else None,
                median_width_ppm=median(r["width"] for r in usable) if usable else None,
                median_512_seconds=median(r["seconds"] for r in runs) if runs else None,
            )
    return output


def assemble(
    population: list[Row], null: list[Row], injections: list[Row], boot: list[Row]
) -> tuple[Row, Row]:
    if len({r["seed"] for r in population}) != len(population):
        raise ValueError("Overlapping calibration or validation seeds")
    expected = Counter(
        (r["mission"], r["split"], r["seed"]) for r in population if r["kind"] == "null"
    )
    if expected != Counter((r["mission"], r["split"], r["seed"]) for r in null):
        raise ValueError("Missing or duplicated null trials")
    report: Row = {}
    profiles: Row = {}
    for m in ("Kepler", "TESS"):
        result, profiles[m] = secondary(m, [r for r in null if r["mission"] == m])
        report[m] = dict(
            secondary=result,
            depth=depths(
                m, [r for r in population if r["mission"] == m and r["kind"] == "depth"]
            ),
            signals=challenge([r for r in injections if r["mission"] == m]),
            bootstrap=resampling([r for r in boot if r["mission"] == m]),
        )
    report["procedure"] = dict(
        version="9.1.0",
        numpy=np.__version__,
        settings=asdict(CONFIG),
        selection="first-ranked-preferred",
        null_mixture="equal correlated and block",
        primary_mask_radius=0.75,
        wide_radius=1.25,
        prior_df=4,
        phase_offsets=[-1, 0, 1],
        levels=[0.68, 0.90, 0.95],
        alpha=ALPHAS,
    )
    return report, profiles


def acceptance(report: Row, baseline: Row, retention: Row, archive: list[Row]) -> Row:
    checks = dict(
        baseline_controls=all(baseline["checks"].values()),
        prior_timing=all(retention["checks"].values()),
        independent_binaries=len(archive) == 3
        and archive[0]["winners"]["targeted"]["signal"]["phase"] == 0.5
        and archive[1]["support"] == "inconclusive"
        and archive[2]["winners"]["targeted"]["signal"]["phase"] == 0.5,
    )
    for mission in ("Kepler", "TESS"):
        data = report[mission]
        checks[mission] = (
            data["secondary"]["training"] == 1000
            and data["secondary"]["validation"] == 500
            and data["depth"]["training"] == data["depth"]["validation"] == 500
            and data["depth"]["profile"]["state"] == "experimental"
            and all(value["all"]["trials"] == 200 for value in data["signals"].values())
            and all(value["trials"] == 62 for value in data["bootstrap"].values())
        )
    return checks


if __name__ == "__main__":
    root = Path(sys.argv[1])

    def read(name: str) -> list[Row]:
        return [
            json.loads(line)
            for line in (root / f"{name}.jsonl").read_text().splitlines()
        ]

    report, profiles = assemble(
        read("population"), read("null"), read("injections"), read("bootstrap")
    )
    report["checks"] = acceptance(
        report,
        *(
            json.loads((root / f"{n}.json").read_text())
            for n in ("vetting", "retention", "archive")
        ),
    )
    for name, artifact in (("report", report), ("profiles", profiles)):
        (root / f"{name}.json").write_text(
            json.dumps(artifact, indent=2, allow_nan=False) + "\n"
        )
    if not all(report["checks"].values()):
        raise SystemExit("Incomplete calibration cohorts or failed regression checks")
