"""Audit execution, paired baseline compatibility and conditional estimates."""

import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from heimdall.core import ScienceState, canonical, digest
from heimdall.engine import describe_observations, preprocess

from .posterior import Row
from .recovery import ROOT
from .review_report import rate
from .science_inputs import CASES, PIN, PLAN, sample
from .science_trials import CFG


def validate(rows: list[Row]) -> None:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        checksum, name = line.split()
        if sha256((ROOT.parent / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Baseline changed at {name}")
    if [r["case"] for r in rows] != list(CASES):
        raise ValueError("Missing or reordered run")
    for r in rows:
        indices = r["matches"]
        if (
            indices != sorted(set(indices))
            or len(indices) > len(r["candidates"])
            or not set(indices) <= set(range(r["references"]))
            or sorted(e["reference"] for e in r["errors"]) != indices
        ):
            raise ValueError("Inconsistent matching")
        if (
            r["config"] != CFG.fingerprint
            or r["state"] not in tuple(ScienceState)
            or not all(isfinite(r[k]) and r[k] >= 0 for k in ("elapsed", "peak_mib"))
            or (r["repeat"] is not None) != (r["case"] in PLAN["repeat"])
        ):
            raise ValueError("Incompatible science run")


def observable(group: list[Row]) -> Row:
    """Independent scoring cut. The search never receives the reference windows."""
    lost = Counter[str]()
    count = hits = 0
    for row in group:
        case = sample(row["case"])
        inputs = json.loads(describe_observations(case.products))
        expected = row["inputs"]
        if row["case"].startswith(("noise-", "injection-")):
            # Different math libraries may round generated fluxes differently.
            # The original run keeps its exact row digest. Verify all other
            # fields here, including the native file checksum and recipe ID.
            inputs = [
                {k: v for k, v in source.items() if k != "content"} for source in inputs
            ]
            expected = [
                {k: v for k, v in source.items() if k != "content"}
                for source in expected
            ]
        if len(case.refs) != row["references"] or inputs != expected:
            raise ValueError("Wrong observation recipe")
        times: list[float] = []
        for p in case.products:
            report = preprocess(p)
            times.extend(
                r.time_bjd_tdb
                for segment in report.segments
                for r in report.rows(segment)
            )
        for i, ref in enumerate(case.refs):
            period = ref.period_days
            if (
                not CFG.search.bls.min_period_days
                <= period
                <= CFG.search.bls.max_period_days
            ):
                lost["outside_grid"] += 1
                continue
            dt = np.asarray(times) - ref.epoch_bjd_tdb
            cycles = np.rint(dt / period)
            inside = abs(dt - cycles * period) * 24 <= ref.duration_hours / 2
            if len(np.unique(cycles[inside])) < 3:
                lost["few_events"] += 1
                continue
            count += 1
            hits += i in row["matches"]
    return dict(excluded=dict(lost), matched=rate(hits, count) if count else None)


def summary(rows: list[Row]) -> Row:
    validate(rows)
    expected = {"short-1": "insufficient_support", "invalid-1": "invalid_input"}
    science = [r for r in rows if r["case"] not in expected]
    trials: dict[str, Row] = {}
    for cohort in ("catalog", "multiple", "injection", "noise"):
        group = [r for r in science if r["case"].startswith(cohort + "-")]
        selected = sum(len(r["candidates"]) for r in group)
        found = sum(len(r["matches"]) for r in group)
        total = sum(r["references"] for r in group)
        hosts = [r for r in group if r["references"]]
        trials[cohort] = dict(
            cases=len(group),
            observable=observable(group),
            selected=selected,
            unmatched=selected - found,
            matched=rate(found, total) if total else None,
            complete=rate(
                sum(len(r["matches"]) == r["references"] for r in hosts), len(hosts)
            )
            if hosts
            else None,
            any_selected=rate(sum(bool(r["candidates"]) for r in group), len(group)),
            any_follow=rate(sum(r["follow"] > 0 for r in group), len(group)),
        )
    errors = [e for r in science for e in r["errors"]]
    injected = [e for e in errors if "depth_error_ppm" in e]
    intervals: dict[str, list[bool]] = defaultdict(list)
    for entry in injected:
        for b in entry.get("intervals", []):
            intervals[f"{b['method']}/{b['level']}"].append(b["covered"])
    changed = [r["case"] for r in science if r["baseline"] != r["candidates"]]
    repeats = [r for r in science if r["repeat"] is not None]
    failed = [r for r in science if r["failures"]]
    checks = dict(
        exact_phase15_1=not changed,
        reproducible=all(r["repeat"] for r in repeats),
        completed=all(r["state"] in ("limited", "no_supported_signal") for r in science)
        and not failed,
        expected_stops=all(
            r["state"] == expected[r["case"]] for r in rows if r["case"] in expected
        ),
        no_noise_follow_up=trials["noise"]["any_follow"]["hits"] == 0,
    )
    return dict(
        schema=PLAN["schema"],
        experiments=len(rows),
        checks=checks,
        release=False,
        config=CFG.fingerprint,
        environment=rows[0]["environment"],
        scientific_digest=digest(
            canonical([(r["case"], r["fingerprint"]) for r in rows])
        ),
        states=dict(Counter(r["state"] for r in rows)),
        cohorts=trials,
        changed=changed,
        repeated=len(repeats),
        baseline_cases=len(science),
        failures=rate(len(failed), len(science)),
        failed_stages=dict(Counter(k for r in failed for k in r["failures"])),
        limitations=dict(Counter(k for r in science for k in r["warnings"])),
        median_period_error=median(e["period_error"] for e in errors)
        if errors
        else None,
        median_duration_error=median(e["duration_error"] for e in errors)
        if errors
        else None,
        median_abs_depth_error_ppm=median(abs(e["depth_error_ppm"]) for e in injected)
        if injected
        else None,
        interval_coverage={k: rate(sum(v), len(v)) for k, v in intervals.items()},
        injection_matches=len(injected),
        runtime=dict(
            median_seconds=median(r["elapsed"] for r in science),
            maximum_seconds=max(r["elapsed"] for r in science),
            peak_mib=max(r["peak_mib"] for r in science),
        ),
    )


def rebuild(directory: Path) -> None:
    rows = list(map(json.loads, (directory / "trials.jsonl").read_text().splitlines()))
    report = summary(rows)
    (directory / "report.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    (directory / "configuration.json").write_text(
        json.dumps(json.loads(CFG.manifest), sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]))
