"""Count independent series, separating repeated mission injections from validation."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist, median

from heimdall.core import TimingCalibration
from heimdall.engine import fit_timing_scale, timing_width

from .ephemeris_holdout import TARGETS
from .ephemeris_trials import JOBS, PIN, PLAN
from .geometry_report import rate
from .posterior import Row
from .recovery import ROOT


def baseline() -> bool:
    return all(
        sha256((ROOT.parent / path).read_bytes()).hexdigest() == digest
        for digest, path in (
            line.split() for line in (PIN / "baseline.sha256").read_text().splitlines()
        )
    )


def identity(r: Row) -> str:
    return f"{r['group']}-{r['index']}"


def gate(score: Row, lo: float, hi: float = 1.0) -> str:
    if score["total"] < PLAN["minimum_independent"]:
        return "inconclusive"
    a, b = score["wilson95"]
    if a >= lo and b <= hi:
        return "pass"
    return "fail" if b < lo or a > hi else "inconclusive"


def intervals(rows: list[Row], label: str, profile: TimingCalibration) -> Row:
    pairs: list[tuple[str, float, float]] = [
        (identity(r), r["forecasts"][label][0], r["forecasts"][label][1])
        for r in rows
        if r["available"]
    ]
    z = [e / s / profile.scale for _, e, s in pairs]
    bias = median(z) if z else None
    levels = {}
    for key, bounds in PLAN["coverage"].items():
        level = float(key)
        raw = NormalDist().inv_cdf((1 + level) / 2)
        widths = [timing_width(profile, i, label, s, level) for i, _, s in pairs]
        hits = sum(abs(e) <= w for (_, e, _), w in zip(pairs, widths, strict=True))
        score = rate(hits, len(pairs))
        levels[key] = dict(
            conditional=score,
            raw_hits=sum(abs(e) <= s * raw for _, e, s in pairs),
            end_to_end=rate(hits, len(rows)),
            median_half_width_seconds=median(widths) if widths else None,
            status=gate(score, *bounds),
        )
    return dict(
        median_z=bias,
        bias_passed=bias is not None and abs(bias) <= PLAN["max_absolute_median_z"],
        levels=levels,
    )


def summary(rows: list[Row]) -> Row:
    return dict(
        total=len(rows),
        available=rate(sum(r["available"] for r in rows), len(rows)),
        states=dict(Counter(r["state"] for r in rows)),
        flags=dict(Counter(f for r in rows for f in r["flags"])),
        event_holdouts=sum(len(r["holdouts"]) for r in rows),
    )


def repeated_injections(rows: list[Row]) -> Row:
    """Descriptive counts only. Injections on a single target reuse the same noise."""
    valid = [r for r in rows if r["available"]]
    horizons = {}
    for label in sorted({key for r in valid for key in r["forecasts"]}):
        samples = [r["forecasts"][label] for r in valid]
        horizons[label] = dict(
            median_absolute_seconds=median(abs(e) for e, _ in samples),
            max_absolute_seconds=max(abs(e) for e, _ in samples),
            within_95=sum(abs(e) <= 1.96 * s for e, s in samples),
        )
    return dict(
        total=len(rows),
        available=len(valid),
        states=dict(Counter(r["state"] for r in rows)),
        flags=dict(Counter(f for r in rows for f in r["flags"])),
        horizons=horizons,
    )


def report(directory: Path) -> Row:
    def read(stage: str) -> list[Row]:
        return [
            json.loads(line)
            for line in (directory / f"{stage}.jsonl").read_text().splitlines()
        ]

    synth = read("synthetic")
    real = read("real")
    later = read("chronological")
    cases = [r for r in synth if r["group"] != "null"]
    null = [r for r in synth if r["group"] == "null"]
    dev = [r for r in cases if r["index"] % 3 == 0]
    evaluation = [r for r in cases if r["index"] % 3 != 0]
    groups = {
        g: [r for r in evaluation if r["group"] == g]
        for g in ("resolved", "grazing", "boundary", "red")
    }
    groups["pooled"] = evaluation
    for j, name in enumerate(("Kepler-like", "TESS-like")):
        groups[name] = [r for r in evaluation if r["index"] % 2 == j]
    metrics = {g: summary(rows) for g, rows in groups.items()}
    availability = {
        g: gate(metrics[g]["available"], bound)
        for g, bound in PLAN["availability"].items()
    }
    calibration: dict[str, Row] = {}
    for label in [
        *(f"c{n}" for n in PLAN["horizons_cycles"]),
        *(f"d{d}" for d in PLAN["horizons_days"]),
    ]:
        scores = {
            identity(r): r["forecasts"][label][0] / r["forecasts"][label][1]
            for r in dev
            if r["available"]
        }
        profile = fit_timing_scale(label, scores)
        calibration[label] = dict(
            scale=profile.scale,
            training=len(scores),
            validation={k: intervals(v, label, profile) for k, v in groups.items()},
        )
    observed = [e for r in later for e in r["measurements"]]
    archive = real[:20]
    injected = real[20:]
    checks = dict(
        frozen=baseline(),
        complete=[(r["group"], r["index"]) for r in synth + real] == JOBS,
        independent=set(map(identity, dev)).isdisjoint(map(identity, evaluation)),
        chronological=[r["index"] for r in later] == list(TARGETS) and bool(observed),
        controls=archive[18]["role"] == "known_signal"
        and archive[17]["role"] == "unmodified"
        and sum(r["role"] == "eclipsing_binary" for r in archive) == 2,
        no_promotion=sum(r["state"] == "calibrated" for r in cases + real + later)
        == PLAN["automatic_promotions"],
        support=all((r["used"] >= 3) == r["available"] for r in cases + real),
        null_abstention=all(r["accepted"] < 3 for r in null),
    )
    return dict(
        version=PLAN["version"],
        checks=checks,
        development=summary(dev),
        evaluation=metrics,
        availability=availability,
        calibration=calibration,
        null=dict(total=len(null), accepted_events=sum(r["accepted"] for r in null)),
        archive=summary(archive),
        injected=repeated_injections(injected),
        by_star={
            name: repeated_injections([r for r in injected if r["name"] == name])
            for name in sorted({r["name"] for r in injected})
        },
        coverage_status=dict(
            Counter(
                level["status"]
                for data in calibration.values()
                for group in data["validation"].values()
                for level in group["levels"].values()
            )
        ),
        chronological=dict(
            targets=len(later),
            series_with_measurements=sum(bool(r["measurements"]) for r in later),
            events=len(observed),
            within_95=sum(abs(e["error"]) <= 1.96 * e["sigma"] for e in observed),
        ),
        release=False,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = report(folder)
    (folder / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if not all(result["checks"].values()):
        raise SystemExit("Phase 12.1 invariant failure")
