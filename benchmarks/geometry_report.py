"""Phase 10.1 acceptance. Count abstentions before computing conditional coverage."""

import json
import sys
from collections import Counter
from math import asin, pi, sqrt
from pathlib import Path
from statistics import median
from typing import Any

from .recovery import ROOT

type Row = dict[str, Any]
LEVELS = (0.68, 0.90, 0.95)
METHODS = ("covariance", "hac", "moving_block", "event", "envelope")


def control(r: Row) -> bool:
    # Independent, well-sampled control defined from injection truth only.
    period, _, k, b, a = r["truth"]
    if k < 0.08 or b + k >= 1 or r["requested"] < 5:
        return False
    inner = period / pi * asin(sqrt(((1 - k) ** 2 - b * b) / (a * a - b * b)))
    return bool((r["hours"] / 24 - inner) * 43200 >= 2 * r["cadence"])


def rate(hits: int, total: int) -> Row:
    if not total:
        return dict(hits=hits, total=0, rate=None, wilson95=None)
    z = 1.96
    p = hits / total
    w = z * z / total
    d = z * sqrt((p * (1 - p) + w / 4) / total)
    return dict(
        hits=hits,
        total=total,
        rate=p,
        wilson95=[
            max(0.0, (p + w / 2 - d) / (1 + w)),
            min(1.0, (p + w / 2 + d) / (1 + w)),
        ],
    )


def metrics(rows: list[Row]) -> Row:
    good = [r for r in rows if "estimate" in r]

    def error(j: int) -> float | None:
        return (
            median(
                abs(r["estimate"][j] - r["truth"][j]) / (1 if j == 3 else r["truth"][j])
                for r in good
            )
            if good
            else None
        )

    return dict(
        total=len(rows),
        converged=len(good),
        status=Counter(r["status"] for r in rows),
        geometry=Counter(r["geometry"] for r in good),
        radius_error=error(2),
        impact_error=error(3),
        axis_error=error(4),
        radius_states=Counter(r["states"][2] for r in rows),
        restarts=sum(r["restarted"] for r in rows),
    )


def coverage(rows: list[Row], methods: tuple[str, ...]) -> Row:
    result: Row = {}
    for method in methods:
        result[method] = {}
        records = [r["bands"][method] for r in rows if method in r.get("bands", {})]
        for i, level in enumerate(LEVELS):
            measures = []
            for j in range(5):
                flags = [r[i][j] for r in records if r[i][j] >= 0]
                measures.append(
                    dict(
                        **rate(sum(flags), len(flags)),
                        available=len(flags) / len(rows) if rows else 0.0,
                    )
                )
            result[method][str(level)] = measures
    return result


def acceptance(directory: Path) -> Row:
    population = [
        json.loads(line)
        for line in (directory / "population.jsonl").read_text().splitlines()
    ]
    replay = [
        json.loads(line)
        for line in (directory / "replay.jsonl").read_text().splitlines()
    ]
    archive = json.loads((directory / "archive.json").read_text())
    old = json.loads((ROOT / "v10/injections.json").read_text())["trials"]
    prior = json.loads((ROOT / "v9_1/retention.json").read_text())
    dev = [r for r in population if r["split"] == "development"]
    test = [r for r in population if r["split"] == "validation"]
    grazing = [r for r in test if sum(r["truth"][2:4]) >= 1]
    ordinary = [r for r in test if sum(r["truth"][2:4]) < 1]
    resolved = [r for r in test if control(r)]
    paired = [r for r in replay if r["truth"][3] > 1]
    groups = {
        "development": dev,
        "validation": test,
        "grazing": grazing,
        "non_grazing": ordinary,
        "resolved_controls": resolved,
        "replay": replay,
        "replay_grazing": paired,
        "replay_non_grazing": [r for r in replay if r not in paired],
    }
    for mission in ("Kepler", "TESS"):
        for red in (False, True):
            groups[mission + ("_correlated" if red else "_white")] = [
                r for r in test if r["mission"] == mission and r["red"] == red
            ]
    summary = {key: metrics(rows) for key, rows in groups.items()}
    # Keep the method fixed for validation. Never select an estimator by test score.
    comparisons = {
        key: coverage(
            groups[key],
            METHODS if key in ("development", "validation") else ("envelope",),
        )
        for key in groups
    }
    comparisons["profile_replicate"] = coverage(replay[:24], ("profile",))
    flagged = {"possibly_grazing", "fitted_grazing", "unresolved"}
    recognized = rate(sum(r["geometry"] in flagged for r in grazing), len(grazing))
    false = rate(sum(r["geometry"] in flagged for r in resolved), len(resolved))
    invalid = sum(
        state == "well_constrained" and r["bands"]["envelope"][0][j] < 0
        for r in test
        for j, state in enumerate(r["states"])
    )
    controls = summary["resolved_controls"]
    checks = dict(
        seeds=[r["seed"] for r in population] == list(range(10100000, 10102240))
        and len(test) == 1280
        and len(dev) == 960,
        paired=len(replay) == 96
        and all(
            r["seed"] == s["seed"] and r["truth"] == list(s["truth"].values())
            for r, s in zip(replay, old, strict=True)
        ),
        archive=len(archive["archive"]) == 10
        and len(archive["blind"]) == 8
        and all(r["preserved"] for r in archive["blind"]),
        previous_handoff=all(prior["checks"].values()),
        invalid_reliable_intervals=invalid == 0,
    )
    targets = dict(
        convergence=summary["validation"]["converged"] >= 0.98 * len(test),
        resolved_radius=controls["radius_error"] <= 0.03,
        impact=controls["impact_error"] <= 0.1,
        axis=controls["axis_error"] <= 0.1,
        ordinary_radius=summary["non_grazing"]["radius_error"] <= 0.05,
        grazing_recognition=recognized["rate"] >= 0.95,
        false_unresolved=false["rate"] <= 0.10,
    )
    for level, lo, hi in ((0.68, 0.60, 0.76), (0.90, 0.85, 0.95), (0.95, 0.91, 0.99)):
        targets[f"coverage_{level}"] = all(
            m["rate"] is not None and lo <= m["rate"] <= hi
            for m in comparisons["validation"]["envelope"][str(level)]
        )
    return dict(
        checks=checks,
        targets=targets,
        geometry_recognition=recognized,
        false_unresolved=false,
        invalid_reliable_intervals=invalid,
        summary=summary,
        order=["period_days", "epoch_bjd_tdb", "radius_ratio", "impact", "scaled_axis"],
        intervals=comparisons,
        calibration="experimental",
    )


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    report = acceptance(destination)
    (destination / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if not all(report["checks"].values()):
        raise SystemExit("Geometry regression failed")
