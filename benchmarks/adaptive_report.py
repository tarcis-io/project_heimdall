"""Frozen evaluation criteria with separate descriptive mission and development results."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from .adaptive_trials import JOBS, PIN, PLAN
from .geometry_report import rate
from .posterior import Row
from .recovery import ROOT


def frozen() -> bool:
    return all(
        sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest
        for digest, name in (
            line.split() for line in (PIN / "baseline.sha256").read_text().splitlines()
        )
    )


def gate(score: Row, lo: float, hi: float = 1.0) -> str:
    if score["total"] < PLAN["minimum_cases"]:
        return "inconclusive"
    a, b = score["wilson95"]
    if a >= lo and b <= hi:
        return "pass"
    return "fail" if b < lo or a > hi else "inconclusive"


def point(rows: list[Row], key: str) -> Row:
    good = [r for r in rows if r[key] is not None]
    errors = [abs(r[key] / r["truth"] - 1) for r in good if r["truth"]]
    return dict(
        measured=len(good),
        total=len(rows),
        pairs=len(errors),
        median_error=median(errors) if errors else None,
    )


def summarize(rows: list[Row]) -> Row:
    return dict(
        reference=point(rows, "reference"),
        adaptive=point(rows, "measured"),
        refined=point(rows, "refined"),
        states=dict(Counter(r["state"] for r in rows)),
        flags=dict(Counter(f for r in rows for f in r["flags"])),
    )


def coverage(rows: list[Row], key: str) -> Row:
    valid = [r for r in rows if r["truth"] is not None]
    pairs = [(r["truth"], *r["intervals"][key]) for r in valid if key in r["intervals"]]
    hits = sum(lo <= t <= hi for t, lo, hi in pairs)
    widths = [hi - lo for _, lo, hi in pairs]
    score = rate(hits, len(pairs))
    return dict(
        conditional=score,
        end_to_end=rate(hits, len(valid)),
        median_width_ppm=median(widths) if widths else None,
        status=gate(score, *PLAN["coverage"][key.split("_")[-1]]),
    )


def diagnostic(rows: list[Row]) -> Row:
    """Keep the frozen depth target and report exposure effects separately."""
    common = [
        r
        for r in rows
        if r["truth"] and r["measured"] is not None and r["reference"] is not None
    ]
    result: Row = {
        "paired": {name: point(common, name) for name in ("reference", "measured")}
    }
    for name, field, target in (
        ("original", "reference", "truth"),
        ("adaptive", "measured", "truth"),
        ("overlap_matched", "measured", "overlap_truth"),
        ("center_only", "center_only", "truth"),
    ):
        errors = []
        covered = []
        for r in rows:
            if r.get(field) is None or not r.get(target):
                continue
            errors.append(abs(r[field] / r[target] - 1))
            if field == "measured":
                bounds = r["intervals"].get("student_0.95")
                if bounds:
                    covered.append(bounds[0] <= r[target] <= bounds[1])
            else:
                sem = r["reference_sem"] if field == "reference" else r["center_sem"]
                if sem:
                    # Gaussian SEM for the Phase 13 and center-only point comparisons.
                    covered.append(abs(r[field] - r[target]) <= 1.96 * sem)
        result[name] = dict(
            n=len(errors),
            median_error=median(errors) if errors else None,
            hits=sum(covered),
            intervals=len(covered),
        )
    return result


def report(directory: Path) -> Row:
    rows = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    earlier = [
        json.loads(line)
        for line in (ROOT / "v13/trials.jsonl").read_text().splitlines()
    ]
    data = {
        k: [r for r in rows if r["kind"] == k]
        for k in sorted({kind for kind, _ in JOBS})
    }
    dev = data["development"]
    ev = data["evaluation"]
    replay = data["replay"]
    dense = [r for r in replay if not r["index"] & 4]
    sparse = [r for r in replay if r["index"] & 4]
    mission = data["injections"]
    null = data["null"]
    groups = {
        g: [r for r in ev if r["group"] == g]
        for g in ("shallow", "grazing", "resolved")
    }
    groups.update(
        pooled=ev,
        correlated=[r for r in ev if r["red"]],
        white=[r for r in ev if not r["red"]],
        long_grazing=[r for r in groups["grazing"] if r["long"]],
    )
    for cadence in (0, 1):
        for exp in (0, 1):
            groups[f"cadence{(120, 1800)[cadence]}_exposure{(30, 110)[exp]}"] = [
                r for r in ev if r["long"] == cadence and r["index"] // 6 % 2 == exp
            ]
    summaries = {k: summarize(v) for k, v in groups.items()}
    availability = {}
    for g, target in PLAN["availability"].items():
        m = summaries[g]["adaptive"]
        score = rate(m["measured"], m["total"])
        availability[g] = dict(score=score, status=gate(score, target))
    errors = {}
    for g, limit in PLAN["error"].items():
        m = summaries[g]["adaptive"]
        errors[g] = (
            "inconclusive"
            if m["pairs"] < PLAN["minimum_cases"]
            else "pass"
            if m["median_error"] <= limit
            else "fail"
        )
    keys = [
        f"{method}_{level}"
        for method in ("student", "event", "block", "hierarchical")
        for level in PLAN["coverage"]
    ]
    intervals = {
        name: {key: coverage(v, key) for key in keys} for name, v in groups.items()
    }
    controls = {}
    for key in keys:
        available = [r["intervals"][key] for r in null if key in r["intervals"]]
        controls[key] = dict(
            measured=len(available),
            exclude_zero=sum(not a <= 0 <= b for a, b in available),
        )
    checks = dict(
        frozen=frozen(),
        complete=[(r["kind"], r["index"]) for r in rows] == JOBS,
        paired=all(
            r["reference"] == a["primary"]["depth"]
            for r, a in zip(replay, earlier[: len(replay)], strict=True)
        ),
        retained=all(r["retained"] for r in rows),
        no_promotion=all(
            r["state"] != "calibrated"
            and (r["events"] >= 3 or (r["measured"] is None and not r["intervals"]))
            for r in rows
        ),
        sparse=all(r["measured"] is None for r in sparse),
        inference={r["posterior"] for r in data["posterior"]}
        == {"experimental", "failed"},
        controls=data["archive"][18]["group"] == "pi Men"
        and data["archive"][5]["group"] == "KIC 10661783",
    )
    return dict(
        version=PLAN["version"],
        checks=checks,
        evaluation=summaries,
        availability=availability,
        errors=errors,
        coverage=intervals,
        development={
            key: point([dict(r, variant=r["variants"][key]) for r in dev], "variant")
            for key in dev[0]["variants"]
        },
        development_default=summarize(dev),
        replay=summarize(dense),
        replay_long_grazing=summarize(
            [r for r in dense if r["long"] and r["group"] == "grazing"]
        ),
        archive=summarize(data["archive"]),
        injections=summarize(mission),
        hosts={
            name: summarize([r for r in mission if r["group"] == name])
            for name in ("16 Cyg A", "pi Men")
        },
        comparisons={
            "evaluation": diagnostic(ev),
            "replay": diagnostic(dense),
            "replay_correlated": diagnostic([r for r in dense if r["red"]]),
            "replay_long_grazing": diagnostic(
                [r for r in dense if r["long"] and r["group"] == "grazing"]
            ),
            "injections": diagnostic(mission),
            **{
                host: diagnostic([r for r in mission if r["group"] == host])
                for host in ("16 Cyg A", "pi Men")
            },
        },
        null=controls,
        median_ms=median(r["seconds"] for r in rows) * 1000,
        release=False,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = report(folder)
    (folder / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if not all(result["checks"].values()):
        raise SystemExit("Phase 13.1 invariant failure")
