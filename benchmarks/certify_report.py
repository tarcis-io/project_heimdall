"""Rebuild Phase 16.2 decisions without repeating a fit or unsealing new data."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from heimdall.core import InferenceStrategy, StudySplit, canonical, digest

from .certify_bayes import PIN, PLAN
from .certify_inputs import LEGACY, design, frozen
from .certify_metrics import (
    SIMULATED,
    calibration,
    decision,
    detection,
    gate,
    planning,
    posterior,
)
from .posterior import Row
from .study_report import comparisons, matrix


def read_campaign(
    directory: Path, manifest: Path | None, unseal: bool
) -> tuple[Row, list[Row]]:
    name = "holdout" if unseal else "campaign"
    metadata = json.loads((directory / f"{name}.json").read_text())
    tier = metadata["tier"]
    path = manifest or (LEGACY if tier == "offline" else PIN / "products.json")
    if (
        metadata["plan"] != PLAN
        or metadata["manifest"] != digest(path.read_text())
        or metadata["unseal"] != unseal
    ):
        raise ValueError("Incompatible protocol or manifest")
    jobs = design(tier, path, unseal=unseal)
    root = digest(canonical(metadata))
    rows = []
    with (directory / f"{name}.jsonl").open() as f:
        for job, key, line in zip(jobs, metadata["keys"], f, strict=True):
            row = json.loads(line)
            body = canonical(asdict(job))
            if (
                digest(body) != key
                or digest(root + body) != row["key"]
                or (row["host"], row["kind"], row["split"], row["index"])
                != (job.job.host, job.job.kind, job.job.split, job.job.index)
            ):
                raise ValueError("Trial identity mismatch")
            if "error" not in row and (
                len(row["orbits"]) != len(row["sensitivity"])
                or row["matches"] != sorted(set(row["matches"]))
                or any(not 0 <= k < row["references"] for k in row["matches"])
            ):
                raise ValueError("Invalid recovery evidence")
            rows.append(row)
    return metadata, rows


def read_bayes(directory: Path, tier: str) -> list[Row]:
    metadata = json.loads((directory / "bayes.json").read_text())
    if (
        metadata["tier"] != tier
        or metadata["plan"] != PLAN
        or metadata["baseline"] != digest((PIN / "baseline.sha256").read_text())
    ):
        raise ValueError("Incompatible posterior campaign")
    root = digest(canonical(metadata))
    expected = [
        (i, m) for i in range(PLAN["tiers"][tier]["bayes"]) for m in InferenceStrategy
    ]
    rows = []
    with (directory / "bayes.jsonl").open() as f:
        for (i, m), line in zip(expected, f, strict=True):
            r = json.loads(line)
            if r["key"] != digest(canonical([root, i, m])) or (
                r["case"],
                r["method"],
            ) != (i, m):
                raise ValueError("Incompatible posterior comparison")
            rows.append(r)
    return rows


def balance(rows: list[Row]) -> Row:
    by_host: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        if r["kind"] == "real":
            by_host[r["host"]].append(r)
    issues = []
    for host, items in by_host.items():
        for axis, n in (("shallow", 2), ("grazing", 3), ("period_bin", 3)):
            counts = Counter(r["axes"][axis] for r in items)
            if axis == "grazing":
                valid = abs(counts[True] - len(items) / 3) < 1
            else:
                sizes = [counts[i] for i in range(n)]
                valid = max(sizes) - min(sizes) <= 1
            if not valid:
                issues.append([host, axis])
    return dict(
        stars=len(by_host),
        issues=issues,
        counts=dict(Counter(len(v) for v in by_host.values())),
    )


def summarise(rows: list[Row], bayes: list[Row]) -> Row:
    good = [r for r in rows if "error" not in r]
    if len({(r["host"], r["split"]) for r in rows}) != len({r["host"] for r in rows}):
        raise ValueError("Cross-split host leakage")
    checks = balance(good)
    repeated = [r["repeat"] for r in good if r["repeat"] is not None]
    operational = dict(
        failures=len(rows) - len(good),
        unsupported=sum(r["unsupported"] for r in good),
        repeated=len(repeated),
        mismatches=repeated.count(False),
        balance=checks,
    )
    engineering = (
        "failed"
        if operational["failures"]
        or operational["unsupported"]
        or False in repeated
        or checks["issues"]
        else "passed"
        if repeated
        else "inconclusive"
    )
    cohorts: Row = {}
    for kind in sorted({r["kind"] for r in good}):
        group = [r for r in good if r["kind"] == kind]
        cohorts[kind] = dict(
            trials=len(group),
            references=sum(r["references"] for r in group),
            matches=sum(len(r["matches"]) for r in group),
            retained=sum(r["retained"] for r in group),
            follow=sum(r["follow"] for r in group),
            duplicates=sum(r["duplicates"] for r in group),
            wrong=sum(r["wrong"] for r in group)
            if group[0]["wrong"] is not None
            else None,
            complete=sum(
                r["references"] > 0 and len(r["matches"]) == r["references"]
                for r in group
            ),
        )
    controls: dict[str, list[Row]] = defaultdict(list)
    for r in good:
        if r["kind"] == "null":
            controls[r["noise"]].append(r)
        if r["kind"] == "binary":
            controls["diluted" if r["axes"]["diluted"] else "undiluted"].append(r)
        if r["kind"] in ("primary", "inverted", "randomized"):
            controls[r["kind"]].append(r)
    populations: Row = {}
    readiness: Row = {"engineering": engineering}
    for name, kinds in (("archive", ("real", "native")), ("simulation", SIMULATED)):
        group = [r for r in good if r["kind"] in kinds]
        if not group:
            continue
        detail = detection(group)
        # Development and calibration outcomes are descriptive only.
        for value in detail["rates"].values():
            value["state"] = "descriptive"
        partitions: Row = {}
        for split in (StudySplit.VALIDATION, StudySplit.HOLDOUT):
            test = [r for r in group if r["split"] == split]
            if not test:
                continue
            metrics = detection(test)["rates"]
            bands = calibration(group, split)
            keys = (
                ("real", "catalog", "high", "moderate", "grazing", "shallow")
                if name == "archive"
                else ("purity", "secondary", "null_detection", "null_follow")
            )
            states = [metrics.get(k, {}).get("state", "inconclusive") for k in keys]
            character = [
                metrics.get(k, {}).get("state", "inconclusive")
                for k in ("period", "duration")
            ]
            for method in (
                "depth/student",
                "period/covariance",
                "duration/delta",
                "impact/covariance",
                "radius_ratio/covariance",
                "future_10/timing",
            ):
                for level in (0.68, 0.9, 0.95):
                    item = bands.get(f"{method}/{level}", {}).get("raw")
                    character.append(
                        item["coverage"]["state"] if item else "inconclusive"
                    )
            partitions[split] = dict(
                rates=metrics,
                intervals=bands,
                detection=decision(states),
                characterization=decision(character),
            )
        populations[name] = dict(**detail, partitions=partitions)
    for key in ("detection", "characterization"):
        readiness[key] = decision(
            [
                populations.get(name, {})
                .get("partitions", {})
                .get(split, {})
                .get(key, "inconclusive")
                for name in ("archive", "simulation")
                for split in (StudySplit.VALIDATION, StudySplit.HOLDOUT)
            ]
        )
    inference = posterior(bayes)
    auto = inference.get("automatic", {})
    readiness["bayesian"] = decision(
        [
            auto.get("convergence", {}).get("state", "inconclusive"),
            *[
                auto.get("conditional_coverage", {})
                .get(f"{param}/{level}", {})
                .get("state", "inconclusive")
                for param in ("radius_ratio", "impact", "period_days")
                for level in (0.68, 0.9, 0.95)
            ],
        ]
    )
    paired = comparisons(good)
    paired.pop("deep")
    for label, item in paired.items():
        item["missed_recovered"] = sum(
            len(set(r["paired"][label]["hits"]) - set(r["matches"]))
            for r in good
            if label in r["paired"]
        )
        item["lost"] = sum(
            len(set(r["matches"]) - set(r["paired"][label]["hits"]))
            for r in good
            if label in r["paired"]
        )
    if engineering == "failed":
        # Missing data must never silently turn into a successful science gate.
        for key in ("detection", "characterization", "bayesian"):
            if readiness[key] == "passed":
                readiness[key] = "inconclusive"
    return dict(
        schema="16.2",
        release=False,
        readiness=readiness,
        operations=operational,
        cohorts=cohorts,
        planning=planning(),
        populations=populations,
        bayesian=inference,
        paired=paired,
        stages=matrix(good),
        seconds=sum(r["seconds"] for r in good),
        controls={
            name: dict(
                excess=gate(
                    "descriptive",
                    [
                        (r["host"], float(r["retained"] > len(r["matches"])))
                        for r in data
                    ],
                ),
                follow=gate(
                    "descriptive", [(r["host"], float(r["follow"] > 0)) for r in data]
                ),
            )
            for name, data in controls.items()
        },
    )


def plot(report: Row) -> str:
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="370" viewBox="0 0 800 370" style="background:white;font:14px sans-serif">',
        "<title>Completeness and raw interval reliability</title>",
    ]
    for panel, title in enumerate(
        ("Injected transit recovery", "Student depth coverage")
    ):
        x = 70 + panel * 390
        svg.append(f'<text x="{x}" y="32" font-weight="bold">{title}</text>')
        for step in range(5):
            y = 280 - step * 56
            svg.append(
                f'<path d="M{x} {y}h286" stroke="#dde2ea"/><text x="{x - 44}" y="{y + 5}">{25 * step}%</text>'
            )
        labels = ("low", "moderate", "high") if not panel else ("68%", "90%", "95%")
        for i, label in enumerate(labels):
            left = x + 48 + 94 * i
            svg.append(f'<text x="{left}" text-anchor="middle" y="303">{label}</text>')
            if panel:
                target = 280 - 2.24 * float(label[:-1])
                svg.append(
                    f'<path d="M{left - 37} {target}h74" stroke="#23272d" stroke-width="2"/>'
                )
            for j, name in enumerate(("archive", "simulation")):
                pop = report["populations"].get(name, {})
                if panel:
                    level = (0.68, 0.9, 0.95)[i]
                    raw = (
                        pop.get("partitions", {})
                        .get("validation", {})
                        .get("intervals", {})
                        .get(f"depth/student/{level}", {})
                        .get("raw")
                    )
                    stat = raw["coverage"] if raw else {}
                else:
                    stat = pop.get("rates", {}).get(label, {})
                if stat.get("value") is None:
                    continue
                cx = left + 24 * j - 12
                low, high = stat["ci"]
                color = ("#136e6c", "#6552ae")[j]
                svg.append(
                    f'<path d="M{cx} {280 - 224 * low}V{280 - 224 * high}" stroke="{color}" stroke-width="2"/><circle cx="{cx}" cy="{280 - 224 * stat["value"]}" r="5" fill="{color}"/>'
                )
    svg.append(
        '<text x="25" y="345" fill="#136e6c">Archive</text><text x="114" y="345" fill="#6552ae">Simulation</text><text x="220" y="345">95% bounds · Missing points indicate unavailable estimates</text></svg>'
    )
    return "\n".join(svg) + "\n"


def write(directory: Path, manifest: Path | None = None, unseal: bool = False) -> None:
    frozen()
    meta, rows = read_campaign(directory, manifest, False)
    if unseal:
        other, held = read_campaign(directory, manifest, True)
        if any(
            meta[k] != other[k] for k in ("tier", "manifest", "environment", "code")
        ):
            raise ValueError("Holdout protocol drift")
        rows.extend(held)
    bayes = read_bayes(directory, meta["tier"])
    report = summarise(rows, bayes)
    report.update(
        tier=meta["tier"],
        holdout=unseal,
        ledger=digest(canonical(rows)),
        posterior=digest(canonical(bayes)),
    )
    if meta["tier"] == "pilot":
        extra = json.loads((directory / "sbc.json").read_text())
        if extra["metadata"]["protocol"] != PLAN or len(extra["draws"]) != 40:
            raise ValueError("Incomplete matched-prior pilot")
        report["supplement"] = dict(
            checksum=digest(canonical(extra)),
            sbc=extra["summary"],
            development=[
                dict(
                    host=r["host"],
                    matched=r.get("matched"),
                    converged=[
                        v["method"]
                        for v in r["attempts"]
                        if not v["failures"] and v["parameters"]
                    ],
                )
                for r in extra["development"]
            ],
        )
    stem = "final" if unseal else "report"
    (directory / f"{stem}.json").write_text(canonical(report) + "\n")
    (directory / f"{stem}.svg").write_text(plot(report))
    lines = [
        f"# Phase 16.2 · {meta['tier']}",
        "",
        f"{len(rows)} trials. Holdout {'included' if unseal else 'sealed'}. Automatic release disabled.",
        "",
        "| Domain | Decision |",
        "|---|---|",
    ]
    for name, state in report["readiness"].items():
        lines.append(f"| {name} | {state} |")
    lines += [
        "",
        f"![Completeness and calibration]({stem}.svg)",
        "",
        "Recovery pools the executed splits. The right panel shows validation only. Black lines indicate nominal coverage.",
        "",
        "| Population | Trials | Matches | Retained | Follow-up |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, c in report["cohorts"].items():
        matched = f"{c['matches']}/{c['references']}" if c["references"] else "—"
        lines.append(
            f"| {name} | {c['trials']} | {matched} | {c['retained']} | {c['follow']} |"
        )
    lines += [
        "",
        "| Input | Expected SNR | Matched | Independent hosts | 95% bounds |",
        "|---|---|---:|---:|---|",
    ]
    for name, pop in report["populations"].items():
        for key in ("low", "moderate", "high"):
            if key in pop["rates"]:
                stat = pop["rates"][key]
                lo, hi = stat["ci"]
                lines.append(
                    f"| {name} | {key} | {stat['value']:.1%} | {stat['hosts']} | {lo:.1%}–{hi:.1%} |"
                )
    lines += [
        "",
        "## Losses and uncertainty",
        "",
        "Loss labels describe the first observed discrepancy. A harmonic or competing native candidate alone cannot establish the cause.",
        "",
    ]
    for name, pop in report["populations"].items():
        loss = pop["losses"].get("all", {})
        lines.append(f"**{name.capitalize()}**")
        lines.extend(["", "| Outcome | Injections |", "|---|---:|"])
        for reason, count in sorted(loss.items()):
            lines.append(f"| {reason.replace('_', ' ')} | {count} |")
        lines.append("")
        if not pop["partitions"]:
            lines.extend(
                ["Development regression only. No independent calibration claim.", ""]
            )
        for split, part in pop["partitions"].items():
            lines.extend(
                [
                    f"**{split.capitalize()}**",
                    "",
                    "| Student depth interval | Training hosts | Covered / available | Matched injections |",
                    "|---|---:|---:|---:|",
                ]
            )
            for level in (0.68, 0.90, 0.95):
                band = part["intervals"].get(f"depth/student/{level}")
                if band:
                    raw = band["raw"]
                    covered = str(raw["covered"]) if raw else "—"
                    lines.append(
                        f"| {level:.0%} | {band['training_hosts']} | {covered} / {band['available']} | {band['matched']} |"
                    )
            lines.append("")
    lines += [
        "## Bayesian comparison",
        "",
        "| Strategy | Converged | Seconds |",
        "|---|---:|---:|",
    ]
    for name, result in report["bayesian"].items():
        c = result["convergence"]
        lines.append(
            f"| {name} | {round((c['value'] or 0) * c['total'])}/{c['total']} | {result['total_seconds']:.1f} |"
        )
    if "supplement" in report:
        lines.extend(
            [
                "",
                "### Additional matched-prior cases",
                "",
                "| Strategy | Cases | Converged | Ranks available |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, item in report["supplement"]["sbc"].items():
            lines.append(
                f"| {name} | {item['trials']} | {item['converged']} | {item['ranked']} |"
            )
        lines.extend(
            [
                "",
                "Ranks are conditional on convergence. The two development-star inference checks were selected after inspection and are excluded from certification.",
            ]
        )
    lines += [
        "",
        "Repeated injections share stars. Conditional coverage excludes unavailable measurements. Comparison methods share inference cases. No method is promoted.",
    ]
    (directory / f"{stem}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--unseal", action="store_true")
    write(**vars(parser.parse_args()))
