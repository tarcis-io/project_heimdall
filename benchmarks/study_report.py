"""Independent scoring and conservative readiness decisions for Phase 16.1."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import NormalDist, fmean, median

import numpy as np

from heimdall.core import IntervalObservation, StudySplit, canonical, digest
from heimdall.engine import fit_scales

from .posterior import Row
from .review_report import rate
from .study_inputs import PIN, PLAN, Trial, schedule, verify
from .study_run import identity

type Sample = list[tuple[str, float]]
STAGES = (
    "available",
    "period_peak",
    "extracted",
    "refinement",
    "vetting",
    "physical",
    "characterization",
    "prioritization",
    "iterative",
    "supported",
    "follow",
)
TEST = (StudySplit.VALIDATION, StudySplit.HOLDOUT)


def estimate(sample: Sample, *, middle: bool = False, proportion: bool = True) -> Row:
    """Bootstrap entire stars, preserving within-star dependence and denominators."""
    groups: dict[str, list[float]] = defaultdict(list)
    for host, v in sample:
        groups[host].append(v)
    n = len(groups)
    if not n:
        return dict(hosts=0, total=0, value=None, ci=None)
    values = [v for _, v in sample]
    point = float(median(values) if middle else fmean(values))
    rng = np.random.default_rng(PLAN["seed"])
    draws = []
    grouped = list(groups.values())
    if middle and n < len(values):
        for _ in range(PLAN["bootstrap"]):
            draws.append(
                median([x for i in rng.integers(n, size=n) for x in grouped[i]])
            )
    else:
        sums = np.array([sum(a) for a in grouped])
        lengths = np.array([len(a) for a in grouped])
        for _ in range(PLAN["bootstrap"] // 50):
            ix = rng.integers(n, size=(50, n))
            draws.extend(
                np.median(sums[ix], axis=1)
                if middle
                else sums[ix].sum(axis=1) / lengths[ix].sum(axis=1)
            )
    lo, hi = np.quantile(draws, [0.025, 0.975]).tolist()
    if proportion:
        # Guard against a degenerate all-success or all-failure bootstrap.
        z = NormalDist().inv_cdf(0.975)
        center = n * point + z * z / 2
        half = z * (n * point * (1 - point) + z * z / 4) ** 0.5
        lo = min(lo, max(0.0, (center - half) / (n + z * z)))
        hi = max(hi, min(1.0, (center + half) / (n + z * z)))
    return dict(hosts=n, total=len(values), value=point, ci=[lo, hi])


def decision(metric: str, stat: Row) -> str:
    if stat["hosts"] < PLAN["minimum_hosts"]:
        return "inconclusive"
    a, b = PLAN["bounds"][metric]
    lo, hi = stat["ci"]
    if lo >= a and hi <= b:
        return "passed"
    return "failed" if hi < a or lo > b else "inconclusive"


def readiness(rows: list[Row]) -> Row:
    samples: dict[str, Sample] = defaultdict(list)
    for row in rows:
        kind, host, hits = row["kind"], row["host"], row["matches"]
        if kind == "native":
            samples["catalog"].extend(
                (host, float(k in hits)) for k in row["stages"]["available"]
            )
        if kind == "null":
            for key in ("follow", "retained"):
                samples["null_follow" if key == "follow" else "null_detection"].append(
                    (host, float(row[key] > 0))
                )
        if kind in ("single", "multi", "null", "binary", "primary"):
            samples["purity"].extend(
                (host, float(j < len(hits))) for j in range(row["retained"])
            )
        for k, x in enumerate(row["orbits"]):
            pair = (host, float(k in hits))
            if kind == "real":
                samples["real"].append(pair)
            if x["impact"] + x["radius_ratio"] >= 1:
                samples["grazing"].append(pair)
            if x["radius_ratio"] ** 2 <= 0.0005:
                if kind == "single":
                    samples["shallow_single"].append(pair)
                if k > 0:
                    samples["shallow_secondary"].append(pair)
        if row["orbits"]:
            for e in row["errors"]:
                for key in ("period", "duration"):
                    samples[key].append((host, e[key + "_error"]))
        for b in row["bands"]:
            if b["parameter"] == "depth" and b["method"] == "student":
                samples[f"coverage_{b['level']}"].append(
                    (host, float(b["low"] <= b["truth"] <= b["high"]))
                )
    gates = {}
    for metric in PLAN["bounds"]:
        middle = metric in ("period", "duration")
        stat = estimate(samples[metric], middle=middle, proportion=not middle)
        gates[metric] = dict(**stat, state=decision(metric, stat))
    return gates


def diagnostics(data: list[IntervalObservation]) -> Row:
    errors = [x.center - x.truth for x in data]
    z = [
        (x.center - x.truth)
        * NormalDist().inv_cdf((1 + x.level) / 2)
        / ((x.high - x.low) / 2)
        for x in data
    ]
    return dict(
        count=len(data),
        hosts=len({x.host for x in data}),
        covered=sum(x.low <= x.truth <= x.high for x in data),
        bias=fmean(errors),
        mae=fmean(map(abs, errors)),
        standardized_mean=fmean(z),
        standardized_rms=fmean(v * v for v in z) ** 0.5,
        width=fmean(x.high - x.low for x in data),
        score=fmean(x.score for x in data),
    )


def uncertainty(rows: list[Row]) -> Row:
    groups: dict[str, list[IntervalObservation]] = defaultdict(list)
    for row in rows:
        for band in row["bands"]:
            fields = {k: v for k, v in band.items() if k != "reference"}
            mission = row["mission"] if row["kind"] == "real" else "simulation"
            x = IntervalObservation(
                row["host"], StudySplit(row["split"]), mission, **fields
            )
            groups[f"{x.parameter}/{x.method}/{x.level}"].append(x)
    output: Row = {}
    for key, values in sorted(groups.items()):
        train = [x for x in values if x.split == StudySplit.CALIBRATION]
        entry: Row = {}
        for split in TEST:
            test = [x for x in values if x.split == split]
            eligible = sum(
                len(r["matches"]) for r in rows if r["orbits"] and r["split"] == split
            )
            raw = diagnostics(test) if test else None
            if raw:
                coverage = estimate(
                    [(x.host, float(x.low <= x.truth <= x.high)) for x in test]
                )
                label = f"coverage_{test[0].level}"
                raw.update(
                    coverage=coverage,
                    decision=decision(label, coverage)
                    if label in PLAN["bounds"]
                    else "descriptive",
                )
            methods: Row = {}
            for name in (
                "global",
                "mission",
                "snr",
                "conditional",
                "empirical",
                "conformal",
            ):
                models = fit_scales(train, name, minimum=PLAN["minimum_hosts"])
                adjusted = []
                originals = []
                for x in test:
                    for model in models:
                        if (new := model.apply(x)) is not None:
                            adjusted.append(new)
                            originals.append(x)
                            break
                methods[name] = dict(
                    models=[
                        dict(
                            group=m.group,
                            version=m.version,
                            factor=m.factor,
                            training_hash=m.training_hash,
                        )
                        for m in models
                    ],
                    abstained=len(test) - len(adjusted),
                    paired_raw=diagnostics(originals) if originals else None,
                    adjusted=diagnostics(adjusted) if adjusted else None,
                )
            entry[split] = dict(
                eligible=eligible,
                raw=raw,
                methods=methods,
                by_population={
                    name: diagnostics([x for x in test if x.mission == name])
                    for name in sorted({x.mission for x in test})
                },
            )
        output[key] = entry
    return output


def native_pairs(rows: list[Row]) -> Row:
    """Check how often injection ephemerides already match a native selection."""
    from heimdall.core import TimingReference, TransitCandidate

    from .multisignal_trials import match

    native = {r["host"]: r for r in rows if r["kind"] == "native"}
    coincident = 0
    unique = 0
    paired = 0
    for row in rows:
        if row["kind"] != "real" or row["host"] not in native:
            continue
        paired += 1
        x = row["orbits"][0]
        reference = TimingReference(
            x["period_days"], x["epoch_bjd_tdb"], row["durations"][0]
        )
        overlap = match(
            [TransitCandidate(**c) for c in native[row["host"]]["candidates"]],
            (reference,),
        )
        coincident += bool(overlap)
        unique += not overlap and bool(row["matches"])
    return dict(trials=paired, native_coincidences=coincident, new_matches=unique)


def matrix(rows: list[Row]) -> Row:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        for k, p in enumerate(r["periods"]):
            tags = [
                "all",
                r["kind"],
                r["mission"]
                if r["kind"] in ("native", "real", "multiple")
                else "synthetic",
                "duration>=6h" if r["durations"][k] >= 6 else "duration<6h",
                r["split"],
                "short_exposure" if r["exposure"] < 600 else "long_exposure",
                "period<3" if p < 3 else "period>=3",
                "sparse" if r["events"][k] < 4 else "dense",
            ]
            if r["orbits"]:
                x = r["orbits"][k]
                tags.extend(
                    [
                        "grazing"
                        if x["impact"] + x["radius_ratio"] >= 1
                        else "interior",
                        "shallow" if x["radius_ratio"] ** 2 <= 0.0005 else "strong",
                        f"position_{k + 1}",
                    ]
                )
            if r["noise_ppm"] is not None:
                tags.append(
                    "noise>=500ppm" if r["noise_ppm"] >= 500 else "noise<500ppm"
                )
            if r["noise"]:
                tags.append(r["noise"])
            for tag in tags:
                c = counts[tag]
                c["total"] += 1
                previous = True
                for name in STAGES:
                    hit = k in r["stages"][name]
                    c[name] += hit
                    c[name + "_both"] += hit and previous
                    previous = hit
    result: Row = {}
    for tag, c in counts.items():
        denominator = c["total"]
        result[tag] = {}
        for name in STAGES:
            result[tag][name] = dict(
                hits=c[name],
                total=c["total"],
                fraction=c[name] / c["total"],
                conditional=c[name + "_both"] / denominator if denominator else None,
                previous=denominator,
            )
            denominator = c[name]
    return result


def comparisons(rows: list[Row]) -> Row:
    result: Row = {}
    for label in ("15", "15.1", "15.2", "15.3-diagonal", "15.3-AR", "deep"):
        group = [r for r in rows if label in r["paired"]]
        pairs = [
            (r["host"], r["paired"][label], r["paired"]["standard"]) for r in group
        ]
        result[label] = dict(
            trials=len(group),
            matched=sum(len(a["hits"]) for _, a, _ in pairs),
            reference_matches=sum(len(b["hits"]) for _, _, b in pairs),
            delta_matches=estimate(
                [(h, len(a["hits"]) - len(b["hits"])) for h, a, b in pairs],
                proportion=False,
            ),
            delta_retained=estimate(
                [(h, a["retained"] - b["retained"]) for h, a, b in pairs],
                proportion=False,
            ),
        )
    return result


def summary(rows: list[Row]) -> Row:
    good = [r for r in rows if "error" not in r]
    cohorts: Row = {}
    for kind in sorted({r["kind"] for r in good}):
        group = [r for r in good if r["kind"] == kind]
        cohorts[kind] = dict(
            trials=len(group),
            hosts=len({r["host"] for r in group}),
            references=sum(r["references"] for r in group),
            complete=sum(
                r["references"] > 0 and len(r["matches"]) == r["references"]
                for r in group
            ),
            host_recovery=estimate(
                [
                    (r["host"], float(k in r["matches"]))
                    for r in group
                    for k in range(r["references"])
                ]
            ),
            matched=sum(len(r["matches"]) for r in group),
            detections=rate(sum(r["retained"] > 0 for r in group), len(group)),
            follow_up=rate(sum(r["follow"] > 0 for r in group), len(group)),
            wrong=sum(r["wrong"] for r in group)
            if group[0]["wrong"] is not None
            else None,
            **{
                key: sum(r[key] for r in group)
                for key in (
                    "generated",
                    "retained",
                    "duplicates",
                    "removals",
                    "unsupported",
                    "follow",
                )
            },
        )
    repeats = [r["repeat"] for r in good if r["repeat"] is not None]
    deep = [d for r in good for d in r["paired"].get("deep", {}).get("diagnostics", [])]
    sbc = [r["paired"]["deep"]["matched_prior"] for r in good if "deep" in r["paired"]]
    controls: Row = {}
    for r in good:
        if r["kind"] == "null":
            controls.setdefault(r["noise"], []).append(r)
        if r["kind"] == "binary":
            controls.setdefault(
                "diluted" if r["index"] % 2 else "eclipsing", []
            ).append(r)
        if r["kind"] == "primary":
            controls.setdefault("strong_primary", []).append(r)
    hard = dict(
        failures=len(rows) - len(good),
        unsupported_removals=sum(r["unsupported"] for r in good),
        replay_fraction=fmean(repeats) if repeats else None,
    )
    return dict(
        schema="16.1",
        release=False,
        checks=hard,
        controls={
            name: dict(
                trials=len(group),
                excess=rate(
                    sum(r["retained"] > len(r["matches"]) for r in group), len(group)
                ),
                follow_up=rate(sum(r["follow"] > 0 for r in group), len(group)),
                wrong=sum(r["wrong"] for r in group),
            )
            for name, group in controls.items()
        },
        stage_seconds={
            name: sum(r["stage_seconds"].get(name, 0.0) for r in good)
            for name in sorted({key for r in good for key in r["stage_seconds"]})
        },
        checks_passed=hard == PLAN["hard_checks"],
        repeated=len(repeats),
        cohorts=cohorts,
        splits=dict(Counter(r["split"] for r in good)),
        gates={s: readiness([r for r in good if r["split"] == s]) for s in TEST},
        matrix=matrix(good),
        native_pairs=native_pairs(good),
        uncertainty=uncertainty(good),
        comparisons=comparisons(good),
        deep=dict(
            matched_prior=dict(
                trials=len(sbc),
                ranks=[r["rank"] for r in sbc if "rank" in r],
                eligible=sum(bool(r.get("eligible")) for r in sbc),
            ),
            attempts=len(deep),
            failed=sum(bool(d["failures"]) for d in deep),
            ranked=sum("ranks" in d for d in deep),
        ),
        seconds=sum(r["seconds"] for r in good),
        peak_worker_mib=max((r["peak_mib"] for r in good), default=0),
    )


def validate(rows: list[Row], jobs: list[Trial], metadata: Row) -> None:
    root = digest(canonical(metadata))
    for row, j in zip(rows, jobs, strict=True):
        if row["key"] != digest(root + canonical(asdict(j))) or (
            row["host"],
            row["kind"],
            row["index"],
            row["split"],
        ) != (j.host, j.kind, j.index, j.split):
            raise ValueError("Mismatched or reordered trial")
        if "error" not in row and (
            row["config"] != metadata["config"]
            or row["matches"] != sorted(set(row["matches"]))
            or any(not 0 <= k < row["references"] for k in row["matches"])
        ):
            raise ValueError("Incompatible configuration or matches")


def depth_plot(report: Row) -> str:
    """Show observed frequency against nominal coverage on a common 0–100% scale."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="730" height="410" viewBox="0 0 730 410" style="background:white;font:14px sans-serif">',
        "<title>Depth interval coverage by method and split</title>",
        '<text x="18" y="25" font-weight="bold">Depth intervals containing the injected value</text>',
    ]
    for j, level in enumerate((0.68, 0.9, 0.95)):
        start = 185 + j * 182
        svg.append(f'<text x="{start}" y="59">{level:.0%} nominal</text>')
        for i, split in enumerate(TEST):
            for m, method in enumerate(("student", "event", "block", "hierarchical")):
                y = 93 + i * 158 + m * 35
                if not j:
                    svg.append(f'<text x="18" y="{y}">{split} · {method}</text>')
                raw = (
                    report["uncertainty"]
                    .get(f"depth/{method}/{level}", {})
                    .get(split, {})
                    .get("raw")
                )
                if not raw:
                    continue
                ratio = raw["covered"] / raw["count"]
                color = ("#176f68", "#485daf")[i]
                target = start + 125 * level
                svg.append(
                    f'<rect x="{start}" y="{y - 13}" width="125" height="15" fill="#edf0f5"/><rect x="{start}" y="{y - 13}" width="{125 * ratio:.1f}" height="15" fill="{color}"/><path d="M{target} {y - 17}v23" stroke="#181d2a" stroke-width="2"/><text x="{start + 130}" y="{y}">{ratio:.0%}</text>'
                )
    svg.append(
        '<text x="18" y="393">Black ticks mark nominal coverage. Counts and denominators appear in the table.</text></svg>'
    )
    return "\n".join(svg) + "\n"


def write(directory: Path, manifest: Path) -> None:
    verify()
    metadata = json.loads((directory / "metadata.json").read_text())
    jobs = schedule(metadata["tier"], manifest)
    if metadata != identity(jobs, metadata["tier"]):
        raise ValueError("Study provenance changed")
    rows = list(map(json.loads, (directory / "trials.jsonl").read_text().splitlines()))
    validate(rows, jobs, metadata)
    report = summary(rows)
    report.update(
        study=digest(canonical(metadata)),
        ledger=digest(canonical(rows)),
        scorer=digest(Path(__file__).read_text()),
    )
    (directory / "report.json").write_text(canonical(report) + "\n")
    lines = [
        "# Phase 16.1 validation",
        "",
        f"{len(rows)} trials. Automatic release disabled.",
        "",
        "| Population | Trials | Matches | Retained | Follow-up |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, c in report["cohorts"].items():
        matched = f"{c['matched']}/{c['references']}" if c["references"] else "—"
        lines.append(
            f"| {key} | {c['trials']} | {matched} | {c['retained']} | {c['follow']} |"
        )
    lines += [
        "",
        "![Recovery by stage](stages.svg)",
        "",
        "| Split | Metric | Independent hosts | Estimate | Decision |",
        "|---|---|---:|---:|---|",
    ]
    for split, gates in report["gates"].items():
        for label, metric in gates.items():
            value = (
                "unavailable" if metric["value"] is None else f"{metric['value']:.4g}"
            )
            lines.append(
                f"| {split} | {label} | {metric['hosts']} | {value} | {metric['state']} |"
            )
    lines.extend(
        [
            "",
            "## Interval coverage",
            "",
            "![Depth interval coverage by split](depth.svg)",
            "",
            "The numerator counts intervals containing the injected truth. The denominator includes only available intervals for matched injections. Each row pools simulations and real-star injections. The JSON separates them.",
            "",
            "| Split | Parameter and method | 68% | 90% | 95% |",
            "|---|---|---:|---:|---:|",
        ]
    )
    series = sorted({k.rsplit("/", 1)[0] for k in report["uncertainty"]})
    for split in TEST:
        for series_key in series:
            cells = []
            for level in (0.68, 0.9, 0.95):
                raw = (
                    report["uncertainty"]
                    .get(f"{series_key}/{level}", {})
                    .get(split, {})
                    .get("raw")
                )
                cells.append(
                    f"{raw['covered']}/{raw['count']}" if raw else "unavailable"
                )
            lines.append(f"| {split} | {series_key} | " + " | ".join(cells) + " |")
    deep = report["deep"]
    audit = report["checks"]
    lines.extend(
        [
            "",
            "## Execution",
            "",
            f"{audit['failures']} failed trials, {audit['unsupported_removals']} unsupported baseline removals and {report['repeated']} paired replays. The exact replay fraction was {audit['replay_fraction']}.",
            "",
            f"{deep['failed']} of {deep['attempts']} deep attempts failed diagnostics. The separate matched-prior simulation had {deep['matched_prior']['eligible']} eligible runs out of {deep['matched_prior']['trials']}.",
            "",
            "Aggregate worker time was {:.1f} seconds. Peak worker memory was {:.1f} MiB.".format(
                report["seconds"], report["peak_worker_mib"]
            ),
        ]
    )
    lines += [
        "",
        "Conditional on the selected population and search budget. Catalog labels are incomplete. Transformed observations are stress tests. Short chains cannot certify posterior calibration.",
    ]
    (directory / "depth.svg").write_text(depth_plot(report))
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400" style="background:white;font:14px sans-serif">',
        '<text x="12" y="24">Matched references across all populations</text>',
    ]
    for i, (key, value) in enumerate(report["matrix"].get("all", {}).items()):
        y = 54 + i * 32
        svg.append(
            f'<text x="12" y="{y}">{key}</text><rect x="170" y="{y - 14}" width="{360 * value["fraction"]}" height="16" fill="#18786c"/><text x="550" y="{y}">{value["hits"]}/{value["total"]}</text>'
        )
    (directory / "stages.svg").write_text("\n".join([*svg, "</svg>"]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=PIN / "products.json")
    write(**vars(parser.parse_args()))
