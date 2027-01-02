"""Independent readiness decisions, always retaining unconditional denominators."""

from collections import Counter, defaultdict
from dataclasses import asdict
from statistics import median

from heimdall.core import (
    IntervalObservation,
    PopulationGoal,
    StudySplit,
    TimingReference,
    TransitCandidate,
)
from heimdall.engine import fit_scales

from .certify_bayes import PLAN
from .multisignal_trials import match
from .posterior import Row
from .study_report import Sample, diagnostics, estimate

STRATEGIES = ("global", "mission", "snr", "conditional", "empirical", "conformal")
SIMULATED = ("single", "multi", "primary", "null", "binary")


def planning() -> Row:
    result = {}
    for key, width in PLAN["precision"].items():
        p = (
            float(key.split("_")[1])
            if key.startswith("coverage")
            else PLAN["bounds"][key][1 if key == "null_detection" else 0]
        )
        goal = PopulationGoal(
            p,
            width,
            0.85 if key.startswith("coverage") else 1.0,
            0.8 if key.startswith("coverage") else 1.0,
            0.25,
        )
        result[key] = dict(
            **asdict(goal), eligible=goal.eligible, required=goal.required
        )
    return result


def gate(key: str, values: Sample) -> Row:
    middle = key in ("period", "duration")
    data = estimate(values, middle=middle, proportion=not middle)
    state = "inconclusive"
    if key in PLAN["bounds"] and data["hosts"] >= PLAN["minimum_hosts"]:
        low, high = PLAN["bounds"][key]
        a, b = data["ci"]
        if a >= low and b <= high:
            state = "passed"
        elif b < low or a > high:
            state = "failed"
    return dict(**data, state=state)


def decision(values: list[str]) -> str:
    if "failed" in values:
        return "failed"
    return "passed" if values and all(v == "passed" for v in values) else "inconclusive"


def attribution(r: Row, k: int, native: Row | None) -> Row:
    trace = r["trace"][k]
    candidates = trace["related"]
    exact = [p for p in candidates if p["factor"] == 1]
    same = [p for p in exact if p["epoch_offset"] < 0.5]
    alias = any(p["factor"] != 1 for p in candidates)
    x = r["orbits"][k]
    ref = TimingReference(x["period_days"], x["epoch_bjd_tdb"], r["durations"][k])
    coincident = None
    if native is not None:
        coincident = bool(
            match([TransitCandidate(**c) for c in native["candidates"]], (ref,))
        )
    if k in r["matches"]:
        cause = "recovered"
    elif k in r["stages"]["refinement"]:
        cause = "retention"
    elif k in r["stages"]["extracted"]:
        cause = (
            "outside_rank_budget"
            if same and min(p["rank"] for p in same) > 3
            else "refinement"
        )
    elif exact and not same:
        cause = "epoch_mismatch"
    elif alias:
        cause = "harmonic"
    elif k in r["stages"]["period_peak"]:
        cause = "extraction"
    else:
        cause = "no_top_peak"
    return dict(
        reference=k,
        cause=cause,
        alias=alias,
        native_coincidence=coincident,
        native_retained=native["retained"] if native else None,
        best_rank=min((g["rank"] for g in trace["grids"]), default=None),
    )


def detection(rows: list[Row]) -> Row:
    rates: dict[str, Sample] = defaultdict(list)
    reasons: dict[str, Counter[str]] = defaultdict(Counter)
    native = {r["host"]: r for r in rows if r["kind"] == "native"}
    audit: Row = {}
    factors: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        host, kind = r["host"], r["kind"]
        if kind == "native":
            rates["catalog"].extend(
                (host, float(i in r["matches"])) for i in r["stages"]["available"]
            )
        if kind == "null":
            rates["null_detection"].append((host, float(r["retained"] > 0)))
            rates["null_follow"].append((host, float(r["follow"] > 0)))
        if kind in SIMULATED:
            rates["purity"].extend(
                (host, float(i < len(r["matches"]))) for i in range(r["retained"])
            )
        if not r["orbits"]:
            continue
        if kind == "multi":
            rates["complete"].append(
                (host, float(len(r["matches"]) == r["references"]))
            )
        for err in r["errors"]:
            for key in ("duration", "period"):
                rates[key].append((host, err[key + "_error"]))
        for k, x in enumerate(r["orbits"]):
            point = host, float(k in r["matches"])
            d = r["sensitivity"][k]
            band = d["band"]
            attr = attribution(r, k, native.get(host))
            audit.setdefault(r["key"], []).append(attr)
            tags = [
                kind,
                band,
                "all",
                "sparse" if r["events"][k] < 4 else "dense",
                f"duration_{'long' if r['durations'][k] >= 6 else 'short'}",
            ]
            if kind == "real":
                tags.extend(
                    [
                        r["mission"],
                        r["mission"] + "_" + band,
                        "native_signal" if attr["native_retained"] else "native_empty",
                    ]
                )
            if kind == "multi":
                tags.extend(
                    [
                        "near_resonance" if r["axes"]["resonant"] else "nonresonant",
                        "overlap" if r["axes"]["overlap"] else "separated",
                    ]
                )
            for name, active in (
                ("grazing", x["impact"] + x["radius_ratio"] >= 1),
                ("shallow", x["radius_ratio"] ** 2 <= 0.0005 and k == 0),
                ("secondary", k > 0),
            ):
                if active:
                    tags.append("all_" + name)
                    if band in ("moderate", "high"):
                        tags.append(name)
            for tag in tags:
                rates[tag].append(point)
                reasons[tag][attr["cause"]] += 1
            if d.get("transmission") is not None:
                factors[band].append(d["transmission"])
    return dict(
        rates={k: gate(k, v) for k, v in sorted(rates.items())},
        losses=reasons,
        attribution=audit,
        median_transmission={k: median(v) for k, v in factors.items()},
    )


def interval_summary(values: list[IntervalObservation]) -> Row | None:
    if not values:
        return None
    level = values[0].level
    return dict(
        **diagnostics(values),
        coverage=gate(
            f"coverage_{level}",
            [(x.host, float(x.low <= x.truth <= x.high)) for x in values],
        ),
    )


def calibration(rows: list[Row], split: StudySplit) -> Row:
    """Call separately per population. Use only calibration hosts for fitting."""
    groups: dict[str, list[IntervalObservation]] = defaultdict(list)
    denominator = sum(len(r["matches"]) for r in rows if r["split"] == split)
    for r in rows:
        if r["split"] not in (StudySplit.CALIBRATION, split):
            continue
        for b in r["bands"]:
            v = IntervalObservation(
                r["host"],
                StudySplit(r["split"]),
                r["mission"] if r["kind"] == "real" else "simulation",
                **{k: a for k, a in b.items() if k != "reference"},
            )
            groups[f"{v.parameter}/{v.method}/{v.level}"].append(v)
    result: Row = {}
    for key, data in sorted(groups.items()):
        train = [x for x in data if x.split == StudySplit.CALIBRATION]
        test = [x for x in data if x.split == split]
        methods: Row = {}
        for strategy in STRATEGIES:
            models = fit_scales(train, strategy, minimum=PLAN["minimum_hosts"])
            original = []
            adjusted = []
            for x in test:
                for model in models:
                    if (new := model.apply(x)) is not None:
                        original.append(x)
                        adjusted.append(new)
                        break
            methods[strategy] = dict(
                abstained=len(test) - len(adjusted),
                raw_paired=interval_summary(original),
                adjusted=interval_summary(adjusted),
                models=[
                    dict(
                        version=m.version,
                        training_hash=m.training_hash,
                        scope=m.group,
                        scale=m.factor,
                    )
                    for m in models
                ],
            )
        result[key] = dict(
            matched=denominator,
            available=len(test),
            training_hosts=len({x.host for x in train}),
            raw=interval_summary(test),
            strategies=methods,
        )
    return result


def posterior(rows: list[Row]) -> Row:
    results: Row = {}
    for method in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == method and not r.get("unavailable")]
        final = [r["attempts"][-1] for r in group]
        eligible = [r for r in group if r["converged"]]
        scores: dict[str, Sample] = defaultdict(list)
        for row in eligible:
            for i, p in enumerate(row["parameters"]):
                if e := p["estimate"]:
                    for level, lo, hi in e["intervals"]:
                        scores[f"{e['name']}/{level}"].append(
                            (str(row["case"]), float(lo <= row["truth"][i] <= hi))
                        )
        efficiency = [
            a["ess_per_second"] for a in final if a["ess_per_second"] is not None
        ]
        results[method] = dict(
            convergence=gate(
                "convergence", [(str(r["case"]), float(r["converged"])) for r in group]
            ),
            by_geometry={
                g: dict(
                    converged=sum(r["group"] == g for r in eligible),
                    total=sum(r["group"] == g for r in group),
                )
                for g in sorted({r["group"] for r in group})
            },
            failures=Counter(reason for a in final for reason in a["failures"]),
            median_ess_per_second=median(efficiency) if efficiency else None,
            total_seconds=sum(a["seconds"] for r in group for a in r["attempts"]),
            predictive=sum(bool(a["predictive"]) for a in final),
            sbc=[
                [v / r["rank_size"] for v in r["ranks"]]
                for r in eligible
                if "ranks" in r
            ],
            conditional_coverage={
                k: gate("coverage_" + k.split("/")[1], v) for k, v in scores.items()
            },
        )
    return results
