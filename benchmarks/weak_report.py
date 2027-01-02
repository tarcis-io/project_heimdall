"""Rebuild the readiness decision from ordered, offline Phase 15.3 trials."""

import json
import sys
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from .posterior import Row
from .recovery import ROOT
from .review_report import rate
from .weak_comparison import CASES
from .weak_data import JOBS, PIN, PLAN, PRODUCTS, REPLAY


def validate(rows: list[Row]) -> None:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed baseline {path}")
    old = {
        (r.get("mission", "Kepler"), r["id"])
        for version in ("v14_2", "v15", "v15_1", "v15_2")
        for r in json.loads((ROOT / version / "products.json").read_text())
    }
    stars = {(r["mission"], r["id"]) for r in PRODUCTS}
    if stars & old or Counter(m for m, _ in stars) != {"TESS": 20, "Kepler": 20}:
        raise ValueError("Invalid holdout")
    for item in PRODUCTS:
        if (
            sha256((ROOT.parent / item["path"]).read_bytes()).hexdigest()
            != item["sha256"]
        ):
            raise ValueError("Changed FITS")
    if [(r["kind"], r["index"]) for r in rows] != list(JOBS):
        raise ValueError("Missing or reordered trials")
    for r in rows:
        if not all(
            isfinite(v) and v >= 0 for v in (r["maximum"], r.get("residual", 0))
        ):
            raise ValueError("Invalid null score")
        if r["kind"] in ("calibration", "peer_null"):
            continue
        if (
            r["hits"] != sorted(set(r["hits"]))
            or not set(r["hits"]) <= set(range(r["truth"]))
            or len(r["hits"]) > r["reviews"]
            or r["reviews"] != r["reasons"].get("review", 0)
        ):
            raise ValueError("Invalid matches")
        if r["kind"] == "replay" and r["baseline"] != REPLAY[r["index"]]["after"]:
            raise ValueError("Changed paired baseline")
        if (
            r["kind"] in ("injection", "native")
            and r["tags"][1] != PRODUCTS[r["index"] % 40]["id"]
        ):
            raise ValueError("Wrong host")


def recovery(group: list[Row]) -> Row:
    return rate(sum(r["truth"] - 1 in r["hits"] for r in group), len(group))


def complete(group: list[Row]) -> Row:
    return rate(sum(len(r["hits"]) == r["truth"] for r in group), len(group))


def holdout(group: list[Row]) -> Row:
    stars = sorted({r["tags"][1] for r in group})
    rates = [recovery([r for r in group if r["tags"][1] == s])["rate"] for s in stars]
    draws = (
        np.random.default_rng(PLAN["seed"])
        .choice(rates, (2000, len(rates)))
        .mean(axis=1)
    )
    return dict(
        **recovery(group),
        stars=len(stars),
        host95=np.quantile(draws, [0.025, 0.975]).tolist(),
        unmatched=sum(r["reviews"] - len(r["hits"]) for r in group),
    )


def fidelity(group: list[Row]) -> Row:
    data = [r["transfer"] for r in group]
    out: Row = {}
    for step in (
        "raw",
        "normalization",
        "detrending",
        "fixed_trend",
        "original",
        "fixed",
        "blind",
        "total",
        "masked",
        "joint",
        "blind_depth",
        "physical",
    ):
        ratios = [t[step] for t in data if step in t]
        if not ratios:
            raise ValueError(f"No measurements for {step}")
        out[step] = dict(
            unavailable=len(group) - len(ratios),
            loss=rate(sum(v < 0.95 for v in ratios), len(ratios)),
            amplification=rate(sum(v > 1.05 for v in ratios), len(ratios)),
            median=median(ratios),
            absolute=median(abs(v - 1) for v in ratios),
        )
    out["mask_loss"] = rate(
        sum(t.get("lost", 0) > 0 for t in data), sum("lost" in t for t in data)
    )
    out["interval95"] = rate(
        sum(t.get("covered", False) for t in data), sum("covered" in t for t in data)
    )
    out["joint_bias_ppm"] = median(t["bias_ppm"] for t in data if "bias_ppm" in t)
    out["primary_disagreement"] = sum(t["on_primary"] != t["off_primary"] for t in data)
    return out


def paired(group: list[Row]) -> Row:
    # This is a paired replacement diagnostic. No truth-dependent union of lists.
    return dict(
        baseline=sum(len(r["baseline"]) for r in group),
        retained=sum(len(set(r["baseline"]) & set(r["hits"])) for r in group),
        lost=sum(len(set(r["baseline"]) - set(r["hits"])) for r in group),
        new=sum(len(set(r["hits"]) - set(r["baseline"])) for r in group),
    )


def comparison(directory: Path, groups: dict[str, list[Row]]) -> Row:
    control = json.loads((directory / "diagonal.json").read_text())
    if (
        len(control["maxima"]) != len(groups["calibration"])
        or len(control["residual"]) != len(groups["peer_null"])
        or [(r["kind"], r["index"]) for r in control["rows"]] != CASES
    ):
        raise ValueError("Incomplete diagonal comparison")
    out: Row = {}
    for k in ("noise", "single", "secondary", "tertiary"):
        diagonal = [r for r in control["rows"] if r["kind"] == k]
        original = groups[k]
        if k == "noise":
            out[k] = dict(
                diagonal=sum(r["reviews"] > 0 for r in diagonal),
                whitened=sum(r["reviews"] > 0 for r in original),
            )
            continue
        for label in ("red", "white", "all"):
            pairs = [
                (a["truth"] - 1 in b["hits"], a["truth"] - 1 in a["hits"])
                for a, b in zip(original, diagonal, strict=True)
                if label == "all" or label in a["tags"]
            ]
            out[k + "_" + label] = dict(
                diagonal=sum(a for a, b in pairs),
                whitened=sum(b for a, b in pairs),
                gained=pairs.count((False, True)),
                lost=pairs.count((True, False)),
                total=len(pairs),
            )
    return out


def report(directory: Path) -> Row:
    rows = list(map(json.loads, (directory / "trials.jsonl").read_text().splitlines()))
    validate(rows)
    groups = {k: [r for r in rows if r["kind"] == k] for k in PLAN["counts"]}
    real = groups["injection"]
    transfers = fidelity(groups["transfer"])
    cohorts: Row = {}
    synthetic = []
    for name in (
        "single",
        "secondary",
        "tertiary",
        "four",
        "transfer",
        "residual",
        "noise",
    ):
        g = groups[name]
        synthetic.extend(g)
        info: Row = dict(
            reviews=sum(r["reviews"] for r in g),
            unmatched=sum(r["reviews"] - len(r["hits"]) for r in g),
        )
        if name != "noise":
            info.update(complete=complete(g), last=recovery(g))
            for tag in sorted({t for r in g for t in r["tags"]}):
                info[tag] = recovery([r for r in g if tag in r["tags"]])
        cohorts[name] = info
    archive = {
        tag: holdout([r for r in real if tag == "all" or tag in r["tags"]])
        for tag in ("all", "central", "grazing", "shallow", "Kepler", "TESS")
    }
    metrics = dict(
        single=cohorts["single"]["last"]["rate"],
        secondary=cohorts["secondary"]["last"]["rate"],
        red_single=cohorts["single"]["red"]["rate"],
        red_secondary=cohorts["secondary"]["red"]["rate"],
        injection=archive["all"]["rate"],
        grazing=archive["grazing"]["rate"],
        double=cohorts["secondary"]["complete"]["rate"],
        triple=cohorts["tertiary"]["complete"]["rate"],
        four=cohorts["four"]["complete"]["rate"],
        purity=sum(len(r["hits"]) for r in synthetic)
        / max(1, sum(r["reviews"] for r in synthetic)),
        noise_detection=sum(r["reviews"] > 0 for r in groups["noise"])
        / len(groups["noise"]),
        # The search has no follow-up route. Check that the recorded decisions
        # never exercise such a route if it is introduced later.
        noise_follow=sum("follow_up" in r["reasons"] for r in groups["noise"])
        / len(groups["noise"]),
        total_loss=transfers["total"]["loss"]["rate"],
        removal_loss=transfers["blind"]["loss"]["rate"],
        median_bias=transfers["blind"]["absolute"],
        unsupported=sum(r.get("unsupported", 0) for r in rows),
    )
    gates = {k: metrics[k] >= v for k, v in PLAN["minimum"].items()}
    gates.update({k: metrics[k] <= v for k, v in PLAN["maximum"].items()})
    strata = {}
    weak = groups["single"] + groups["secondary"] + groups["tertiary"]
    for field, cut in (("snr", 10), ("depth_ppm", 450), ("events", 8), ("duration", 3)):
        strata[field] = dict(
            cut=cut,
            below=recovery([r for r in weak if r[field] < cut]),
            above_or_equal=recovery([r for r in weak if r[field] >= cut]),
        )
    replay = groups["replay"]
    return dict(
        version=PLAN["version"],
        trials=len(rows),
        comparison=comparison(directory, groups),
        residual_false_alarm=rate(
            sum(r["reviews"] > len(r["hits"]) for r in groups["residual"]),
            len(groups["residual"]),
        ),
        null_rate=rate(
            sum(r["reviews"] > 0 for r in groups["noise"]), len(groups["noise"])
        ),
        cohorts=cohorts,
        metrics=metrics,
        gates=gates,
        release=False,
        transfer=transfers,
        holdout=archive,
        strata=strata,
        native_reviews=sum(r["reviews"] for r in groups["native"]),
        multi_observation=[
            dict(target=r["tags"][0], hits=r["hits"], truth=r["truth"])
            for r in groups["multiple"]
        ],
        replay={
            k: paired([r for r in replay if r["cohort"] == k])
            for k in ("shallow", "pair", "three")
        },
    )


def rebuild(directory: Path) -> None:
    summary = report(directory)
    rows = list(map(json.loads, (directory / "trials.jsonl").read_text().splitlines()))
    null = dict(
        maxima=[r["maximum"] for r in rows if r["kind"] == "calibration"],
        residual=[r["residual"] for r in rows if r["kind"] == "peer_null"],
    )
    for name, obj in (("report", summary), ("calibration", null)):
        (directory / f"{name}.json").write_text(
            json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]))
