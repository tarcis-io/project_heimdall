"""Paired discovery audit. A recovered period is separate from depth fidelity."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from heimdall.core import CombinedCalibration, MorphologySearchConfig

from .discovery_data import JOBS, MISSES, PIN, PLAN
from .posterior import Row
from .recovery import ROOT
from .review_report import rate


def validate(rows: list[Row]) -> None:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Baseline mismatch {path}")
    products = json.loads((PIN / "products.json").read_text())
    for host in products:
        for f in host["files"]:
            if (
                sha256((ROOT.parent / f["path"]).read_bytes()).hexdigest()
                != f["sha256"]
            ):
                raise ValueError("Input digest changed")
    old_ids = {
        (x.get("mission", "Kepler"), x["id"])
        for v in ("v14_2", "v15", "v15_1")
        for x in json.loads((ROOT / v / "products.json").read_text())
    }
    new = {(x["mission"], x["id"]) for x in products[:20]}
    if old_ids & new or len(new) != 20:
        raise ValueError("Overlapping validation stars")
    prior = {
        (r["kind"], r["index"]): r
        for r in map(json.loads, (ROOT / "v15_1/trials.jsonl").read_text().splitlines())
        if r["width"] == 1
    }
    calibration = CombinedCalibration(
        MorphologySearchConfig(),
        tuple(json.loads((PIN / "calibration.json").read_text())),
    )
    if (
        tuple(r["maximum"] for r in rows if r["kind"] == "calibration")
        != calibration.maxima
    ):
        raise ValueError("Changed calibration population")
    for job, r in zip(JOBS, rows, strict=True):
        k, i = job
        if (r["kind"], r["index"]) != job:
            raise ValueError("Unexpected trial order")
        key = ("holdout", MISSES[i]) if k == "miss" else job
        if (
            k in ("miss", "pair", "three", "four", "shallow", "noise", "quarters")
            and key in prior
            and (r["before"] != prior[key]["after"] or r["name"] != prior[key]["name"])
        ):
            raise ValueError(f"Changed legacy selections {job}")
        if k in ("injection", "native") and r["name"] != products[i % 20]["name"]:
            raise ValueError("Unexpected target")
        if k != "calibration" and r["tail"] != calibration.tail(r["maximum"]):
            raise ValueError("Incorrect empirical tail")
        if not (
            r["after"] == sorted(set(r["after"]))
            and set(r["after"]) <= set(range(r["truth"]))
            and len(r["after"]) <= r["selected"] <= 5
            and len(r["attribution"]) == r["truth"]
            and r["preserved"]
            and r["additional"] == r["choices"].count("review")
        ):
            raise ValueError("Invalid selection or duplicate match")


def summary(rows: list[Row]) -> Row:
    n = len(rows)
    truth = sum(r["truth"] for r in rows)
    evidence = [a for r in rows for a in r["attribution"]]
    out: Row = dict(
        trials=n,
        selected=sum(r["selected"] for r in rows),
        additional=sum(r["additional"] for r in rows),
        detection=rate(sum(bool(r["selected"]) for r in rows), n),
        follow=rate(sum(bool(r["follow"]) for r in rows), n),
        choices=dict(Counter(s for r in rows for s in r["choices"])),
        stages=dict(Counter(a["stage"] for a in evidence)),
        shapes=dict(Counter(shape for a in evidence for shape in a["templates"])),
        significant_maximum=rate(
            sum(r["tail"] is not None and r["tail"] <= PLAN["alpha"] for r in rows), n
        ),
    )
    if truth:
        for k in ("before", "after"):
            out[k] = dict(
                signals=rate(sum(len(r[k]) for r in rows), truth),
                complete=rate(sum(len(r[k]) == r["truth"] for r in rows), n),
            )
        out["discovery"] = rate(sum(a["found"] for a in evidence), truth)
        out["shape_discovery"] = rate(
            sum(bool(a["templates"]) for a in evidence), truth
        )
        out["new_matches"] = sum(len(set(r["after"]) - set(r["before"])) for r in rows)
    return out


def cluster(rows: list[Row]) -> Row:
    """Resample entire stars, keeping before and after outcomes paired."""
    names = sorted({r["name"] for r in rows})
    counts = np.array(
        [
            [
                sum(len(r[k]) for r in rows if r["name"] == name)
                for k in ("before", "after")
            ]
            + [sum(r["truth"] for r in rows if r["name"] == name)]
            for name in names
        ]
    )
    samples = np.random.default_rng(PLAN["seed"]).integers(
        len(names), size=(PLAN["host_resamples"], len(names))
    )
    before, after, n = counts[samples].sum(axis=1).T
    return {
        k: np.quantile(x / n, [0.025, 0.975]).tolist()
        for k, x in (("before", before), ("after", after), ("gain", after - before))
    }


def transfers(rows: list[Row]) -> Row:
    cases = [r["transfer"] for r in rows if r["transfer"]]
    out: Row = dict(eligible=len(cases), modes=dict(Counter(v["mode"] for v in cases)))
    total = [v["total"] for v in cases if v["total"]]
    if total:
        out["total_loss"] = rate(
            sum(t["attenuation"] > 0.05 for t in total), len(total)
        )
    for key in ("fixed", "single", "joint"):
        data = [v[key] for v in cases if key in v and v[key]["coefficient"] is not None]
        if data:
            ratios = [d["coefficient"] for d in data]
            out[key] = dict(
                measured=len(data),
                unavailable=len(cases) - len(data),
                loss=rate(sum(v < 0.95 for v in ratios), len(data)),
                amplification=rate(sum(v > 1.05 for v in ratios), len(data)),
                median_bias=median(abs(1 - v) for v in ratios),
                median_shift_ppm=median(abs(d["baseline_shift_ppm"]) for d in data),
                median_jackknife_error=median(d["jackknife_error"] for d in data),
                central_loss=rate(sum(d["lost_fraction"] > 0 for d in data), len(data)),
            )
    return out


def report(directory: Path) -> Row:
    rows = list(map(json.loads, (directory / "trials.jsonl").read_text().splitlines()))
    validate(rows)
    groups = {k: [r for r in rows if r["kind"] == k] for k in PLAN["counts"]}
    cohorts = {k: summary(v) for k, v in groups.items()}
    real = groups["injection"]
    sub = {}
    for tag in ("central", "grazing", "Kepler", "TESS", "all"):
        subset = [r for r in real if tag == "all" or tag in r["tags"]]
        sub[tag] = dict(**summary(subset), cluster95=cluster(subset))
    multiples = groups["pair"] + groups["three"]
    synthetic = multiples + groups["shallow"] + groups["four"] + groups["noise"]
    shallow = [r for r in multiples if "shallow" in r["tags"]]
    red = [r for r in shallow if "red" in r["tags"]]
    transfer = transfers(multiples)
    selected = sum(r["selected"] for r in synthetic)
    metrics = dict(
        double=cohorts["pair"]["after"]["complete"]["rate"],
        triple=cohorts["three"]["after"]["complete"]["rate"],
        four=cohorts["four"]["after"]["complete"]["rate"],
        shallow=cohorts["shallow"]["after"]["complete"]["rate"],
        secondary=sum(1 in r["after"] for r in shallow) / len(shallow),
        red_secondary=sum(1 in r["after"] for r in red) / len(red),
        injection=sub["all"]["after"]["signals"]["rate"],
        grazing=sub["grazing"]["after"]["signals"]["rate"],
        discovery=sub["grazing"]["discovery"]["rate"],
        purity=sum(len(r["after"]) for r in synthetic) / selected,
        duplicates=sum(r["duplicates"] for r in synthetic) / selected,
        null_follow=cohorts["noise"]["follow"]["rate"],
        null_detection=cohorts["noise"]["detection"]["rate"],
        total_loss=transfer["total_loss"]["rate"],
        removal_loss=transfer["joint"]["loss"]["rate"],
        median_bias=transfer["joint"]["median_bias"],
        unsupported=sum(r["unsupported"] for r in rows),
    )
    gates = {k: metrics[k] >= v for k, v in PLAN["minimum"].items()}
    gates.update({k: metrics[k] <= v for k, v in PLAN["maximum"].items()})
    return dict(
        version=PLAN["version"],
        trials=len(rows),
        metrics=metrics,
        gates=gates,
        release=PLAN["automatic_release"] and all(gates.values()),
        cohorts=cohorts,
        holdout=sub,
        synthetic_transfer=transfer,
        real_transfer=transfers(real),
        stars={
            name: summary([r for r in real if r["name"] == name])
            for name in sorted({r["name"] for r in real})
        },
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = report(path)
    (path / "report.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(result["metrics"], result["gates"])
