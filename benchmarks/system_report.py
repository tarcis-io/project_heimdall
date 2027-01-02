"""Report development and independent recovery separately. Gates use fresh samples."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from .multisignal_data import JOBS as ORIGINAL
from .posterior import Row
from .recovery import ROOT
from .review_report import rate
from .system_data import PIN, PLAN
from .system_trials import ARMS


def validate(rows: list[Row]) -> None:
    for line in (PIN / "baseline.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed baseline {path}")
    old = {
        (r["kind"], r["index"]): r
        for r in map(json.loads, (ROOT / "v15/trials.jsonl").read_text().splitlines())
        if r["mode"] == "hybrid"
    }
    old_ids = {
        p["id"]
        for version in ("v14_2", "v15")
        for p in json.loads((ROOT / version / "products.json").read_text())
    }
    products = json.loads((PIN / "products.json").read_text())
    ids = {p["id"] for p in products[:10]}
    if len(ids) != 10 or old_ids & ids:
        raise ValueError("Holdout host leakage")
    for item in products:
        for file in item["files"]:
            if (
                sha256((ROOT.parent / file["path"]).read_bytes()).hexdigest()
                != file["sha256"]
            ):
                raise ValueError("Observation digest mismatch")
    for r, (job, width) in zip(rows, ARMS, strict=True):
        if (r["kind"], r["index"], r["width"]) != (*job, width):
            raise ValueError("Unexpected arm or order")
        if job in old:
            a = old[job]
            if (a["name"], a["matched"], len(a["periods"])) != (
                r["name"],
                r["before"],
                r["initial_count"],
            ):
                raise ValueError(f"Baseline mismatch {job}")
        if job[0] == "holdout" and r["name"] != products[job[1] % 10]["name"]:
            raise ValueError("Wrong holdout host")
        if not (
            sorted(x for x in r["assignments"] if x is not None)
            == r["after"]
            == sorted(set(r["after"]))
            and set(r["after"]) <= set(range(r["truth"]))
            and len(r["assignments"])
            == r["selected"]
            == r["initial_count"] + len(r["extras"])
            and sorted(set(r["before"])) == r["before"]
            and set(r["before"]) <= set(range(r["truth"]))
            and len(r["before"]) <= r["initial_count"]
            and sorted(set(r["follow"])) == r["follow"]
            and set(r["follow"]) <= set(range(r["selected"]))
            and 0 <= r["selected"] <= 5
            and 0 <= r["extra_searches"] <= 2
        ):
            raise ValueError("Invalid attribution or search budget")


def summary(rows: list[Row]) -> Row:
    n = len(rows)
    truth = sum(r["truth"] for r in rows)
    out: Row = dict(
        trials=n,
        selected=sum(r["selected"] for r in rows),
        any_detection=rate(sum(bool(r["selected"]) for r in rows), n),
        follow=rate(sum(bool(r["follow"]) for r in rows), n),
        extra_searches=sum(r["extra_searches"] for r in rows),
        baseline_searches=sum(r["iterations"] for r in rows),
        expanded=sum(len(r["expanded"]) for r in rows),
        unmatched_additions=sum(
            sum(x is None for x in r["assignments"][r["initial_count"] :]) for r in rows
        ),
        unmatched_per_trial=sum(r["selected"] - len(r["after"]) for r in rows) / n,
        additional=sum(len(r["extras"]) for r in rows),
        added_by_rank=dict(Counter(str(a["rank"]) for r in rows for a in r["extras"])),
        branches=dict(Counter(b["mode"] for r in rows for b in r["branches"])),
        reassessed=sum(r["reassessed"] for r in rows),
        detection_only=sum(r["detected_only"] for r in rows),
        duplicates=sum(r["duplicates"] for r in rows),
    )
    if truth:
        for key in ("before", "after"):
            out[key] = dict(
                signals=rate(sum(len(r[key]) for r in rows), truth),
                complete=rate(sum(len(r[key]) == r["truth"] for r in rows), n),
                partial=sum(0 < len(r[key]) < r["truth"] for r in rows),
            )
        out["searches_per_match"] = (
            (out["extra_searches"] + out["baseline_searches"])
            / sum(len(r["after"]) for r in rows)
            if any(r["after"] for r in rows)
            else None
        )
        out["gains"] = sum(len(set(r["after"]) - set(r["before"])) for r in rows)
        out["losses"] = sum(len(set(r["before"]) - set(r["after"])) for r in rows)
        out["matched_follow"] = rate(
            sum(r["assignments"][i] is not None for r in rows for i in r["follow"]),
            truth,
        )
        out["by_slot"] = {
            str(i): rate(
                sum(i in r["after"] for r in rows), sum(i < r["truth"] for r in rows)
            )
            for i in range(max(r["truth"] for r in rows))
        }
        out["legacy_reasons"] = dict(
            Counter(
                reason for r in rows for a in r["attribution"] for reason in a["legacy"]
            )
        )
        out["remaining_reasons"] = dict(
            Counter(
                reason
                for r in rows
                for a in r["attribution"]
                if a["slot"] not in r["after"]
                for reason in a["recovery"]
            )
        )
    transfers = [r["transfer"] for r in rows if r["transfer"]]
    if transfers:
        out["transfer"] = transfer(transfers)
    return out


def transfer(values: list[Row]) -> Row:
    return dict(
        attenuated=rate(sum(t["attenuation"] > 0.05 for t in values), len(values)),
        any_loss=rate(sum(t["lost_fraction"] > 0 for t in values), len(values)),
        median_bias_ppm=median(t["remaining_ppm"] - t["target_ppm"] for t in values),
    )


def report(directory: Path) -> Row:
    rows = list(map(json.loads, (directory / "trials.jsonl").read_text().splitlines()))
    validate(rows)
    main = [r for r in rows if r["width"] == 1]
    groups = {
        k: [r for r in main if r["kind"] == k]
        for k in sorted({r["kind"] for r in main})
    }
    cohorts = {k: summary(v) for k, v in groups.items()}
    fresh = groups["pair"] + groups["three"]
    systems = groups["double"] + groups["triple"]
    real = groups["holdout"]
    synthetic = fresh + groups["shallow"] + groups["four"] + groups["noise"]
    selected = sum(r["selected"] for r in synthetic)
    sub = {
        "old_shallow": summary(
            [r for r in groups["single"] if r["tags"][0] == "shallow"]
        )
    }
    for name, data in (("original", systems), ("fresh", fresh)):
        for tag in (
            "shallow",
            "resolved",
            "grazing",
            "overlap",
            "near_resonance",
            "red",
            "white",
        ):
            sub[name + "_" + tag] = summary([r for r in data if tag in r["tags"]])
        sub[name + "_red_shallow"] = summary(
            [r for r in data if "red" in r["tags"] and "shallow" in r["tags"]]
        )
    for tag in ("grazing", "central", "Kepler", "TESS"):
        sub[tag] = summary([r for r in real if tag in r["tags"]])
    for tag in ("red", "white"):
        sub[tag + "_noise"] = summary([r for r in groups["noise"] if tag in r["tags"]])
    sub["original_grazing_injection"] = summary(
        [r for r in groups["injection"] if r["index"] // 20 % 2]
    )
    paired = [r for r in rows if r["width"] == 3]
    alt = {
        m: transfer([t for r in paired for t in r["alternatives"] if t["mode"] == m])
        for m in sorted({t["mode"] for r in paired for t in r["alternatives"]})
    }
    metrics = dict(
        double=cohorts["pair"]["after"]["complete"]["rate"],
        triple=cohorts["three"]["after"]["complete"]["rate"],
        shallow=cohorts["shallow"]["after"]["complete"]["rate"],
        secondary=sub["fresh_shallow"]["by_slot"]["1"]["rate"],
        red_secondary=sub["fresh_red_shallow"]["by_slot"]["1"]["rate"],
        injection=cohorts["holdout"]["after"]["complete"]["rate"],
        grazing=sub["grazing"]["after"]["complete"]["rate"],
        purity=sum(len(r["after"]) for r in synthetic) / selected,
        preserved=sum(r["preserved"] for r in rows) / len(rows),
        duplicates=sum(r["duplicates"] for r in synthetic) / selected,
        null_follow=cohorts["noise"]["follow"]["rate"],
        attenuated=summary(fresh)["transfer"]["attenuated"]["rate"],
        unsafe=sum(r["unsupported"] for r in rows),
    )
    gates = {k: metrics[k] >= v for k, v in PLAN["minimum"].items()}
    gates.update({k: metrics[k] <= v for k, v in PLAN["maximum"].items()})
    return dict(
        version=PLAN["version"],
        trials=len(rows),
        replayed=len(ORIGINAL),
        cohorts=cohorts,
        subgroups=sub,
        metrics=metrics,
        gates=gates,
        holdout_stars={
            name: summary([r for r in real if r["name"] == name])
            for name in sorted({r["name"] for r in real})
        },
        beam=summary(paired),
        greedy=summary(groups["double"][: len(paired)]),
        alternatives=alt,
        release=PLAN["automatic_release"] and all(gates.values()),
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = report(path)
    (path / "report.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(data["metrics"], data["gates"])
