"""Replay independent FITS injections and check the complete frozen ledger."""

import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.posterior import Row
from benchmarks.recovery import ROOT
from benchmarks.study_inputs import PIN, PLAN, inventory, schedule, verify
from benchmarks.study_report import decision, estimate, summary, validate
from benchmarks.study_run import execute
from benchmarks.study_trials import trial
from heimdall.core import StudySplit, canonical, digest

MANIFEST = PIN / "products.json"


@pytest.mark.parametrize(
    ("index", "host", "events"), [(1, "Kepler:11718144", 25), (14, "TESS:51912400", 16)]
)
def test_fits_injection(index: int, host: str, events: int) -> None:
    job = next(
        j
        for j in schedule("offline", MANIFEST)
        if j.kind == "real" and j.index == index
    )
    assert job.host == host
    result = trial(job)
    assert result["matches"] == [0] and result["events"] == [events]
    assert result["errors"][0]["period_error"] < 0.001
    assert result["stages"]["physical"] == [0]
    assert {b["level"] for b in result["bands"] if b["parameter"] == "depth"} == {
        0.68,
        0.9,
        0.95,
    }
    assert result["unsupported"] == 0


def test_inventory() -> None:
    verify()
    products = json.loads(MANIFEST.read_text())
    stars = inventory(products)
    assert inventory(products[::-1]) == stars
    assert Counter((s["host"].split(":")[0], s["split"]) for s in stars) == {
        (m, split): 2 for m in ("Kepler", "TESS") for split in StudySplit
    }
    for f in products:
        assert sha256((ROOT.parent / f["path"]).read_bytes()).hexdigest() == f["sha256"]
    assert len(inventory([*products, dict(products[0], sha256="other")])) == 16
    with pytest.raises(ValueError, match="duplicate"):
        inventory(products * 2)
    with pytest.raises(ValueError, match="Previously"):
        inventory([dict(products[0], id="10666592")])
    with pytest.raises(ValueError, match="independent"):
        schedule("full", MANIFEST)


def test_report() -> None:
    metadata = json.loads((PIN / "metadata.json").read_text())
    jobs = schedule("offline", MANIFEST)
    assert metadata["protocol"] == PLAN
    assert metadata["dataset"] == digest(canonical([asdict(j) for j in jobs]))
    rows = list(map(json.loads, (PIN / "trials.jsonl").read_text().splitlines()))
    validate(rows, jobs, metadata)
    with pytest.raises(ValueError, match="reordered"):
        validate(rows[::-1], jobs, metadata)
    with pytest.raises(ValueError, match="Incompatible"):
        validate([dict(rows[0], matches=[0, 0]), *rows[1:]], jobs, metadata)
    report = json.loads((PIN / "report.json").read_text())
    assert report.pop("ledger") == digest(canonical(rows))
    assert report.pop("study") == digest(canonical(metadata))
    # Recompute the scientific conclusions from the frozen per-trial evidence.
    rebuilt = summary(rows)
    for key in (
        "cohorts",
        "checks",
        "matrix",
        "deep",
        "gates",
        "controls",
        "comparisons",
    ):
        assert rebuilt[key] == report[key]
    assert rebuilt["checks_passed"] and not rebuilt["release"]
    assert rebuilt["cohorts"]["real"]["matched"] == 8
    for group in rebuilt["uncertainty"].values():
        for val in group.values():
            assert all(m["adjusted"] is None for m in val["methods"].values())
    assert all(
        v["state"] == "inconclusive"
        for d in rebuilt["gates"].values()
        for v in d.values()
    )


def test_cluster_decisions() -> None:
    assert decision("real", estimate([("same", 1.0)] * 200)) == "inconclusive"
    assert decision("real", estimate([(str(i), 1.0) for i in range(50)])) == "passed"
    assert decision("real", estimate([(str(i), 0.0) for i in range(50)])) == "failed"
    assert decision("real", dict(hosts=100, ci=[0.8, 0.9])) == "inconclusive"


def test_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = schedule("offline", MANIFEST)[0]

    def fail(*args: object) -> None:
        raise ArithmeticError("failed trial")

    monkeypatch.setattr("benchmarks.study_run.trial", fail)
    assert "error" in execute(
        job, root="a", directory=tmp_path, resume=True, offline=True
    )
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr("benchmarks.study_run.trial", lambda *_: dict(state="ok"))
    success = execute(job, root="a", directory=tmp_path, resume=True, offline=True)
    monkeypatch.setattr("benchmarks.study_run.trial", fail)
    assert (
        execute(job, root="a", directory=tmp_path, resume=True, offline=True) == success
    )
    assert "error" in execute(
        job, root="b", directory=tmp_path, resume=True, offline=True
    )


def test_study_tiers(tmp_path: Path) -> None:
    # Exercise the larger schedulers without downloading a survey or running fits.
    path = tmp_path / "inventory.json"
    for tier in ("extended", "full"):
        budget = PLAN["tiers"][tier]
        products = [
            dict(
                mission=("Kepler", "TESS")[i % 2],
                id=str(9000000000 + i),
                sha256=digest(str(i)),
                noise_ppm=i,
            )
            for i in range(budget["stars"])
        ]
        path.write_text(json.dumps(products))
        jobs = schedule(tier, path)
        counts = Counter(j.kind for j in jobs)
        assert counts["native"] == budget["stars"]
        assert all(
            counts[k] == budget[k]
            for k in ("real", "single", "multi", "null", "binary")
        )
        assert sum(j.deep for j in jobs) == budget["deep"]
        assert len({j.host for j in jobs}) == len({(j.host, j.split) for j in jobs})
    path.write_text(json.dumps(products + json.loads(MANIFEST.read_text())))
    with pytest.raises(ValueError, match="offline"):
        schedule("full", path)


def test_calibration_on_independent_stars() -> None:
    from benchmarks.study_report import uncertainty

    rows: list[Row] = [
        dict(
            host=str(i),
            split="calibration" if i < 30 else "holdout",
            kind="real",
            mission="Kepler" if i != 31 else "TESS",
            matches=[0],
            orbits=[{}],
            bands=[
                dict(
                    reference=0,
                    parameter="depth",
                    method="event",
                    level=0.9,
                    snr=12.0,
                    center=300.0,
                    low=290.0,
                    high=310.0,
                    truth=320.0,
                )
            ],
        )
        for i in range(32)
    ]
    group = uncertainty(rows)["depth/event/0.9"]["holdout"]
    assert group["raw"]["covered"] == 0
    methods = group["methods"]
    assert methods["conformal"]["adjusted"]["covered"] == 2
    assert methods["mission"]["abstained"] == 1
    assert methods["mission"]["paired_raw"]["count"] == 1
    assert methods["mission"]["adjusted"]["width"] == 40
