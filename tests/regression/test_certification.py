"""Frozen campaign integrity and live, blind FITS replay for both missions."""

import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.certify_bayes import PIN
from benchmarks.certify_inputs import LEGACY, block, design, freeze, frozen, population
from benchmarks.certify_metrics import calibration, decision, gate, planning
from benchmarks.certify_report import read_bayes, read_campaign, summarise
from benchmarks.certify_run import evaluate, execute
from benchmarks.posterior import Row
from benchmarks.recovery import ROOT
from heimdall.core import StudySplit, canonical, digest

MANIFEST = PIN / "products.json"


@pytest.mark.parametrize(
    ("host", "index", "events"), [("Kepler:10468940", 1, 62), ("TESS:167011368", 5, 14)]
)
def test_fits_replay(host: str, index: int, events: int) -> None:
    recipe = next(
        r
        for r in design("pilot", MANIFEST)
        if (r.job.host, r.job.kind, r.job.index) == (host, "real", index)
    )
    row = evaluate(recipe)
    assert row["matches"] == [0] and row["events"] == [events]
    assert row["errors"][0]["period_error"] < 0.001
    sensitivity = row["sensitivity"][0]
    assert sensitivity["band"] == "high"
    assert sensitivity["instantaneous_ppm"] >= sensitivity["integrated_ppm"] > 0
    assert 0 < sensitivity["effective_samples"] <= sensitivity["samples"]
    assert sensitivity["correlated_snr"] <= sensitivity["white_snr"]
    assert row["trace"][0]["grids"]
    assert row["trace"][0]["related"]


def test_manifest_and_holdout(tmp_path: Path) -> None:
    frozen()
    jobs = design("pilot", MANIFEST)
    assert Counter(j.job.split for j in jobs if j.job.kind == "native") == {
        StudySplit.DEVELOPMENT: 2,
        StudySplit.CALIBRATION: 2,
        StudySplit.VALIDATION: 2,
    }
    assert not any(r.job.split == StudySplit.HOLDOUT for r in jobs)
    assert all(
        r.job.split == StudySplit.DEVELOPMENT
        for r in design("offline", LEGACY)
        if r.job.product
    )
    with pytest.raises(ValueError, match="inspected"):
        design("extended", MANIFEST)
    with pytest.raises(ValueError, match="pilot"):
        design("pilot", LEGACY)
    products = json.loads(MANIFEST.read_text())
    assert {(x["mission"], x["window"]) for x in products} == {
        ("Kepler", 3),
        ("Kepler", 4),
        ("TESS", 2),
        ("TESS", 3),
    }
    for product in products:
        assert (
            sha256((ROOT.parent / product["path"]).read_bytes()).hexdigest()
            == product["sha256"]
        )
    # Rebuild an archive entry offline using the original verified adapter cache.
    entry = products[0]
    path = ROOT.parent / entry["path"]
    request = tmp_path / "request.json"
    request.write_text(canonical([dict(entry, filename=path.name)]))
    output = tmp_path / "manifest.json"
    freeze(request, output, path.parent)
    assert json.loads(output.read_text())[0]["sha256"] == entry["sha256"]
    with pytest.raises(FileExistsError):
        freeze(request, output, path.parent)


@pytest.mark.parametrize("n", [6, 10, 20])
def test_balance(n: int) -> None:
    a = block("TESS:1", n)
    assert a == block("TESS:1", n) and a != block("TESS:2", n)
    for i, levels in enumerate((2, 3, 3, 5, 4, 3, 2, 2)):
        counts = Counter(row[i] for row in a)
        assert (
            len(counts) == levels and max(counts.values()) - min(counts.values()) <= 1
        )


@pytest.mark.parametrize("tier", ["offline", "pilot"])
def test_frozen_decisions(tier: str) -> None:
    path = PIN / tier
    _, rows = read_campaign(path, None, False)
    posterior = read_bayes(path, tier)
    report = json.loads((path / "report.json").read_text())
    assert report["ledger"] == digest(canonical(rows))
    assert report["posterior"] == digest(canonical(posterior))
    assert not report["holdout"] and not report["release"]
    rebuilt = summarise(rows, posterior)
    assert rebuilt["readiness"] == report["readiness"]
    assert rebuilt["readiness"]["engineering"] == "passed"
    assert rebuilt["cohorts"] == report["cohorts"]
    assert (
        rebuilt["populations"]["archive"]["losses"]
        == report["populations"]["archive"]["losses"]
    )
    if tier == "pilot":
        assert rebuilt["cohorts"]["real"]["matches"] == 21
        assert rebuilt["operations"]["repeated"] == 6
        assert len(posterior) == 30
    else:
        assert rebuilt["cohorts"]["real"]["references"] == 96
    with pytest.raises(ValueError, match="leakage"):
        summarise([*rows, dict(rows[0], split="holdout")], posterior)


def test_certification_policy() -> None:
    assert planning()["coverage_0.68"]["eligible"] == 335
    assert decision(["inconclusive", "passed"]) == "inconclusive"
    assert decision(["inconclusive", "failed"]) == "failed"
    assert gate("high", [("one", 1.0)] * 1000)["state"] == "inconclusive"
    assert gate("high", [(str(i), 1.0) for i in range(100)])["state"] == "passed"
    assert gate("high", [(str(i), 0.0) for i in range(100)])["state"] == "failed"
    rows: list[Row] = [
        dict(
            kind="real",
            mission="Kepler" if i < 31 else "TESS",
            host=str(i),
            matches=[0],
            split="calibration" if i < 30 else "validation",
            bands=[
                dict(
                    snr=20,
                    parameter="depth",
                    method="student",
                    level=0.9,
                    center=10,
                    low=9,
                    high=11,
                    truth=12,
                )
            ],
        )
        for i in range(32)
    ]
    data = calibration(rows, StudySplit.VALIDATION)["depth/student/0.9"]
    assert data["raw"]["covered"] == 0
    assert data["strategies"]["conformal"]["adjusted"]["covered"] == 2
    assert data["strategies"]["mission"]["abstained"] == 1


def test_input_corruption_is_not_cached(tmp_path: Path) -> None:
    recipe = design("pilot", MANIFEST)[0]
    item = recipe.job.product
    assert item
    corrupted = replace(
        recipe,
        job=replace(
            recipe.job,
            product=dict(item, files=[dict(item["files"][0], sha256="broken")]),
        ),
    )
    with pytest.raises(ValueError, match="checksum"):
        population(corrupted)
    assert "error" in execute(corrupted, root="bad", directory=tmp_path)
    assert not list(tmp_path.iterdir())


def test_loss_attribution() -> None:
    from benchmarks.certify_metrics import attribution

    row: Row = dict(
        orbits=[dict(period_days=2, epoch_bjd_tdb=2457001.0)],
        durations=[2.0],
        matches=[],
        trace=[dict(related=[], grids=[dict(rank=8), dict(rank=2)])],
        stages=dict(refinement=[], extracted=[], period_peak=[]),
    )
    native = dict(
        candidates=[
            dict(period_days=2, epoch_bjd_tdb=2457001.0, fractional_depth=0.001)
        ],
        retained=1,
    )
    a = attribution(row, 0, native)
    assert a["cause"] == "no_top_peak" and a["native_coincidence"]
    assert a["best_rank"] == 2
    peak = dict(factor=2.0, epoch_offset=0.0, rank=5)
    row["trace"][0]["related"].append(peak)
    assert attribution(row, 0, None)["cause"] == "harmonic"
    peak.update(factor=1.0, epoch_offset=1.0)
    assert attribution(row, 0, None)["cause"] == "epoch_mismatch"
    peak.update(epoch_offset=0.0)
    row["stages"]["extracted"] = [0]
    assert attribution(row, 0, None)["cause"] == "outside_rank_budget"
    row["stages"]["refinement"] = [0]
    assert attribution(row, 0, None)["cause"] == "retention"
    row["matches"] = [0]
    assert attribution(row, 0, None)["cause"] == "recovered"


def test_pilot_sbc() -> None:
    data = json.loads((PIN / "pilot/sbc.json").read_text())
    report = json.loads((PIN / "pilot/report.json").read_text())
    assert report["supplement"]["checksum"] == digest(canonical(data))
    assert len(data["development"]) == 2
    assert {r["host"] for r in data["development"]} == {
        j.job.host
        for j in design("pilot", MANIFEST)
        if j.job.split == StudySplit.DEVELOPMENT
    }
    assert len({r["case"] for r in data["draws"]}) == 20
    for method, item in data["summary"].items():
        trials = [r for r in data["draws"] if r["method"] == method]
        assert len(trials) == item["trials"] == 20
        assert item["converged"] == sum(r["converged"] for r in trials)
        assert all(sum(h.values()) == item["ranked"] for h in item["histograms"])


def test_frozen_artifacts() -> None:
    for entry in (PIN / "results.sha256").read_text().splitlines():
        checksum, path = entry.split()
        assert sha256((ROOT.parent / path).read_bytes()).hexdigest() == checksum
