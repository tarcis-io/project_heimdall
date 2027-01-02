"""Pin the scientific outcome, including misses and unavailable transfers."""

import json
from pathlib import Path

import pytest

from benchmarks.weak_data import PIN, PRODUCTS, archive
from benchmarks.weak_report import report, validate
from benchmarks.weak_trials import trial
from heimdall.core import WeakCalibration, WeakSearchConfig


def test_verified_archive() -> None:
    assert len(PRODUCTS) == 40
    for i in range(len(PRODUCTS)):
        c, seconds = archive(i)
        assert len(c.times) > 2000 and seconds > 0
    archive.cache_clear()


def test_readiness(tmp_path: Path) -> None:
    result = report(PIN)
    assert result == json.loads((PIN / "report.json").read_text())
    assert not result["release"] and result["trials"] == 5680
    assert result["metrics"]["single"] == 373 / 400
    assert result["metrics"]["secondary"] == 305 / 400
    assert result["metrics"]["unsupported"] == 0
    assert result["metrics"]["total_loss"] == 82 / 300
    assert result["metrics"]["removal_loss"] == 15 / 300
    rows = list(map(json.loads, (PIN / "trials.jsonl").read_text().splitlines()))
    with pytest.raises(ValueError, match="reordered"):
        validate(rows[:-1])
    rows[-1]["hits"] = [-1]
    with pytest.raises(ValueError, match="matches"):
        validate(rows)
    (tmp_path / "trials.jsonl").write_text("")
    with pytest.raises(ValueError, match="reordered"):
        report(tmp_path)


def test_paired_transfer() -> None:
    stored = next(
        r
        for r in map(json.loads, (PIN / "trials.jsonl").read_text().splitlines())
        if r["kind"] == "transfer" and r["index"] == 1
    )
    maxima = json.loads((PIN / "calibration.json").read_text())
    cal = WeakCalibration(
        WeakSearchConfig(), tuple(maxima["maxima"]), tuple(maxima["residual"])
    )
    fresh = trial(("transfer", 1), cal)
    assert fresh["transfer"] == pytest.approx(stored["transfer"])
    assert fresh["hits"] == stored["hits"]
