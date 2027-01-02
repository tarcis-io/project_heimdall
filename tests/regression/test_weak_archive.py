"""Recompute blind searches on previously unused Kepler and TESS stars."""

import json

import pytest

from benchmarks.weak_data import PIN
from benchmarks.weak_trials import trial
from heimdall.core import WeakCalibration, WeakSearchConfig


@pytest.mark.parametrize(
    ("index", "target", "hits"),
    [(80, "5942949", [0]), (20, "167793961", [0]), (60, "167793961", [])],
)
def test_weak_archive(index: int, target: str, hits: list[int]) -> None:
    rows = list(map(json.loads, (PIN / "trials.jsonl").read_text().splitlines()))
    cal = WeakCalibration(
        WeakSearchConfig(),
        tuple(r["maximum"] for r in rows if r["kind"] == "calibration"),
        tuple(r["residual"] for r in rows if r["kind"] == "peer_null"),
    )
    stored = next(r for r in rows if r["kind"] == "injection" and r["index"] == index)
    actual = trial(("injection", index), cal)
    assert actual["tags"][1] == target
    assert actual["hits"] == stored["hits"] == hits
    assert actual["maximum"] == pytest.approx(stored["maximum"], rel=1e-6)
    assert actual["branches"] == stored["branches"]
    assert actual["unsupported"] == 0
