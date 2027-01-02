"""Reproduce the frozen report and search two actual quarters blind."""

import json
from dataclasses import asdict

import pytest

from benchmarks.science_inputs import PIN, sample
from benchmarks.science_report import summary, validate
from benchmarks.science_trials import CFG, score
from heimdall.engine import SciencePipeline, search_adaptive
from heimdall.worker import load_science


def test_multi_quarter() -> None:
    case = sample("multiple-22")
    pipe = SciencePipeline(CFG)
    prepared = pipe.prepare(case.products[0], *case.products[1:])
    result = pipe.run(prepared)
    assert len(json.loads(result.observations)) == 2
    assert score(case, result)["matches"] == [0, 2]
    direct = search_adaptive(prepared.curve)
    assert [asdict(a.candidate) for a in result.signals] == [
        asdict(a.candidate) for a in direct.signals
    ]


def test_readiness() -> None:
    rows = list(map(json.loads, (PIN / "trials.jsonl").read_text().splitlines()))
    result = summary(rows)
    assert result == json.loads((PIN / "report.json").read_text())
    assert load_science(PIN / "example.json", CFG).fingerprint == rows[0]["fingerprint"]
    assert all(result["checks"].values()) and not result["release"]
    assert result["baseline_cases"] == 37 and result["repeated"] == 4
    assert result["cohorts"]["multiple"]["matched"]["hits"] == 12
    assert result["cohorts"]["catalog"]["observable"]["matched"]["hits"] == 7
    with pytest.raises(ValueError, match="reordered"):
        validate(rows[:-1])
    with pytest.raises(ValueError, match="matching"):
        validate([{**rows[0], "matches": [0, 0]}, *rows[1:]])
    with pytest.raises(ValueError, match="Incompatible"):
        validate([{**rows[0], "config": "old"}, *rows[1:]])
