"""Benchmarks must preserve the blind denominators when a local fit fails."""

import pytest

from benchmarks.refinement import trial
from benchmarks.refinement_summary import summarize
from benchmarks.reliability import acceptance


def test_paired_benchmark() -> None:
    injection = trial(("Kepler", "injection", 29))
    assert {r["kind"] for r in injection["controls"]} == {"period", "shift", "harmonic"}
    null = trial(("Kepler", "null", 0))
    assert null["truth"] is None and not null["controls"]
    report = summarize([injection, null])["Kepler"]
    assert report["injection"]["trials"] == report["null"]["trials"] == 1
    assert report["injection"]["before"]["top_one"] == 1
    assert report["injection"]["paired"] == 1
    assert report["injection"]["after"]["top_one"] == 1
    with pytest.raises(ValueError):
        summarize([injection, injection])
    partial = acceptance([injection, null], [])
    assert not partial["checks"]["complete_cohorts"]
    assert partial["Kepler"]["injection"]["paired"] == 1
    assert partial["Kepler"]["null"]["transitions"]["fixed_to_once"]["paired"] == 1
    assert all(c["quality"]["fixed"] for c in injection["controls"])
    with pytest.raises(ValueError):
        acceptance([injection], [dict(injection, config={}, target="wrong")])
    first = injection["candidates"][0]
    first.update(fit=None, after=None, status="insufficient_support")
    failed = summarize([injection])["Kepler"]["injection"]
    assert failed["before"]["top_one"] == 1 and failed["after"]["top_one"] == 0
    assert (
        failed["paired"] == 0 and failed["after"]["median_abs_depth_error_ppm"] is None
    )


def test_tess_unsupported_blind_match_survives() -> None:
    injection = trial(("TESS", "injection", 23))
    first = injection["candidates"][0]
    assert first["before"]["status"] == "recovered" and first["fit"] is None
    assert first["fallback"] and first["preferred"] == first["before"]
    quality = first["quality"]
    assert quality["reliability"] == "unsupported"
    assert [w["classification"] for w in quality["support"]] == [
        "one_sided",
        "one_sided",
        "partial",
    ]
    assert not any(w["expanded_usable"] for w in quality["support"])
