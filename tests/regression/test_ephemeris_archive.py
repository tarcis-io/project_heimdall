"""Mission timing, observational provenance, nulls and independent validation."""

import json

import pytest

from benchmarks.ephemeris_holdout import chronological
from benchmarks.ephemeris_report import report
from benchmarks.ephemeris_trials import PIN, trial
from benchmarks.umbrella_validation import SCREEN, observation
from heimdall.core import EphemerisState
from heimdall.engine import characterize_transit, refine_ephemeris


@pytest.mark.parametrize(
    "index,period",
    [(5, 1.2312), (6, 7.7943), (7, 2.47061), (8, 2.47061), (18, 6.267451)],
)
def test_timing_archive(index: int, period: float) -> None:
    row = trial(("archive", index))
    assert row["period"] == pytest.approx(period, abs=0.001)
    assert row["used"] >= 3 and row["state"] != "calibrated"
    if index == 18:
        assert row["role"] == "known_signal"
    if index == 5:
        assert row["role"] == "eclipsing_binary"


def test_injection_support() -> None:
    _, _, curve, source, _, _ = observation(771, SCREEN)
    original = characterize_transit(source, (0, 10))
    paired = refine_ephemeris(curve, original)
    assert paired.source is original and paired.source.prediction
    assert paired.state == EphemerisState.INSUFFICIENT
    assert any(e.reason == "insufficient_coverage" for e in paired.events)


def test_future_events() -> None:
    r = chronological(3)
    assert len(r["measurements"]) >= 4
    assert all(e["sigma"] > e["measurement_sigma"] > 0 for e in r["measurements"])


def test_ephemeris_report() -> None:
    actual = report(PIN)
    archived = json.loads((PIN / "report.json").read_text())
    assert all(actual["checks"].values())
    assert actual["null"] == {"total": 500, "accepted_events": 0}
    assert actual["injected"]["total"] == 200
    assert actual["archive"]["total"] == 20
    assert not actual["release"]
    assert actual["availability"] == archived["availability"]
    assert len(actual["calibration"]) == 10
    for horizon, data in actual["calibration"].items():
        saved = archived["calibration"][horizon]
        assert data["scale"] == pytest.approx(saved["scale"])
        for group, validation in data["validation"].items():
            for level, metrics in validation["levels"].items():
                assert (
                    metrics["conditional"]["hits"]
                    == saved["validation"][group]["levels"][level]["conditional"][
                        "hits"
                    ]
                )
