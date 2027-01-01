"""Short deterministic replays, including original mission cadences."""

import pytest

from benchmarks.population_validation import trial
from heimdall.core import SamplerConfig

QUICK = SamplerConfig(chains=2, warmup=6, draws=16, predictive_draws=4)


@pytest.mark.parametrize(
    "i,period",
    [
        (757, 0.83751),
        (758, 6.267),
        (762, 7.794),
        (766, 1.545),
        (767, 3.071),
        (775, 1.651),
    ],
)
def test_observation(i: int, period: float) -> None:
    row = trial(i, QUICK)
    assert row["preserved"] and not row["eligible"]
    assert row["median"][0] == pytest.approx(period, rel=0.005)
    assert row["mixing"]["grazing_mass"] is None
    assert len(row["starts"]) >= 5


def test_support_and_replay() -> None:
    assert trial(765, QUICK)["reason"]
    row = trial(751, QUICK)
    assert row["name"] == "10101518" and not row["quality"]["exploration"]
    assert trial(3, QUICK) == trial(3, QUICK)


def test_population_report() -> None:
    import json

    from benchmarks.geometry_report import rate
    from benchmarks.population_report import gate, report
    from benchmarks.recovery import ROOT

    directory = ROOT / "v11_1"
    actual = report(directory)
    assert actual == json.loads((directory / "report.json").read_text())
    assert all(actual["checks"].values())
    assert actual["calibration"] == "uncalibrated"
    assert actual["stages"]["extended"]["numerical"]["hits"] == 14
    assert actual["stages"]["extended"]["exploration"]["hits"] == 10
    assert actual["validation"]["grazing"]["exploration"]["hits"] == 0
    assert actual["validation"]["grazing"]["n"] == 10
    assert sum(actual["ranks"]["validated"]["radius"]) == 7
    assert all(g["status"] == "inconclusive" for g in actual["gates"].values())
    assert gate(rate(0, 100), 0.9)["status"] == "fail"
    assert gate(rate(100, 100), 0.9)["status"] == "pass"
