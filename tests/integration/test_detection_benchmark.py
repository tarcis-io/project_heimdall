import json
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.detection import score
from benchmarks.injections import circular, profile
from benchmarks.recovery import ROOT
from heimdall.core import BLSConfig, LightCurve, TransitCandidate
from heimdall.engine import BLSDetector, DetectionContext, NumericalCurve


def test_geometry_and_exposure() -> None:
    truth = circular(10.33, 2457000.0, 1000.0, 55.0)
    assert 11 < truth.duration_hours < 12
    t = np.array(
        [
            truth.midpoint_jd,
            truth.midpoint_jd + truth.period_days,
            truth.midpoint_jd + truth.duration_hours / 48,
            truth.midpoint_jd + 1,
        ]
    )
    values = profile(t, truth, 1800)
    assert values[0] == values[1] == 0.001 and 0 < values[2] < 0.001 and values[3] == 0
    with pytest.raises(ValueError):
        circular(1, 0, -1, 1000)
    with pytest.raises(ValueError):
        circular(1, 0, 100, 1000, 1)


def test_blind_scoring() -> None:
    truth = circular(2.0, 2457000.0, 1000.0, 1400.0)
    curve = NumericalCurve(LightCurve((2458000.0, 2458001.0, 2458010.0), (1.0,) * 3))
    result = BLSDetector(BLSConfig(grid_size=10)).search(DetectionContext(curve))
    assert score(result, truth)["status"] == "miss"

    def match(period: float, epoch: float) -> dict[str, object]:
        return score(
            replace(result, candidates=(TransitCandidate(period, epoch, 0.001),)), truth
        )

    assert match(2, 2458000)["status"] == "recovered"
    assert match(2, 2458001)["status"] == "miss"
    assert match(4, 2458000)["harmonic"] == "2:1"
    assert match(4, 2458000)["status"] == "miss"


def test_fresh_products() -> None:
    def ids(version: int) -> set[tuple[str, str]]:
        return {
            (row["mission"], row["catalog_id"])
            for row in json.loads((ROOT / f"v{version}" / "products.json").read_text())
        }

    assert len(ids(4)) == 2 and ids(4).isdisjoint(ids(1) | ids(2) | ids(3))


def test_summary_separates_stress_controls_and_catalog() -> None:
    from benchmarks.detection_summary import Counts, summarize

    lines = [
        json.dumps(dict(label=label, width=2.0, accepted=True, matches=matches))
        for label, matches in (
            ("stress", []),
            ("red-7-null", []),
            ("comparison", []),
            (
                "planet",
                [
                    dict(status="outside"),
                    dict(status="recovered", period_ok=True, epoch_ok=True),
                    dict(status="miss", harmonic="2:1"),
                ],
            ),
        )
    ]
    assert summarize(lines) == {
        2.0: Counts(
            eligible=2,
            recovered=1,
            periods=1,
            epochs=1,
            harmonics=1,
            outside=1,
            controls=1,
            false_alarms=1,
            unmatched_triggers=1,
        )
    }
