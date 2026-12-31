"""Separate full-search calibration from held-out controls and injection scoring."""

import json

import pytest

from benchmarks.ranking_summary import summarize
from benchmarks.recovery import ROOT


def test_threshold_and_rank_losses() -> None:
    trials = []
    for i, (split, maximum, rank) in enumerate(
        (
            ("calibration", 5, None),
            ("calibration", 6, None),
            ("test", 6, None),
            ("injection", 5, 1),
            ("injection", 7, 1),
            ("injection", 9, 4),
            ("injection", 4, None),
        )
    ):
        trials.append(
            json.dumps(
                dict(
                    mission="Kepler",
                    split=split,
                    seed=i,
                    red=100,
                    truth=dict(depth_percent=0.01, duration_hours=10),
                    methods=dict(raw=dict(maximum=maximum, rank=rank, primary=None)),
                )
            )
        )
    (summary,) = summarize(trials, 1 / 3)
    assert summary["false_alarm"]["count"] == 0
    assert summary["top5"]["count"] == 3
    assert summary["top1"]["count"] == 2
    for key in ("recovered", "threshold_miss", "ranking_miss", "absent"):
        assert summary[key]["count"] == 1
    with pytest.raises(ValueError):
        list(summarize(trials, 0.01))
    with pytest.raises(ValueError):
        list(summarize(trials * 2, 0.5))


def test_validation_is_independent() -> None:
    def targets(version: int) -> set[tuple[str, str]]:
        return {
            (row["mission"], row["catalog_id"])
            for row in json.loads((ROOT / f"v{version}" / "products.json").read_text())
        }

    prior = set().union(*(targets(i) for i in range(1, 5)))
    assert len(targets(5)) == 2 and targets(5).isdisjoint(prior)
