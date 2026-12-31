"""Strict empirical acceptance and profile isolation."""

from dataclasses import replace

import pytest

from heimdall.core import (
    CalibrationProfile,
    CandidateBudget,
    EmpiricalNull,
    InvalidInput,
    Mission,
)


def test_profile() -> None:
    sample = CalibrationProfile(
        Mission.TESS, "search", "controls", (1, 2, 3), EmpiricalNull((2.0, 4.0, 4.0))
    )
    assert CalibrationProfile.from_json(sample.to_json()) == sample
    for alpha in (0.25, 0.5, 0.75):
        cutoff = sample.cutoff(alpha)
        assert sample.null.probability(cutoff) > alpha
        assert sample.null.probability(cutoff + 0.001) <= alpha
    assert (
        sample.probability(
            5.0, mission=Mission.TESS, procedure="search", generator="controls", seed=4
        )
        == 0.25
    )
    for mission, name, kind, seed in (
        (Mission.KEPLER, "search", "controls", 4),
        (Mission.TESS, "changed", "controls", 4),
        (Mission.TESS, "search", "different", 4),
        (Mission.TESS, "search", "controls", 1),
    ):
        with pytest.raises(InvalidInput):
            sample.probability(
                5.0, mission=mission, procedure=name, generator=kind, seed=seed
            )
    with pytest.raises(InvalidInput):
        sample.cutoff(0.01)
    with pytest.raises(InvalidInput):
        replace(sample, version=2)
    with pytest.raises(InvalidInput):
        replace(sample, seeds=(1, 2, 2))
    with pytest.raises(InvalidInput):
        CalibrationProfile.from_json("{}")
    with pytest.raises(InvalidInput):
        CandidateBudget(2, 3)
