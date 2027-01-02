import numpy as np
import pytest

from heimdall.core import InvalidInput, PopulationGoal
from heimdall.engine import measure_injection


def test_precision() -> None:
    goal = PopulationGoal(0.68, 0.05, 0.5, 0.8, 0.25)
    assert goal.eligible == 335
    assert goal.required == 3350
    with pytest.raises(InvalidInput):
        PopulationGoal(0.5, 0.1, availability=0)


def test_paired_transfer() -> None:
    d = np.array([0.01, 0.0, 0.01])
    a = measure_injection(0.1, 0.012, d, d * 0.8, 0.001, 2.0)
    assert a.band == "moderate" and a.effective_samples == 2
    assert a.transmission == pytest.approx(0.8)
    assert a.white_snr == pytest.approx(2 * a.correlated_snr)
    assert measure_injection(0.1, 0.012, d, d, 0.001, 0.5).band == "high"
    missed = measure_injection(0.1, 0.012, d * 0, d, 0.001, 1.0)
    assert missed.band == "low" and missed.transmission is None
    with pytest.raises(InvalidInput):
        measure_injection(0.1, 0.012, d, d[:1], 0.001, 1.0)
