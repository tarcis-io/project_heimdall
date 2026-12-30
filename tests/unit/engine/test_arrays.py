import numpy as np

from heimdall.core import LightCurve
from heimdall.engine import NumericalCurve


def test_views_share_data_but_isolate_array_metadata() -> None:
    curve = NumericalCurve(LightCurve((1.0, 2.0), (0.8, 1.0)))
    first = curve.times
    second = curve.times
    assert first is not second
    assert np.shares_memory(first, second)
    assert first.reshape(2, 1).shape == (2, 1)
    assert curve.times.shape == (2,)
    assert curve.uncertainties is None
    assert curve.quality is None
