from math import isfinite

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from heimdall.core import InvalidInput, LightCurve, TransitCandidate
from heimdall.engine import NumericalCurve


@given(st.floats(), st.floats(), st.floats())
@example(0.0, 0.0, 0.1)
@example(1.0, float("nan"), 0.1)
@example(1.0, 0.0, 1.1)
@example(1.0, 0.0, 1.0)
def test_candidate_ranges(period: float, epoch: float, depth: float) -> None:
    if all(map(isfinite, (period, epoch, depth))) and period > 0 and 0 < depth <= 1:
        assert TransitCandidate(period, epoch, depth).period_days == period
    else:
        with pytest.raises(InvalidInput):
            TransitCandidate(period, epoch, depth)


@given(
    st.lists(
        st.tuples(
            st.floats(allow_nan=False, allow_infinity=False), st.integers(0, 2**64 - 1)
        ),
        min_size=1,
        max_size=50,
    )
)
def test_numerical_snapshot(rows: list[tuple[float, int]]) -> None:
    times = tuple(map(float, range(len(rows))))
    fluxes = tuple(row[0] for row in rows)
    quality = tuple(row[1] for row in rows)
    errors = (0.01,) * len(rows)
    curve = NumericalCurve(LightCurve(times, fluxes, errors, quality))
    assert curve.uncertainties is not None and curve.quality is not None
    assert curve.quality.dtype == np.uint64
    assert curve.quality.tolist() == list(quality)
    for column, expected in [
        (curve.times, times),
        (curve.fluxes, fluxes),
        (curve.uncertainties, errors),
    ]:
        assert column.dtype == np.float64
        assert column.tolist() == list(expected)
    for array in (curve.times, curve.fluxes, curve.uncertainties, curve.quality):
        assert array.shape == (len(rows),)
        assert array.flags.c_contiguous
        with pytest.raises(ValueError):
            array.setflags(write=True)


@given(st.lists(st.integers(0, 100), min_size=2, max_size=32))
def test_timestamp_order(times: list[int]) -> None:
    fluxes = (1.0,) * len(times)
    if times == sorted(set(times)):
        assert LightCurve(tuple(times), fluxes).times == tuple(times)
    else:
        with pytest.raises(InvalidInput):
            LightCurve(tuple(times), fluxes)
