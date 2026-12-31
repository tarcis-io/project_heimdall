"""Blind measurements on complete Kepler and TESS products, including a binary."""

import pytest

from benchmarks.vetting import archive


@pytest.mark.parametrize(
    ("target", "period", "events"),
    [("KIC 10661783", 1.23121, 67), ("HAT-P-7", 2.20490, 38), ("pi Men", 6.26745, 5)],
)
def test_catalog_vetting(target: str, period: float, events: int) -> None:
    record = archive(target)
    assert record["preserved"] and record["events"] == events
    assert record["period"] == pytest.approx(period, abs=1e-4)
    if target == "KIC 10661783":
        secondary = record["secondary"]
        assert secondary["phase"] == 0.5 and secondary["events"] == 67
        assert secondary["depth_ppm"] == pytest.approx(78191, abs=2)
        assert "secondary" in record["review"]
    elif target == "HAT-P-7":
        # A secondary contrast alone must never discard the planet reference.
        assert (
            "secondary" in record["review"]
            and record["secondary"]["depth_ratio"] < 0.01
        )
    else:
        assert "odd_even" not in record["review"]
