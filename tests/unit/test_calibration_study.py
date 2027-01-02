from dataclasses import replace
from pathlib import Path

import pytest

from heimdall.core import IntervalObservation, InvalidInput, StudySplit
from heimdall.engine import fit_scales
from heimdall.worker import checkpoint

X = IntervalObservation(
    "a", StudySplit.CALIBRATION, "Kepler", 9, "depth", "event", 0.68, 10, 9, 12, 14
)


def test_calibration() -> None:
    with pytest.raises(InvalidInput):
        replace(X, high=10)
    assert X.score == pytest.approx(15.5)
    assert replace(X, truth=8).ratio == 2
    target = replace(X, split=StudySplit.HOLDOUT, host="unseen")
    with pytest.raises(InvalidInput):
        fit_scales([target], "global")
    rows = [X, replace(X, host="b"), replace(X, truth=10)]
    for strategy in (
        "global",
        "mission",
        "snr",
        "conditional",
        "empirical",
        "conformal",
    ):
        (model,) = fit_scales(rows, strategy, minimum=2)
        with pytest.raises(InvalidInput):
            model.apply(replace(target, host="a"))
        assert model.apply(replace(target, method="other")) is None
        if strategy == "conformal":
            assert model.factor is None
        else:
            assert model.apply(target) == replace(target, low=8, high=14)
    assert fit_scales(rows, "global")[0].factor is None
    assert (
        fit_scales([*rows, replace(X, host="c")], "conformal", minimum=3)[0].factor == 2
    )
    assert len(fit_scales([X, replace(X, snr=20, host="b")], "snr")) == 2


def test_checkpoint(tmp_path: Path) -> None:
    assert checkpoint(tmp_path, "job") is None
    checkpoint(tmp_path, "job", "ok")
    assert checkpoint(tmp_path, "job") == "ok"
    path = next(tmp_path.iterdir())
    for content in ('{"payload":"bad","checksum":"bad"}', "{"):
        path.write_text(content)
        assert checkpoint(tmp_path, "job") is None
