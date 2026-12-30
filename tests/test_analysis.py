import pytest

from heimdall.service import prepare_curve
from heimdall.worker import run_mean_flux_job


def test_mean_flux_job():
    curve = prepare_curve([0, 1, 2], [1.0, 0.97, 1.0])
    assert run_mean_flux_job(curve) == pytest.approx(0.99)


@pytest.mark.parametrize(("times", "fluxes"), [([], []), ([0, 1], [1.0])])
def test_invalid_samples(times, fluxes):
    with pytest.raises(ValueError):
        prepare_curve(times, fluxes)
