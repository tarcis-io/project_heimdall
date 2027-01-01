"""Independent light-curve checks, inference diagnostics and failure retention."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from benchmarks.physical_injections import strip_flux
from heimdall.core import (
    CandidateHandoff,
    CircularTransit,
    FitStatus,
    InvalidInput,
    LightCurve,
    PhysicalBaseline,
    PhysicalFitConfig,
    PhysicalUncertainty,
    QuadraticLimbDarkening,
    TransitCandidate,
)
from heimdall.engine import (
    AnnularTransit,
    BLSDetector,
    Detrender,
    DurationFamily,
    NumericalCurve,
    RefinementContext,
    evaluate_detrending,
    fit_candidates,
    fit_transit,
    rank_scales,
    refine_candidates,
    vet_candidates,
)
from heimdall.engine.modeling import fitting

type Vector = NDArray[np.float64]
ORBIT = CircularTransit(2.03, 2457001.0, 0.09, 0.42, 7.0)
BOX = TransitCandidate(2.0301, 2457001.001, 0.007)
CONFIG = PhysicalFitConfig(
    QuadraticLimbDarkening(0.4, 0.15), 0.1, exposure_seconds=300.0
)
HOURS = ORBIT.duration_hours


def test_contracts() -> None:
    with pytest.raises(InvalidInput):
        QuadraticLimbDarkening(0.2, -0.2)
    with pytest.raises(InvalidInput):
        replace(ORBIT, impact=1.1)
    with pytest.raises(InvalidInput):
        replace(CONFIG, samples=0)
    with pytest.raises(InvalidInput):
        AnnularTransit().evaluate(ORBIT, np.zeros(2), np.ones(1), CONFIG.limb, 0, 5)


def test_uniform_disk_and_superior_conjunction() -> None:
    orbit = replace(ORBIT, impact=0.0)
    assert orbit.inclination_degrees == 90
    t = np.array(
        [0.0, orbit.duration_hours / 48, orbit.period_days / 2, orbit.period_days]
    )
    flux = AnnularTransit().evaluate(
        orbit, t, np.zeros(4), QuadraticLimbDarkening(0, 0), 0.1, 1
    )
    assert flux == pytest.approx(
        [1 - 0.9 * 0.09**2, 1, 1, 1 - 0.9 * 0.09**2], abs=1e-12
    )


@pytest.mark.parametrize("impact", [0.0, 0.09, 0.6, 0.94, 1.06])
@pytest.mark.parametrize("seconds", [0.0, 95.04, 1625.35])
def test_independent_strips(impact: float, seconds: float) -> None:
    orbit = replace(ORBIT, impact=impact)
    t = np.linspace(-1.2, 1.2, 101) * orbit.duration_hours / 48
    expected = strip_flux(orbit, t, seconds, CONFIG.limb, 0.1)
    actual = AnnularTransit().evaluate(
        orbit, t, np.full_like(t, seconds), CONFIG.limb, 0.1, 7
    )
    # The independent reference does not subdivide exposures at contacts.
    assert np.max(abs(actual - expected)) < (2e-6 if seconds else 2e-8)
    assert actual == pytest.approx(actual[::-1], abs=1e-12)


def synthetic(
    slope: float = 0.0, events: int = 4, error: float = 0.00005
) -> NumericalCurve:
    t = np.arange(2457000.0, 2457000.0 + events * 2.0, 300 / 86400)
    offset = t - ORBIT.epoch_bjd_tdb
    m = strip_flux(ORBIT, offset, 300.0, CONFIG.limb, 0.1)
    y = m * (1 + slope * offset) + np.random.default_rng(10).normal(0, 1e-5, len(t))
    return NumericalCurve(LightCurve(tuple(t), tuple(y), tuple(np.full_like(y, error))))


@pytest.mark.parametrize("baseline", list(PhysicalBaseline))
def test_recovery(baseline: PhysicalBaseline) -> None:
    slope = 0.001 if baseline != PhysicalBaseline.CONSTANT else 0.0
    fit = fit_transit(synthetic(slope), BOX, HOURS, replace(CONFIG, baseline=baseline))
    assert fit.status == FitStatus.CONVERGED and fit.events == 4
    assert fit.uncertainty == PhysicalUncertainty.UNCALIBRATED
    s = fit.solution
    assert s and s.orbit.radius_ratio == pytest.approx(0.09, abs=0.0001)
    assert s.orbit.impact == pytest.approx(0.42, abs=0.01)
    assert s.orbit.scaled_axis == pytest.approx(7, abs=0.05)
    assert s.orbit.epoch_bjd_tdb == pytest.approx(ORBIT.epoch_bjd_tdb, abs=0.00002)
    assert s.orbit.period_days == pytest.approx(ORBIT.period_days, abs=0.00002)
    assert s.rms_ppm < 20 < s.box_rms_ppm and s.integration_error_ppm < 1
    assert len(s.baselines) == 4 and all(
        abs(b - slope) < 0.0001 for _, _, b in s.baselines
    )
    assert np.linalg.eigvalsh(s.covariance).min() > 0
    assert len(s.profile) == 2 and all(
        p.delta_chi_square is not None for p in s.profile
    )


def test_sparse_and_limits() -> None:
    curve = synthetic(events=2)
    fit = fit_transit(curve, BOX, HOURS, replace(CONFIG, profile=False))
    assert fit.solution and "sparse_events" in fit.solution.warnings
    assert fit.uncertainty == PhysicalUncertainty.UNRELIABLE
    limit = fit_transit(curve, BOX, HOURS, replace(CONFIG, max_evaluations=1))
    assert limit.status == FitStatus.LIMIT and limit.start_chi_squares == (None,) * 3
    missing = fit_transit(synthetic(events=1), BOX, HOURS, CONFIG)
    assert missing.status == FitStatus.SUPPORT and missing.candidate is BOX
    assert missing.uncertainty == PhysicalUncertainty.UNAVAILABLE
    no_errors = NumericalCurve(LightCurve(tuple(curve.times), tuple(curve.fluxes)))
    assert fit_transit(no_errors, BOX, HOURS, CONFIG).status == FitStatus.SUPPORT
    assert (
        fit_transit(curve, replace(BOX, period_days=0.001), 0.002, CONFIG).status
        == FitStatus.TOO_MANY
    )
    with pytest.raises(InvalidInput):
        fit_transit(curve, BOX, 0, CONFIG)
    with pytest.raises(InvalidInput):
        fit_transit(curve, BOX, HOURS, replace(CONFIG, exposure_seconds=None))


class StubModel:
    identity = "test"

    def __init__(self, value: float):
        self.value = value

    def evaluate(
        self,
        orbit: CircularTransit,
        offsets_days: Vector,
        exposure_seconds: Vector,
        limb: QuadraticLimbDarkening,
        dilution: float,
        samples: int,
    ) -> Vector:
        return np.full_like(offsets_days, self.value)


def test_unidentifiable_or_invalid() -> None:
    curve = synthetic()
    flat = fit_transit(curve, BOX, HOURS, CONFIG, StubModel(1.0))
    assert flat.solution and "degenerate" in flat.solution.warnings
    assert flat.uncertainty == PhysicalUncertainty.UNAVAILABLE
    invalid = fit_transit(curve, BOX, HOURS, CONFIG, StubModel(float("nan")))
    assert invalid.status == FitStatus.NUMERICAL and invalid.candidate is BOX
    y = np.where(
        abs(
            (curve.times - BOX.epoch_bjd_tdb + BOX.period_days / 2) % BOX.period_days
            - BOX.period_days / 2
        )
        < 0.04,
        -100.0,
        1.0,
    )
    assert (
        fit_transit(curve.with_fluxes(tuple(y)), BOX, HOURS, CONFIG).status
        == FitStatus.NUMERICAL
    )


def test_unresolved_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy.optimize import least_squares as solve  # type: ignore[import-untyped]

    def fail_profile(fun: Any, x: Vector, **kw: Any) -> Any:
        return SimpleNamespace(success=False) if len(x) == 4 else solve(fun, x, **kw)

    monkeypatch.setattr(fitting, "least_squares", fail_profile)
    for error in (0.00005, 100.0):
        fit = fit_transit(synthetic(error=error), BOX, HOURS, CONFIG)
        assert fit.solution and "profile_unresolved" in fit.solution.warnings


def test_order_and_failures_preserve_vetting() -> None:
    curve = synthetic()
    assert fit_transit(curve, BOX, 21.0, CONFIG).status == FitStatus.SUPPORT
    evaluation = evaluate_detrending(
        curve, (Detrender(1.0),), families=(DurationFamily(1, 6, (1.0,)),)
    )
    handoff = CandidateHandoff(rank_scales(evaluation, BLSDetector()))
    vetted = vet_candidates(curve, refine_candidates(RefinementContext(curve, handoff)))
    result = fit_candidates(curve, vetted, CONFIG, StubModel(float("nan")))
    assert result.vetting is vetted and result.vetting.refinement.handoff is handoff
    assert result.fits and result.fits[0].status == FitStatus.NUMERICAL
    assert all(
        f.candidate is v.source.preferred.candidate
        for f, v in zip(result.fits, vetted.candidates, strict=True)
    )
    assert not fit_candidates(curve, replace(vetted, candidates=()), CONFIG).fits


def test_adaptive_measurements() -> None:
    from heimdall.core import AssessmentConfig, FitExperiment, GeometryState
    from heimdall.engine import assess_transit
    from heimdall.engine.modeling.optimization import decode, encode

    x = np.array([-0.1, 0.1, 0.02, 0.6, 0.7])
    np.testing.assert_allclose(decode(encode(x)), x)
    with pytest.raises(InvalidInput):
        AssessmentConfig(block_size=0)
    with pytest.raises(InvalidInput):
        FitExperiment("bad", CONFIG, (1.0, 0.0))
    settings = AssessmentConfig(
        bootstrap_draws=24,
        experiments=(
            FitExperiment("external axis", CONFIG, (7.0, 0.1)),
            FitExperiment("missing exposure", replace(CONFIG, exposure_seconds=None)),
            FitExperiment("limit", replace(CONFIG, max_evaluations=1)),
        ),
    )
    curve = synthetic(events=5)
    a = assess_transit(curve, BOX, HOURS, CONFIG, settings)
    assert a.geometry and a.geometry.state == GeometryState.RESOLVED
    assert len(a.geometry.singular_values) == 5 and len(a.geometry.correlations) == 5
    assert a.geometry.full_samples > 0 and a.geometry.exposure_over_ingress < 1
    assert a.experiments[0][1] and a.experiments[1:] == (
        ("missing exposure", None),
        ("limit", None),
    )
    for p in a.parameters:
        assert p.sensitivity is not None and p.profile
        assert {band.method for band in p.intervals} == {
            "covariance",
            "hac",
            "moving_block",
            "event",
            "envelope",
            "profile",
        }
        assert all(
            band.informative
            for band in p.intervals
            if band.method == "profile" and band.level == 0.68
        )
    fast = replace(settings, profile_steps=0, bootstrap_draws=0, experiments=())
    result = assess_transit(curve, BOX, HOURS, CONFIG, fast)
    assert result.fit.solution and not result.parameters[0].profile
    assert (
        assess_transit(
            curve, BOX, HOURS, replace(CONFIG, max_evaluations=1), fast
        ).fit.status
        == FitStatus.LIMIT
    )
    assert (
        assess_transit(
            curve, BOX, HOURS, CONFIG, fast, StubModel(float("nan"))
        ).fit.status
        == FitStatus.NUMERICAL
    )
    assert (
        assess_transit(synthetic(events=1), BOX, HOURS, CONFIG, fast).fit.status
        == FitStatus.SUPPORT
    )


def test_disconnected_and_open_profiles() -> None:
    from heimdall.engine.modeling.profiles import intervals, regions

    points = ((-2.0, None), (-1.0, 0.0), (0.0, 2.0), (1.0, 0.0), (2.0, 2.0))
    assert regions(points, 1.0) == ((None, -0.5), (0.5, 1.5))
    assert regions(((0.0, 2.0), (1.0, 0.0)), 1.0) == ((0.5, None),)
    bands = intervals(0.01, (0.0001, 0.5), {"covariance": 0.6}, points)
    assert not any(b.informative for b in bands)


def test_recover_profile_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    from heimdall.core import AssessmentConfig
    from heimdall.engine import assess_transit
    from heimdall.engine.modeling import reliability
    from heimdall.engine.modeling.optimization import explore as original

    def displaced(p: Any) -> list[Any]:
        starts = original(p)
        for s in starts:
            s.cost += 1.0
        return starts

    monkeypatch.setattr(reliability, "explore", displaced)
    a = assess_transit(
        synthetic(), BOX, HOURS, CONFIG, AssessmentConfig(profile_steps=1)
    )
    assert (
        a.restarted and a.fit.solution and all(m.delta_chi_square >= 0 for m in a.modes)
    )


def test_failed_profile_preserves_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from heimdall.core import AssessmentConfig, ConstraintState
    from heimdall.engine import assess_transit
    from heimdall.engine.modeling import profiles

    monkeypatch.setattr(
        profiles, "minimize", lambda *a, **kw: SimpleNamespace(success=False)
    )
    assessment = assess_transit(
        synthetic(), BOX, HOURS, CONFIG, AssessmentConfig(profile_steps=2)
    )
    assert assessment.fit.solution
    for parameter in assessment.parameters:
        assert parameter.state == ConstraintState.WEAK
        assert [delta for _, delta in parameter.profile] == [None, 0.0, None]
        assert all(
            not b.informative for b in parameter.intervals if b.method == "profile"
        )
