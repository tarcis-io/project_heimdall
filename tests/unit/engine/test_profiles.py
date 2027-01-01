"""Event-balanced means, support, and separation of experimental evidence."""

from dataclasses import replace

import pytest

from benchmarks.physical_injections import inputs
from benchmarks.posterior import FAST
from heimdall.core import (
    ConstraintState,
    EphemerisState,
    FitStatus,
    FoldSource,
    GeometryState,
    InferenceStrategy,
    InvalidInput,
    LightCurve,
    ParameterReliability,
    ProfileConfig,
    ProfileState,
    StrategyAttempt,
    StrategyConfig,
    StrategyResult,
    TransitCharacterization,
    WeightedEstimate,
)
from heimdall.engine import (
    NumericalCurve,
    assess_transit,
    characterize_transit,
    profile_transit,
    refine_ephemeris,
)
from heimdall.engine.profiles import _fold


@pytest.fixture(scope="module")
def source() -> tuple[NumericalCurve, TransitCharacterization]:
    curve, box, truth, cfg = inputs(9)
    a = assess_transit(curve, box, truth.duration_hours, cfg, FAST)
    return curve, characterize_transit(a, (-1, 0, 10))


def test_balanced() -> None:
    times: list[float] = []
    values: list[float] = []
    for i, offset in enumerate((0.01, 0.02, -0.003)):
        samples = 10 if i == 0 else 1
        times.extend(
            4 * i + x
            for x in (-1.2, -1.0, *(j * 0.01 for j in range(samples)), 1.0, 1.2)
        )
        values.extend((1.0, 1.0, *([1 - offset] * samples), 1.0, 1.0))
    curve = NumericalCurve(LightCurve(tuple(times), tuple(values)))
    p = _fold(
        curve,
        ProfileConfig(),
        FoldSource.REFINED,
        4.0,
        0.0,
        24.0,
        ProfileState.CALIBRATED,
    )
    assert p.depth.samples == 12 and p.depth.events == 3
    assert p.depth.deficit_ppm == pytest.approx(9000.0)
    assert p.depth.standard_error_ppm and p.depth.standard_error_ppm > 0
    assert p.depth.state == ProfileState.UNCALIBRATED
    assert p.bins[15].estimate == p.depth
    assert p.bins[0].estimate.state == ProfileState.UNAVAILABLE
    assert p.events[-1].deficit_ppm == pytest.approx(-3000.0)
    flat = _fold(
        curve.with_fluxes((1.0,) * len(values)),
        ProfileConfig(),
        FoldSource.CANDIDATE,
        4.0,
        0.0,
        24.0,
        ProfileState.AMBIGUOUS,
    )
    assert flat.depth.standard_error_ppm is None and flat.depth.deficit_ppm == 0


def test_exclusions() -> None:
    t = (-1.2, -1.0, 1.0, 1.2, 2.8, 3.0, 4.0, 5.0, 5.2, 8.0)
    c = NumericalCurve(LightCurve(t, (1.0,) * 4 + (-1.0,) * 6))

    def fold(period: float) -> list[str | None]:
        return [
            e.exclusion
            for e in _fold(
                c,
                ProfileConfig(),
                FoldSource.PHYSICAL,
                period,
                0,
                24,
                ProfileState.UNCALIBRATED,
            ).events
        ]

    assert fold(4) == ["missing_center", "invalid_baseline", "missing_baseline"]
    assert set(fold(3)) == {"overlapping_windows"}
    for period in (0, 0.0001):
        with pytest.raises(InvalidInput):
            fold(period)
    with pytest.raises(InvalidInput):
        ProfileConfig(min_events=1)


def test_fallback(source: tuple[NumericalCurve, TransitCharacterization]) -> None:
    c, s = source
    fit = replace(s.source.fit, status=FitStatus.SUPPORT, solution=None)
    a = characterize_transit(replace(s.source, fit=fit))
    p = profile_transit(c, a, timing=refine_ephemeris(c, a))
    assert p.primary.origin == FoldSource.CANDIDATE
    assert p.primary.depth.deficit_ppm is not None
    assert p.refined is None and all(param.value is None for param in p.parameters)


def test_timing(source: tuple[NumericalCurve, TransitCharacterization]) -> None:
    c, s = source
    assert s.source.geometry
    a = replace(
        s.source,
        geometry=replace(s.source.geometry, state=GeometryState.RESOLVED),
        parameters=tuple(
            replace(p, state=ConstraintState.WELL_CONSTRAINED)
            for p in s.source.parameters
        ),
    )
    plain = characterize_transit(a, (-1, 0, 10))
    timing = refine_ephemeris(c, plain)
    assert timing.ephemeris
    with pytest.raises(InvalidInput):
        profile_transit(c, s, timing=timing)
    with pytest.raises(InvalidInput):
        profile_transit(
            c, plain, timing=replace(timing, state=EphemerisState.UNRESOLVED)
        )
    for state in (
        EphemerisState.CALIBRATED,
        EphemerisState.UNSTABLE,
        EphemerisState.AMBIGUOUS,
        EphemerisState.UNCALIBRATED,
    ):
        p = profile_transit(c, plain, timing=replace(timing, state=state))
        assert p.primary == profile_transit(c, plain).primary
        assert p.refined and p.refined.alignment_state.value == state.value
        assert p.refined.depth.state != ProfileState.CALIBRATED
        assert p.comparisons[2].refined_bjd_tdb == timing.ephemeris.predict(10)[0]
        assert p.comparisons[0].shift_seconds == pytest.approx(
            (p.comparisons[0].refined_bjd_tdb - p.comparisons[0].physical_bjd_tdb)
            * 86400
        )
    ambiguous = characterize_transit(replace(a, geometry=None))
    q = profile_transit(
        c,
        ambiguous,
        timing=replace(timing, source=ambiguous, state=EphemerisState.UNCALIBRATED),
    )
    assert q.refined and q.refined.depth.state == ProfileState.AMBIGUOUS


def test_posterior(source: tuple[NumericalCurve, TransitCharacterization]) -> None:
    c, s = source
    estimate = WeightedEstimate("impact", 0.9, ((0.95, 0.7, 1.1),), 0.31)
    param = ParameterReliability("impact", "degenerate", estimate, None, None, None)
    method = InferenceStrategy.METROPOLIS
    attempt = StrategyAttempt(
        method, "explicit", (), parameters=(param,), grazing_mass=0.4
    )
    result = StrategyResult(s.source, StrategyConfig(), (attempt,), (), (param,))
    linked = profile_transit(c, characterize_transit(s.source, inference=result))
    original = profile_transit(c, s)
    assert linked.primary == original.primary
    assert linked.parameters[3].posterior is param
    assert linked.parameters[3].value == original.parameters[3].value
    assert linked.source.grazing_mass == 0.4
