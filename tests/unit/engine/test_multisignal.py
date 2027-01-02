"""Check each residual decision against the unchanged parent snapshot."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.multisignal_data import TrialInput, prepare
from benchmarks.multisignal_trials import Replay, match
from heimdall.core import (
    EligibilityAssessment,
    InvalidInput,
    MultiSignalConfig,
    MultiSignalResult,
    RemovalMode,
    SignalRelation,
    SignalRemovalConfig,
    StopReason,
)
from heimdall.engine import (
    EventAssociation,
    MultiSignalStrategies,
    NumericalCurve,
    ResidualSafeguards,
    ResidualSearch,
    SignalRemover,
    search_system,
)


@pytest.fixture(scope="module")
def system() -> tuple[TrialInput, MultiSignalResult]:
    data = prepare(("double", 4))
    _, curve, config, review, _, _ = data
    result = search_system(
        curve, config, strategies=MultiSignalStrategies(search=Replay(curve, review))
    )
    return data, result


type Case = tuple[TrialInput, MultiSignalResult]


def test_recovery(system: Case) -> None:
    data, r = system
    first, second, last = r.iterations
    assert r.stop == StopReason.EXHAUSTED and last.stop == r.stop
    assert first.removal and first.removal.mode == RemovalMode.MASK
    assert first.removal.diagnostics.remaining_power_fraction is None
    assert second.removal and second.removal.mode == RemovalMode.PHYSICAL
    power = second.removal.diagnostics.remaining_power_fraction
    assert power is not None and 0 <= power < 0.1
    assert second.input_indices == first.removal.indices
    assert last.input_indices == second.removal.indices
    assert r.residual is second.removal.residual
    assert tuple(r.original.times[i] for i in last.input_indices) == r.residual.times
    assert match([s.candidate for s in r.signals], data[4]) == {0: 0, 1: 1}
    assert len(match([r.signals[0].candidate] * 2, data[4])) == 1


def test_correction(system: Case) -> None:
    _, r = system
    s = r.signals[0]
    curve = r.original
    indices = r.iterations[0].input_indices
    remover = SignalRemover()
    box = SignalRemovalConfig(RemovalMode.BOX)
    corrected = remover.remove(curve, indices, s, box)
    assert corrected and corrected.indices == indices
    index = list(corrected.affected)
    assert curve.uncertainties and corrected.residual.uncertainties
    for before, after in (
        (curve.fluxes, corrected.residual.fluxes),
        (curve.uncertainties, corrected.residual.uncertainties),
    ):
        np.testing.assert_allclose(
            np.array(after)[index] * corrected.factors, np.array(before)[index]
        )
    point = curve.times[index[0]]
    partial = remover.remove(
        replace(curve, uncertainties=None),
        indices,
        s,
        replace(box, protected=((point, point),)),
    )
    assert (
        partial
        and partial.diagnostics.protected_samples
        and index[0] not in partial.affected
    )
    assert partial.residual.uncertainties is None
    assert remover.remove(curve, indices, replace(s, supported_cycles=2), box) is None
    assert (
        remover.remove(curve, indices, s, SignalRemovalConfig(RemovalMode.PHYSICAL))
        is None
    )
    assert (
        remover.remove(curve, indices, s, replace(box, minimum_factor=0.9999)) is None
    )
    assert (
        remover.remove(replace(curve, fluxes=(1.0,) * len(indices)), indices, s, box)
        is None
    )


def test_association(system: Case) -> None:
    _, r = system
    s = r.signals[0]
    peak = s.assessment.source.original.evidence.group.members[0].peak.candidate

    def compare(scale: float, offset: float = 0) -> SignalRelation:
        other = replace(
            peak,
            period_days=peak.period_days * scale,
            epoch_bjd_tdb=peak.epoch_bjd_tdb + offset,
        )
        return (
            EventAssociation()
            .compare(r.original, s.assessment, replace(s, candidate=other), 0.01)
            .relation
        )

    assert compare(1) == SignalRelation.DUPLICATE
    assert compare(2) == SignalRelation.HARMONIC
    assert compare(2, 0.5) == SignalRelation.INDEPENDENT
    assert compare(1.5) == SignalRelation.AMBIGUOUS
    assert compare(5) == SignalRelation.AMBIGUOUS


def test_safeguards(system: Case) -> None:
    _, r = system
    p = r.iterations[0].removal
    assert p
    for stats, stop in [
        (replace(p.diagnostics, artifact=True), StopReason.ARTIFACT),
        (replace(p.diagnostics, noise_ratio=1.3), StopReason.NOISE),
        (replace(p.diagnostics, improvement=0.0), StopReason.STALLED),
    ]:
        assert (
            ResidualSafeguards().check(
                replace(p, diagnostics=stats), len(r.original.times), r.settings
            )
            == stop
        )


class Outside:
    def select(
        self, candidates: tuple[EligibilityAssessment, ...]
    ) -> EligibilityAssessment:
        return replace(candidates[0])


def test_rollback(system: Case) -> None:
    data, r = system
    _, curve, cfg, review, _, _ = data
    methods = MultiSignalStrategies(search=Replay(curve, review))
    with pytest.raises(InvalidInput):
        search_system(curve, cfg, strategies=replace(methods, selection=Outside()))
    with pytest.raises(InvalidInput):
        search_system(curve)
    with pytest.raises(InvalidInput):
        MultiSignalConfig(max_iterations=0)
    with pytest.raises(InvalidInput):
        SignalRemovalConfig(protected=((2.0, 1.0),))
    for config, stop in [
        (replace(cfg, minimum_samples=5000), StopReason.SUPPORT),
        (replace(cfg, minimum_retained=1.0), StopReason.SUPPORT),
        (
            replace(cfg, removal=SignalRemovalConfig(protected=((0.0, 3e6),))),
            StopReason.UNSAFE,
        ),
        (replace(cfg, max_iterations=1), StopReason.BUDGET),
    ]:
        out = search_system(curve, config, strategies=methods)
        assert out.stop == stop and out.residual is out.original
        assert out.original == r.original


def test_optional_inference(system: Case) -> None:
    data, _ = system
    _, curve, cfg, review, _, _ = data

    def skip(curve: NumericalCurve, assessment: object) -> None:
        return None

    assert ResidualSearch(skip).search(curve, cfg) == review


def test_three_planet_budget() -> None:
    from benchmarks.multisignal_trials import trial

    row = trial((("triple", 4), RemovalMode.HYBRID))
    assert row["matched"] == [0, 1, 2] and row["first"] == [0]
    assert row["stop"] == StopReason.BUDGET
    assert row["history"][-1]["mode"] is None
    assert row["transfer"] and row["transfer"]["target_ppm"] > 0
