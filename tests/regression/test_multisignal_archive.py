"""Offline tests of real competing signals, archive provenance and recovery."""

from dataclasses import replace

import numpy as np

from benchmarks.multisignal_data import prepare
from benchmarks.multisignal_trials import evaluate, trial
from heimdall.core import RemovalMode, StopReason
from heimdall.engine import SignalRemover, search_system


def test_kepler_competing_signal() -> None:
    data = prepare(("injection", 0))
    name, curve, config, _, _, _ = data
    result = search_system(curve, config)
    row = evaluate(("injection", 0), data, result)
    assert name == "HAT-P-7" and row["baseline"] and row["preserved"]
    assert row["matched"] == [0] and result.stop == StopReason.REPEATED
    np.testing.assert_allclose(row["periods"], [2.205, 3.3815], rtol=0.005)
    first = result.iterations[0]
    assert first.removal and first.signal
    assert (
        SignalRemover().remove(
            replace(result.original, normalization=None),
            first.input_indices,
            first.signal,
            config.removal,
        )
        is None
    )
    for step in result.iterations:
        if step.removal:
            residual = step.removal.residual
            assert residual.normalization
            assert residual.normalization.segments[-1].stop == len(residual.times)
            np.testing.assert_array_equal(
                curve.times[list(step.removal.indices)], residual.times
            )


def test_tess_and_catalog() -> None:
    tess = trial((("injection", 10), RemovalMode.HYBRID))
    assert tess["name"] == "TOI-700" and tess["preserved"] and tess["baseline"]
    assert tess["matched"] == [0]
    catalog = trial((("catalog", 0), RemovalMode.HYBRID))
    assert catalog["truth"] >= 2 and catalog["preserved"] and catalog["baseline"]
    assert catalog["any_rank"]


def test_entire_segment_masked() -> None:
    from benchmarks.eligibility_data import observation
    from heimdall.core import LightCurve
    from heimdall.engine.multisignal.removal import _subset

    _, curve, _ = observation(0)
    assert curve.quality is not None and curve.normalization
    original = LightCurve(
        tuple(curve.times),
        tuple(curve.fluxes),
        None,
        tuple(map(int, curve.quality)),
        curve.normalization,
    )
    first, *rest = curve.segments
    cut = 1
    short = replace(
        first, source=replace(first.source, indices=first.source.indices[:cut])
    )
    long = replace(
        first,
        start=cut,
        source=replace(first.source, indices=first.source.indices[cut:]),
    )
    split = replace(
        original,
        normalization=replace(curve.normalization, segments=(short, long, *rest)),
    )
    trimmed = _subset(split, curve.times > curve.times[0], np.ones(len(curve.times)))
    assert trimmed.normalization
    assert trimmed.normalization.segments[0].start == 0
    assert trimmed.normalization.segments[0].source == long.source
    trimmed.normalization.validate_alignment(trimmed.times, trimmed.quality)
