"""Blind recovery of repeated shallow events on the five development targets."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean, median, stdev

import pytest

from benchmarks.noise_aware import Trial, normalized, response
from heimdall.engine import Detrender, NoiseCharacterizer, preprocess
from heimdall.worker import read_fits

ROOT = Path(__file__).resolve().parents[1] / "fixtures"
PRODUCTS = json.loads((ROOT / "manifest.json").read_text())["fixtures"]


@pytest.mark.parametrize("product", PRODUCTS, ids=[p["target"] for p in PRODUCTS])
def test_archive_offsets_and_ratios(product: dict[str, str]) -> None:
    raw = read_fits(ROOT / product["path"])
    report = preprocess(raw)
    segment = max(report.segments, key=lambda s: len(s.indices))
    sample = replace(raw, rows=report.rows(segment))
    original = normalized(sample)
    stage = Detrender(1.0)
    curve = stage(original)
    noise = NoiseCharacterizer((2.0,), lags_hours=(1.0, 3.0), local_bins=20)(curve)
    (aligned,) = noise.alignments
    expected = json.loads((ROOT / "noise-aware.json").read_text())[product["target"]]
    assert aligned.support_bins == expected["support"]
    assert aligned.precision_ppm == pytest.approx(expected["precision"], rel=1e-8)
    assert aligned.robust_ppm == pytest.approx(expected["robust"], rel=1e-8)
    # Independent scalar bin traversal, including incomplete ends.
    elapsed = (curve.times - curve.times[0]) * 3600 * 24
    values = (curve.fluxes - 1) * 1e6
    cadence = raw.cadence_seconds
    for fraction, estimate in zip(aligned.fractions, aligned.estimates, strict=True):
        start = fraction * 7200
        means = []
        while start + 7200 <= elapsed[-1] + cadence + 1e-4:
            keep = (elapsed >= start - 1e-4) & (elapsed < start + 7200 - 1e-4)
            if keep.sum() * cadence >= 0.8 * 7200:
                means.append(fmean(values[keep]))
            start += 7200
        assert estimate.bins == len(means)
        assert estimate.precision_ppm == pytest.approx(stdev(means), rel=1e-8)
        midpoint = median(means)
        assert estimate.robust_ppm == pytest.approx(
            1.482602218505602 * median(abs(x - midpoint) for x in means), rel=1e-8
        )
    assert sum(w.samples for w in noise.segments[0].local) == noise.samples
    assert all(c.pairs > 0 for c in noise.segments[0].correlations)
    trial = Trial(2.0, 100, 3, 0.5)
    profile = trial.profile(original.times)
    injected = stage(normalized(sample, profile))
    result = response(
        curve, injected, profile, aligned.precision_ppm, aligned.robust_ppm
    )
    for key, value in asdict(result).items():
        assert value == pytest.approx(expected["trial"][key], rel=1e-7, abs=1e-8)
