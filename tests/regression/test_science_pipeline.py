"""Blind FITS to serialized science reports on both missions."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from heimdall.core import (
    CombinedCalibration,
    ExecutionProfile,
    InferenceConfig,
    InferenceStrategy,
    InvalidInput,
    MorphologySearchConfig,
    PopulationConfig,
    PreparationConfig,
    SamplerConfig,
    ScienceConfig,
    ScienceState,
    StrategyConfig,
    UmbrellaConfig,
    WeakCalibration,
    WeakSearchConfig,
    canonical,
    digest,
)
from heimdall.engine import SciencePipeline
from heimdall.worker import load_science, read_fits, run_science, save_science

ROOT = Path(__file__).resolve().parents[2]
STAR = ROOT / "tests/fixtures/kepler/kplr010666592-2009259160929_llc.fits"
TESS = (
    ROOT
    / "tests/fixtures/eligibility/tess2018234235059-s0002-0000000100100827-0121-s_lc.fits"
)
QUIET = ROOT / "tests/fixtures/kepler/kplr012069424-2009259160929_llc.fits"
FAST = ScienceConfig(ExecutionProfile.FAST)


@pytest.mark.parametrize(("path", "period"), [(STAR, 2.20474), (TESS, 0.94145223)])
def test_blind_archive(path: Path, period: float, tmp_path: Path) -> None:
    a = run_science(path, config=FAST, cache=tmp_path)
    assert a.state == ScienceState.LIMITED
    assert a.signals[0].candidate.period_days == pytest.approx(period, rel=0.001)
    assert a.signals[0].pass_number == 1
    assert {
        "quality",
        "normalization",
        "detection",
        "vetting",
        "physical",
        "timing",
        "folding",
        "prioritization",
        "recovery",
    } <= {s.name for s in a.stages}
    b = run_science(path, config=FAST, cache=tmp_path)
    assert a == b and a.fingerprint == b.fingerprint
    assert all(s.elapsed_seconds >= 0 for s in b.stages)
    cached = next(tmp_path.glob("*.json"))
    with pytest.raises(InvalidInput):
        load_science(cached, ScienceConfig())
    save_science(replace(a, observations="[]", stages=()), cached)
    with pytest.raises(InvalidInput, match="Wrong cached"):
        run_science(path, config=FAST, cache=tmp_path)


def test_quiet() -> None:
    assert run_science(QUIET, config=FAST).state == ScienceState.EMPTY


def test_intermediate() -> None:
    raw = read_fits(STAR)
    pipe = SciencePipeline(FAST)
    snapshot = pipe.prepare(raw)
    assert pipe.run(snapshot).fingerprint == pipe.run(raw).fingerprint
    with pytest.raises(InvalidInput):
        SciencePipeline(replace(FAST, preparation=PreparationConfig(0))).run(snapshot)
    with pytest.raises(InvalidInput):
        pipe.run(snapshot, raw)
    with pytest.raises(InvalidInput):
        pipe.run(
            replace(
                snapshot,
                curve=snapshot.curve.with_fluxes(tuple(snapshot.curve.fluxes * 2)),
            )
        )
    assert pipe.run(raw, raw).state == ScienceState.INVALID
    assert (
        pipe.run(replace(raw, rows=raw.rows[400:430])).state
        == ScienceState.INSUFFICIENT
    )


def test_corruption(tmp_path: Path) -> None:
    source = read_fits(STAR)
    result = SciencePipeline().run(replace(source, rows=source.rows[:8]))
    path = tmp_path / "run.json"
    save_science(result, path)
    entry = json.loads(path.read_text())
    entry["result"]["stages"][0]["input_digest"] = "broken"
    path.write_text(canonical(entry))
    with pytest.raises(InvalidInput):
        load_science(path)
    entry["checksum"] = digest(canonical(entry["result"]))
    path.write_text(canonical(entry))
    with pytest.raises(InvalidInput):
        load_science(path)


def test_experimental() -> None:
    raw = read_fits(STAR)
    cfg = replace(FAST, profile=ExecutionProfile.EXPERIMENTAL)
    plain = SciencePipeline(cfg).run(raw)
    assert plain.stages[-1].name == "weak"
    assert not json.loads(plain.stages[-1].evidence)["calibrated"]
    null = json.loads((ROOT / "benchmarks/v15_3/calibration.json").read_text())
    weak = WeakCalibration(
        WeakSearchConfig(), tuple(null["maxima"]), tuple(null["residual"])
    )
    morph = CombinedCalibration(
        MorphologySearchConfig(),
        tuple(json.loads((ROOT / "benchmarks/v15_2/calibration.json").read_text())),
    )
    calibrated = SciencePipeline(replace(cfg, weak=weak, morphology=morph)).run(raw)
    assert calibrated.signals == plain.signals
    assert [s.name for s in calibrated.stages[-2:]] == ["morphology", "weak"]
    assert json.loads(calibrated.stages[-1].evidence)["calibrated"]
    with pytest.raises(InvalidInput):
        replace(FAST, weak=weak)
    with pytest.raises(InvalidInput):
        PreparationConfig(-1)
    second = replace(raw, rows=raw.rows[2000:], exposure_seconds=1200.0)
    mixed = SciencePipeline(cfg).run(replace(raw, rows=raw.rows[:2000]), second)
    assert "mixed_exposures" in mixed.limitations


def test_deep(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberately short chains exercise diagnostics, never calibration.
    inference = StrategyConfig(
        strategy=InferenceStrategy.METROPOLIS,
        windows=UmbrellaConfig(
            model=PopulationConfig(
                inference=InferenceConfig(
                    sampler=SamplerConfig(
                        warmup=4, draws=16, chains=2, predictive_draws=1
                    )
                )
            )
        ),
    )
    cfg = replace(FAST, profile=ExecutionProfile.DEEP, inference=inference)
    raw = read_fits(STAR)
    pipe = SciencePipeline(cfg)
    result = pipe.run(raw)
    assert "posterior_failed" in result.limitations
    assert result.signals

    def fail(*args: object) -> None:
        raise FloatingPointError("unavailable")

    monkeypatch.setattr("heimdall.engine.science_pass.infer_strategy", fail)
    partial = pipe.run(raw)
    assert partial.signals and "posterior_unavailable" in partial.limitations
    monkeypatch.setattr("heimdall.engine.science_pass.assess_candidates", fail)
    failed = pipe.run(raw)
    assert failed.state == ScienceState.NUMERICAL
    assert any(s.name == "vetting" and s.state == "ok" for s in failed.stages)


def test_adaptive_failure_preserves_first_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise ArithmeticError("expansion failed")

    monkeypatch.setattr("heimdall.engine.science.recover_system", fail)
    result = run_science(STAR, config=FAST, cache=tmp_path)
    assert result.stages[-1].state == "failed"
    assert result.signals and "expansion failed" in result.limitations
    assert not list(tmp_path.iterdir())
    assert (
        run_science(STAR, STAR, config=FAST, cache=tmp_path).state
        == ScienceState.INVALID
    )


def test_completed_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from heimdall.core import StrategyAttempt, StrategyResult, TransitAssessment
    from heimdall.engine.science_pass import Journal, SciencePass

    raw = read_fits(STAR)
    curve = SciencePipeline().prepare(raw).curve
    row = Mock(spec=TransitAssessment)
    attempt = StrategyAttempt(InferenceStrategy.METROPOLIS, "test", ())
    finished = StrategyResult(row, FAST.inference, (attempt,), (), ())
    monkeypatch.setattr(
        "heimdall.engine.science_pass.infer_strategy", lambda *_: finished
    )
    journal = Journal("test")
    assert SciencePass(FAST, journal).posterior(curve, row) is finished
    assert not journal.limitations
