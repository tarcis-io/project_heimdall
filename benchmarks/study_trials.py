"""Process-local observers record existing pipeline outputs without rerunning search."""

import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, astuple, replace
from math import remainder, sqrt
from statistics import NormalDist
from typing import Any
from unittest.mock import patch

import numpy as np

from heimdall.core import (
    CombinedCalibration,
    ExecutionProfile,
    InferenceConfig,
    InferenceStrategy,
    MorphologySearchConfig,
    PopulationConfig,
    SamplerConfig,
    ScienceConfig,
    ScienceResult,
    StrategyConfig,
    TransitCandidate,
    UmbrellaConfig,
    WeakCalibration,
    WeakSearchConfig,
)
from heimdall.engine import (
    SciencePipeline,
    discover_transits,
    science,
    science_pass,
    search_weak,
)

from .multisignal_trials import match
from .population_validation import LONG, SHORT
from .population_validation import trial as prior_check
from .posterior import Row
from .recovery import ROOT
from .science_inputs import Case
from .science_trials import score
from .study_inputs import NULLS, PLAN, Trial, generate

STANDARD = ScienceConfig()
PARAMETERS = ("period", "epoch", "radius_ratio", "impact", "scaled_axis")


def observe(stack: ExitStack, module: Any, name: str) -> list[Any]:
    # Scoped to one serial trial in a dedicated process. No reference data enters
    # the wrapped functions and the unmodified return object goes to the caller.
    original: Callable[..., Any] = getattr(module, name)
    outputs = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        value = original(*args, **kwargs)
        outputs.append(value)
        return value

    stack.enter_context(patch.object(module, name, capture))
    return outputs


def intervals(
    case: Case,
    result: ScienceResult,
    models: list[Any],
    evidence: Row,
    errors: list[Row],
) -> list[Row]:
    records = []
    for j, k in match([s.candidate for s in result.signals], case.refs).items():
        if not case.orbits:
            continue
        s = result.signals[j]
        n, r = s.pass_number, s.rank - 1
        x = case.orbits[k]
        row = next(e for e in errors if e["reference"] == k)
        snr = evidence["detection"][n][r]["peak"]["snr"]

        def add(
            parameter: str,
            method: str,
            center: float,
            truth: float,
            level: float,
            low: float,
            high: float,
            *,
            ref: int = k,
            signal: float = snr,
        ) -> None:
            if low < center < high:
                records.append(
                    dict(
                        reference=ref,
                        snr=signal,
                        parameter=parameter,
                        method=method,
                        level=level,
                        center=center,
                        truth=truth,
                        low=low,
                        high=high,
                    )
                )

        def gaussian(
            parameter: str,
            value: float,
            truth: float,
            var: float,
            method: str = "covariance",
        ) -> None:
            if var > 0:
                for level in PLAN["levels"]:
                    radius = NormalDist().inv_cdf((1 + level) / 2) * sqrt(var)
                    add(
                        parameter,
                        method,
                        value,
                        truth,
                        level,
                        value - radius,
                        value + radius,
                    )

        if "target_ppm" in row:
            depth = evidence["adaptive_profile"][n][r]
            for band in depth["intervals"]:
                add(
                    "depth",
                    band["method"],
                    depth["depth_ppm"],
                    row["target_ppm"],
                    band["level"],
                    band["low_ppm"],
                    band["high_ppm"],
                )
        fit = models[n - 1].assessments[r].fit.solution
        if fit:
            truth = list(astuple(x))
            truth[1] = fit.orbit.epoch_bjd_tdb - remainder(
                fit.orbit.epoch_bjd_tdb - x.epoch_bjd_tdb, x.period_days
            )
            for a, value in enumerate(astuple(fit.orbit)):
                row[PARAMETERS[a] + "_bias"] = value - truth[a]
                if fit.covariance:
                    gaussian(PARAMETERS[a], value, truth[a], fit.covariance[a][a])
            if fit.covariance:
                # First-order propagation only in the interior of the transit domain.
                grad = []
                for key in asdict(fit.orbit):
                    v = getattr(fit.orbit, key)
                    h = 1e-6
                    try:
                        grad.append(
                            (
                                replace(fit.orbit, **{key: v + h}).duration_hours
                                - replace(fit.orbit, **{key: v - h}).duration_hours
                            )
                            / (2 * h)
                        )
                    except ValueError:
                        break
                if len(grad) == 5:
                    gaussian(
                        "duration",
                        fit.orbit.duration_hours,
                        x.duration_hours,
                        float(np.asarray(grad) @ fit.covariance @ grad),
                        "delta",
                    )
        eph = evidence["timing"][n][r]["ephemeris"]
        if eph:
            v, c, w = eph["covariance"]
            epoch = eph["epoch_bjd_tdb"]
            center = epoch + 10 * eph["period_days"]
            target = (
                epoch
                - remainder(epoch - x.epoch_bjd_tdb, x.period_days)
                + 10 * x.period_days
            )
            gaussian(
                "future_10", center, target, (v + 20 * c + 100 * w) / 86400**2, "timing"
            )
    return records


def deep(case: Case, prepared: science.PreparedScience, offline: bool) -> Row:
    sampler = SamplerConfig(
        warmup=32 if offline else 640,
        draws=64 if offline else 5000,
        chains=2,
        predictive_draws=4 if offline else 48,
    )
    cfg = replace(
        STANDARD,
        profile=ExecutionProfile.DEEP,
        inference=StrategyConfig(
            strategy=InferenceStrategy.METROPOLIS,
            windows=UmbrellaConfig(
                model=PopulationConfig(inference=InferenceConfig(sampler=sampler))
            ),
        ),
    )
    with ExitStack() as stack:
        outputs = observe(stack, science_pass, "infer_strategy")
        result = SciencePipeline(cfg).run(prepared)
    diagnostics = []
    for output in outputs:
        a = output.attempts[-1]
        d: Row = dict(failures=a.failures, predictive=a.predictive)
        pairs = match([output.source.fit.candidate], case.refs)
        if pairs and not a.failures and a.rank_draws:
            truth = list(astuple(case.orbits[pairs[0]]))
            draws = np.asarray(a.rank_draws)[:, :5]
            truth[1] += (
                round((float(np.median(draws[:, 1])) - truth[1]) / truth[0]) * truth[0]
            )
            d.update(
                ranks=(draws < np.asarray(truth)).sum(axis=0).tolist(), draws=len(draws)
            )
        diagnostics.append(d)
    return dict(
        config=cfg.fingerprint,
        diagnostics=diagnostics,
        state=result.state,
        hits=sorted(match([s.candidate for s in result.signals], case.refs).values()),
        retained=len(result.signals),
    )


def trial(job: Trial, offline: bool = True) -> Row:
    case = generate(job)
    pipe = SciencePipeline(STANDARD)
    prepared = pipe.prepare(case.products[0], *case.products[1:])
    with ExitStack() as stack:
        systems = observe(stack, science, "recover_system")
        searches = observe(stack, science_pass, "rank_scales")
        models = observe(stack, science_pass, "assess_candidates")
        result = pipe.run(prepared)
    if not systems or any(s.state == "failed" for s in result.stages):
        raise ValueError(f"Incomplete run: {result.state} {result.limitations}")
    system = systems[0]
    evidence: Row = {}
    for stage in result.stages:
        if stage.state == "ok":
            evidence.setdefault(stage.name, {})[stage.pass_number] = json.loads(
                stage.evidence
            )
    data = score(case, result, system)
    bands = intervals(case, result, models, evidence, data["errors"])

    def hits(candidates: list[TransitCandidate]) -> list[int]:
        return sorted(match(candidates, case.refs).values())

    stages: Row = {}
    times = prepared.curve.times
    events = []
    for ref in case.refs:
        cycles = (times - ref.epoch_bjd_tdb) / ref.period_days
        events.append(
            len(
                np.unique(
                    np.rint(
                        cycles[
                            np.abs(cycles - np.rint(cycles)) * ref.period_days * 48
                            <= ref.duration_hours
                        ]
                    )
                )
            )
        )
    stages["available"] = [
        k
        for k, ref in enumerate(case.refs)
        if events[k] >= 2 and 0.7 <= ref.period_days <= 15
    ]
    powers = []
    for search in searches:
        for run in search.searches:
            p = np.asarray(run.periodogram.periods_days)
            power = np.asarray(run.periodogram.power)
            peaks = (power[1:-1] >= power[:-2]) & (power[1:-1] > power[2:])
            selected = np.flatnonzero(peaks) + 1
            powers.extend(p[selected[np.argsort(power[selected])[-10:]]].tolist())
    stages["period_peak"] = [
        k
        for k, ref in enumerate(case.refs)
        if any(abs(p / ref.period_days - 1) <= 0.01 for p in powers)
    ]
    stages["extracted"] = hits(
        [g.members[0].peak.candidate for search in searches for g in search.groups]
    )
    for key in (
        "refinement",
        "vetting",
        "physical",
        "characterization",
        "prioritization",
    ):
        stages[key] = hits(
            [
                TransitCandidate(**c["candidate"])
                for n, cs in evidence["refinement"].items()
                for rank, c in enumerate(cs)
                if rank < len(evidence[key][n])
                and (key != "physical" or evidence[key][n][rank]["orbit"])
                and (key != "characterization" or evidence[key][n][rank]["prediction"])
            ]
        )
    stages["iterative"] = data["matches"]
    stages["supported"] = hits([s.candidate for s in result.signals if s.supported])
    stages["follow"] = hits([s.candidate for s in result.signals if s.follow_up])
    removed = [
        step.signal
        for step in system.baseline.iterations
        if step.removal and step.signal
    ]
    removals = [s.candidate for s in removed]
    unsupported = sum(
        not any(
            m.supported and m.path == s.assessment.selected
            for m in s.assessment.measurements
        )
        for s in removed
    )
    paired: Row = {}
    if job.paired:

        def record(label: str, candidates: list[TransitCandidate]) -> None:
            paired[label] = dict(hits=hits(candidates), retained=len(candidates))

        record("15", [s.candidate for s in system.baseline.signals])
        record("15.1", [s.candidate for s in system.signals])
        cal = CombinedCalibration(
            MorphologySearchConfig(),
            tuple(json.loads((ROOT / "v15_2/calibration.json").read_text())),
        )
        record("15.2", list(discover_transits(system, cal).candidates))
        for name in ("diagonal", "calibration"):
            cfg = WeakSearchConfig(whiten=name == "calibration")
            null = json.loads((ROOT / f"v15_3/{name}.json").read_text())
            weak = search_weak(
                prepared.curve,
                case.products[0].exposure_seconds,
                cfg,
                WeakCalibration(cfg, tuple(null["maxima"]), tuple(null["residual"])),
            )
            record(
                "15.3-AR" if cfg.whiten else "15.3-diagonal",
                [s.candidate for s in weak.review],
            )
    if job.deep:
        paired["deep"] = deep(case, prepared, offline)
        # Negative indices select the matched-prior branch with disjoint seeds
        # outside the earlier Phase 11 validation population.
        index = -10000 - 2 * job.index - int(job.kind == "multi")
        paired["deep"]["matched_prior"] = prior_check(index, SHORT if offline else LONG)
    if paired:
        paired["standard"] = dict(hits=data["matches"], retained=len(result.signals))
    signals = [s.candidate for s in result.signals]
    return dict(
        **data,
        config=STANDARD.fingerprint,
        mission=case.products[0].target.mission,
        exposure=case.products[0].exposure_seconds,
        events=events,
        periods=[r.period_days for r in case.refs],
        orbits=[asdict(x) for x in case.orbits],
        noise=NULLS[job.index % 5]
        if job.kind == "null"
        else NULLS[job.index % 3]
        if not job.product and job.kind != "multiple"
        else None,
        stages=stages,
        bands=bands,
        paired=paired,
        durations=[r.duration_hours for r in case.refs],
        stage_seconds={
            name: sum(s.elapsed_seconds for s in result.stages if s.name == name)
            for name in sorted(evidence)
        },
        candidates=[asdict(s.candidate) for s in result.signals],
        generated=sum(len(s.groups) for s in searches),
        retained=len(signals),
        duplicates=sum(bool(match([s], case.refs)) for s in signals)
        - len(data["matches"]),
        removals=len(removed),
        unsupported=unsupported,
        wrong=len(removed) - len(hits(removals))
        if job.kind in ("single", "multi", "null", "binary", "primary")
        else None,
        follow=sum(s.follow_up for s in result.signals),
        fingerprint=result.fingerprint,
        repeat=pipe.run(prepared).fingerprint == result.fingerprint
        if job.paired
        else None,
    )
