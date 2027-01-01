"""Blind Phase 14 audit. Only evaluate truth after prioritization."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import remainder

from heimdall.core import (
    CandidateHandoff,
    CandidateProfiles,
    EvidenceState,
    RefinementConfig,
)
from heimdall.engine import (
    BLSDetector,
    BoxRefiner,
    Detrender,
    DurationFamily,
    NumericalCurve,
    RefinementContext,
    adaptive_profile,
    assess_candidates,
    characterize_candidates,
    evaluate_detrending,
    prioritize_candidates,
    profile_candidates,
    rank_scales,
    refine_candidates,
    refine_ephemeris,
    vet_candidates,
)

from .adaptive_trials import controlled
from .calibration import RANKING
from .detection import SETTINGS, WINDOWS
from .geometry_archive import archive_input, blind_input
from .handoff import catalog_search
from .noise_aware import normalized
from .physical import CONFIG
from .physical_injections import inputs
from .posterior import FAST, Row
from .recovery import ROOT

PIN = ROOT / "v14"
PLAN = json.loads((PIN / "plan.json").read_text())
JOBS = tuple(
    (kind, i)
    for kind in ("archive", "evaluation", "sparse", "null", "blind")
    for i in range(PLAN[kind])
)


def batch(
    kind: str, i: int
) -> tuple[str, NumericalCurve, CandidateProfiles, tuple[float, float, float] | None]:
    truth = None
    if kind == "blind":
        name, curve, model, orbit = blind_input(i)
        if i < 6:
            truth = (orbit.period_days, orbit.epoch_bjd_tdb, orbit.duration_hours)
    else:
        if kind == "archive":
            name, raw, _, _ = archive_input(i)
            curve = normalized(raw)
            search = catalog_search(raw)
            cfg = CONFIG
        else:
            if kind == "sparse":
                curve, _, orbit, cfg = inputs(36 + i)
                name = "sparse"
            else:
                curve, assessment, orbit = controlled(kind, i)
                cfg = assessment.fit.config
                name = (
                    "noise"
                    if kind == "null"
                    else ("resolved", "shallow", "grazing")[i % 3]
                )
            if kind != "null":
                truth = (orbit.period_days, orbit.epoch_bjd_tdb, orbit.duration_hours)
            evaluation = evaluate_detrending(
                curve, (Detrender(2.0),), families=(DurationFamily(1, 12, WINDOWS),)
            )
            search = rank_scales(
                evaluation,
                BLSDetector(replace(SETTINGS, max_peaks=10, grid_size=2001)),
                RANKING,
            )
        ctx = RefinementContext(curve, CandidateHandoff(search))
        boxes = refine_candidates(
            ctx, BoxRefiner(RefinementConfig(max_candidates=PLAN["max_candidates"]))
        )
        model = assess_candidates(curve, vet_candidates(curve, boxes), cfg, FAST)
    chars = characterize_candidates(model)
    timing = tuple(refine_ephemeris(curve, c) for c in chars.candidates)
    return name, curve, profile_candidates(curve, chars, timing=timing), truth


def trial(job: tuple[str, int]) -> Row:
    kind, i = job
    name, curve, source, truth = batch(kind, i)
    extra = tuple(adaptive_profile(curve, p) for p in source.candidates)
    result = prioritize_candidates(source, adaptive=extra)
    groups = source.source.source.vetting.refinement.handoff.search.groups
    rows = []
    for r in result.candidates:
        e = r.evidence
        x = e.group.members[0].peak.candidate
        match = None
        if truth:
            period, epoch, hours = truth
            match = bool(
                abs(x.period_days / period - 1) <= PLAN["period_tolerance"]
                and abs(remainder(x.epoch_bjd_tdb - epoch, period)) * 24 < hours / 2
            )
        rows.append(
            dict(
                rank=e.rank,
                period=x.period_days,
                match=match,
                score=r.score,
                queue=r.queue,
                alias=e.group.harmonic_of_primary,
                issues=sorted(
                    {
                        n.family
                        for n in r.notes
                        if n.state in (EvidenceState.CONCERN, EvidenceState.CONFLICT)
                    }
                ),
            )
        )
    return dict(
        kind=kind,
        index=i,
        name=name,
        groups=len(groups),
        retained=len(rows) == len(groups)
        and all(
            groups[r.evidence.rank - 1] is r.evidence.group for r in result.candidates
        ),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        for row in pool.map(trial, JOBS):
            print(json.dumps(row, allow_nan=False), flush=True)
