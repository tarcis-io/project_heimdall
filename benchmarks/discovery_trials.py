"""Blind searches, then post-hoc discovery attribution and paired transfer tests."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial

import numpy as np

from heimdall.core import (
    CandidateProfiles,
    CircularTransit,
    CombinedCalibration,
    DiscoveryResult,
    MorphologySearchConfig,
    TimingReference,
    TransitCandidate,
)
from heimdall.engine import JointDepthCorrection, discover_transits, measure_transfer

from .discovery_data import JOBS, PLAN, prepare
from .multisignal_data import Job
from .multisignal_trials import _transfer, match
from .physical_injections import strip_flux
from .posterior import Row


def attribution(result: DiscoveryResult, t: TimingReference) -> Row:
    """Account for each stage separately. Epoch refinement can restore a match."""
    grid_rank: list[int] = []
    aligned: list[int] = []
    periods = []
    extracted = []
    ranks: list[int] = []
    for step in result.source.baseline.iterations:
        profiles = step.assessment.source.baseline.source
        assert isinstance(profiles, CandidateProfiles)
        ranked = profiles.source.source.vetting.refinement.handoff.search
        for search in ranked.searches:
            pg = search.periodogram
            p = np.asarray(pg.periods_days)
            power = np.asarray(pg.power)
            maxima = (
                (power > 0)
                & (power > np.r_[-np.inf, power[:-1]])
                & (power >= np.r_[power[1:], -np.inf])
            )
            near = maxima & (abs(p / t.period_days - 1) <= 0.01)
            epoch = np.asarray(pg.epochs_bjd) - t.epoch_bjd_tdb
            good = (
                abs(epoch - np.rint(epoch / t.period_days) * t.period_days) * 24
                < t.duration_hours / 2
            )
            for mask, log in ((near, grid_rank), (near & good, aligned)):
                if mask.any():
                    log.append(int(np.sum(power[maxima] > power[mask].max())) + 1)
            for peak in search.peaks:
                if abs(peak.candidate.period_days / t.period_days - 1) <= 0.01:
                    periods.append(step.number)
                if match([peak.candidate], (t,)):
                    extracted.append(step.number)
        ranks.extend(
            i
            for i, g in enumerate(ranked.groups, 1)
            if match([g.members[0].peak.candidate], (t,))
        )
    prior = bool(match([s.candidate for s in result.source.signals], (t,)))
    morphology = [
        p.shape.value
        for s in result.searches
        for p in s.peaks
        if match([p.candidate], (t,))
    ]
    stage = (
        "selected"
        if prior
        else "periodogram"
        if not grid_rank
        else "epoch"
        if not aligned
        else "extraction"
        if not extracted
        else "grouping"
        if not ranks
        else "rank"
        if min(ranks) > result.source.settings.expanded_rank
        else "support"
    )
    return dict(
        stage=stage,
        maximum_rank=min(grid_rank, default=None),
        aligned_rank=min(aligned, default=None),
        period_extracted=bool(periods),
        peak=bool(extracted),
        group_rank=min(ranks, default=None),
        templates=morphology,
        found=bool(prior or extracted or morphology),
        fusion=[g.reason for g in result.groups if match([g.candidate], (t,))],
    )


def transfer(
    job: Job,
    result: DiscoveryResult,
    truth: tuple[TimingReference, ...],
    tags: tuple[str, ...],
) -> Row | None:
    kind, _ = job
    base = result.source.baseline
    first = base.iterations[0]
    if (
        not first.removal
        or first.stop
        or not first.signal
        or kind not in ("pair", "three", "injection", "miss")
    ):
        return None
    matches = match([first.signal.candidate], truth)
    synthetic = kind in ("pair", "three")
    if (synthetic and matches.get(0) != 0) or (not synthetic and matches):
        return None
    ref = truth[int(synthetic)]
    k, b = (
        {"grazing": (0.08, 1.01), "shallow": (0.022, 0.3), "resolved": (0.05, 0.45)}[
            tags[0]
        ]
        if synthetic
        else (0.08, 1.01 if kind == "miss" or "grazing" in tags else 0.5)
    )
    orbit = CircularTransit(
        ref.period_days, ref.epoch_bjd_tdb, k, b, 11 if synthetic else 9
    )
    box = TransitCandidate(orbit.period_days, orbit.epoch_bjd_tdb, k * k)
    curve = base.original
    t = np.asarray(curve.times)
    y = np.asarray(curve.fluxes)
    seconds = base.settings.physical.exposure_seconds
    if not seconds:
        assert curve.normalization
        seconds = curve.normalization.segments[0].report.observation.exposure_seconds
    model = strip_flux(
        orbit, t - orbit.epoch_bjd_tdb, seconds, base.settings.physical.limb, 0
    )
    control = y / model
    removal = first.removal
    fixed = np.ones(len(t))
    fixed[list(removal.indices)] = y[list(removal.indices)] / np.asarray(
        removal.residual.fluxes
    )

    def estimate(
        a: tuple[float, ...], b: tuple[float, ...], indices: tuple[int, ...]
    ) -> Row:
        return asdict(
            measure_transfer(
                t, (y, control), (y / a, control / b), indices, box, ref.duration_hours
            )
        )

    out: Row = dict(
        mode=removal.mode,
        fixed=estimate(tuple(fixed), tuple(fixed), removal.indices),
        total=_transfer(base, ref, tags[0]) if synthetic else None,
    )
    # No truth in the regression design. Only the synthetic flux toggle uses refs.
    peers = tuple((s.candidate, s.duration_hours) for s in result.source.signals[1:])
    for label, neighbors in (("single", ()), ("joint", peers)):
        strategy = JointDepthCorrection()
        a = strategy.factors(curve, first.signal, neighbors)
        bfit = strategy.factors(
            replace(curve, fluxes=tuple(control)), first.signal, neighbors
        )
        if a and bfit:
            out[label] = estimate(a, bfit, tuple(range(len(t))))
    return out


def score(
    job: Job,
    name: str,
    result: DiscoveryResult,
    truth: tuple[TimingReference, ...],
    tags: tuple[str, ...],
) -> Row:
    initial = [s.candidate for s in result.source.signals]
    final = list(result.candidates)
    paired = match(final, truth)
    return dict(
        kind=job[0],
        index=job[1],
        name=name,
        tags=tags,
        truth=len(truth),
        before=sorted(match(initial, truth).values()),
        after=sorted(paired.values()),
        attribution=[attribution(result, t) for t in truth],
        maximum=result.maximum,
        tail=result.calibration.tail(result.maximum) if result.calibration else None,
        selected=len(final),
        additional=len(final) - len(initial),
        preserved=initial == final[: len(initial)],
        follow=sum(s.follow_up for s in result.source.signals),
        duplicates=sum(
            i not in paired and bool(match([x], truth)) for i, x in enumerate(final)
        ),
        unsupported=sum(
            b.searched
            and (
                b.stop is not None
                or b.target.supported_cycles < 3
                or b.target.assessment.selected is None
            )
            for b in result.source.branches
        ),
        choices=[g.reason for g in result.groups],
        transfer=transfer(job, result, truth, tags),
    )


def trial(job: Job, calibration: CombinedCalibration | None = None) -> Row:
    name, base, truth, tags = prepare(job)
    return score(job, name, discover_transits(base, calibration), truth, tags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    n = PLAN["counts"]["calibration"]
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        rows = list(pool.map(trial, JOBS[:n]))
        calibration = CombinedCalibration(
            MorphologySearchConfig(), tuple(r["maximum"] for r in rows)
        )
        for row in rows:
            print(json.dumps(row, allow_nan=False), flush=True)
        for row in pool.map(partial(trial, calibration=calibration), JOBS[n:]):
            print(json.dumps(row, allow_nan=False), flush=True)
