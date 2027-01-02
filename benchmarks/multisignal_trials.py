"""Single-pass and residual search comparisons with one-to-one injection scoring."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from math import remainder

import numpy as np
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

from heimdall.core import (
    CircularTransit,
    EligibilityState,
    MultiSignalConfig,
    MultiSignalResult,
    RemovalMode,
    ScientificReview,
    TimingReference,
    TransitCandidate,
)
from heimdall.engine import (
    MultiSignalStrategies,
    NumericalCurve,
    ResidualSearch,
    search_system,
)

from .multisignal_data import JOBS, PLAN, Job, TrialInput, prepare
from .physical_injections import strip_flux
from .posterior import Row

type Experiment = tuple[Job, RemovalMode]
EXPERIMENTS = tuple((j, RemovalMode.HYBRID) for j in JOBS) + tuple(
    (("double", i), m)
    for i in range(PLAN["paired_removal_cases"])
    for m in (RemovalMode.BOX, RemovalMode.PHYSICAL, RemovalMode.MASK)
)


def _distance(x: TransitCandidate, t: TimingReference) -> float:
    period = abs(x.period_days / t.period_days - 1) / PLAN["period_fraction"]
    epoch = (
        abs(remainder(x.epoch_bjd_tdb - t.epoch_bjd_tdb, t.period_days))
        * 24
        / t.duration_hours
        / PLAN["epoch_durations"]
    )
    return float(period + epoch) if period <= 1 and epoch < 1 else float("inf")


def match(
    detections: list[TransitCandidate], truth: tuple[TimingReference, ...]
) -> dict[int, int]:
    """Maximize cardinality, then minimize period and phase discrepancies."""
    if not detections or not truth:
        return {}
    costs = np.array([[_distance(x, t) for t in truth] for x in detections])
    penalties = np.where(np.isfinite(costs), costs, 2 * min(costs.shape) + 1.0)
    rows, cols = linear_sum_assignment(penalties)
    return {
        int(i): int(j)
        for i, j in zip(rows, cols, strict=True)
        if np.isfinite(costs[i, j])
    }


def _transfer(
    result: MultiSignalResult, ref: TimingReference, label: str
) -> Row | None:
    """Compare the first accepted residual with the isolated injected secondary."""
    first = result.iterations[0]
    if first.stop or not first.removal:
        return None
    t = np.asarray(result.original.times)
    indices = np.asarray(first.removal.indices)
    dt = t - ref.epoch_bjd_tdb
    dist = (
        abs(dt - ref.period_days * np.rint(dt / ref.period_days))
        * 24
        / ref.duration_hours
    )
    center = dist <= 0.25
    side = (dist >= 0.8) & (dist <= 1.6)
    if not center[indices].any() or not side[indices].any():
        return None
    k, b = {"grazing": (0.08, 1.01), "shallow": (0.022, 0.3), "resolved": (0.05, 0.45)}[
        label
    ]
    orbit = CircularTransit(ref.period_days, ref.epoch_bjd_tdb, k, b, 11.0)
    cfg = result.settings.physical
    ideal = strip_flux(orbit, dt, cfg.exposure_seconds or 0, cfg.limb, 0)
    y = np.asarray(first.removal.residual.fluxes)
    observed = 1.0 - float(y[center[indices]].mean() / np.median(y[side[indices]]))
    target = 1.0 - float(ideal[indices][center[indices]].mean())
    original = 1.0 - float(
        np.asarray(result.original.fluxes)[center].mean()
        / np.median(np.asarray(result.original.fluxes)[side])
    )
    return dict(
        attenuation=1 - observed / target,
        original_ppm=original * 1e6,
        remaining_ppm=observed * 1e6,
        target_ppm=target * 1e6,
        lost_fraction=1 - float(center[indices].sum() / center.sum()),
    )


def evaluate(job: Job, data: TrialInput, result: MultiSignalResult) -> Row:
    name, curve, _, baseline, truth, labels = data
    selected = [s.candidate for s in result.signals]
    paired = match(selected, truth)
    raw = []
    first = []
    paths = []
    unsupported = 0
    for step in result.iterations:
        review = step.assessment.source
        groups = sorted(review.candidates, key=lambda r: r.original.evidence.rank)
        peaks = [r.original.evidence.group.members[0].peak.candidate for r in groups]
        if step.number == 1:
            first = peaks
        raw.extend(peaks)
        d = step.removal.diagnostics if step.removal else None
        if d and step.signal and step.stop is None:
            unsupported += int(
                step.signal.supported_cycles < 3
                or step.signal.assessment.selected is None
            )
        paths.append(
            dict(
                selected=step.signal.assessment.source.original.evidence.rank
                if step.signal
                else None,
                mode=step.removal.mode if step.removal else None,
                accepted=step.stop is None,
                groups=len(peaks),
                associations=[a.relation for a in step.associations],
                noise_ratio=d.noise_ratio if d else None,
                remaining=d.retained_fraction if d else None,
                improvement=d.improvement if d else None,
            )
        )
    matched = sorted(paired.values())
    follow = [
        i
        for i, s in enumerate(result.signals)
        if s.assessment.state == EligibilityState.FOLLOW_UP
    ]
    duplicate = sum(
        i not in paired and any(_distance(x, t) < float("inf") for t in truth)
        for i, x in enumerate(selected)
    )
    transfer = (
        _transfer(result, truth[1], labels[0])
        if job[0] in ("double", "triple") and paired.get(0) == 0
        else None
    )
    epochs = [
        abs(
            remainder(
                selected[i].epoch_bjd_tdb - truth[j].epoch_bjd_tdb, truth[j].period_days
            )
        )
        * 24
        / truth[j].duration_hours
        for i, j in paired.items()
    ]
    return dict(
        kind=job[0],
        index=job[1],
        name=name,
        tags=labels,
        mode=result.settings.removal.mode,
        truth=len(truth),
        baseline=result.iterations[0].assessment.source == baseline,
        preserved=bool(
            np.array_equal(curve.times, result.original.times)
            and np.array_equal(curve.fluxes, result.original.fluxes)
            and (
                tuple(curve.uncertainties) if curve.uncertainties is not None else None
            )
            == result.original.uncertainties
            and (tuple(curve.quality) if curve.quality is not None else None)
            == result.original.quality
            and curve.normalization == result.original.normalization
        ),
        first=sorted(match(first, truth).values()),
        any_rank=sorted(match(raw, truth).values()),
        matched=matched,
        assignments=[paired.get(i) for i in range(len(selected))],
        periods=[x.period_days for x in selected],
        epoch_errors=epochs,
        follow=follow,
        unmatched_follow=sum(i not in paired for i in follow),
        duplicates=duplicate,
        unsupported=unsupported,
        history=paths,
        stop=result.stop,
        transfer=transfer,
    )


@dataclass(frozen=True)
class Replay:
    """Reuse the identical first pass for every comparison arm."""

    source: NumericalCurve
    review: ScientificReview

    def search(
        self, curve: NumericalCurve, settings: MultiSignalConfig
    ) -> ScientificReview:
        return (
            self.review
            if self.source is curve
            else ResidualSearch().search(curve, settings)
        )


def trial(experiment: Experiment) -> Row:
    job, mode = experiment
    data = prepare(job)
    _, curve, config, review, _, _ = data
    result = search_system(
        curve,
        replace(config, removal=replace(config.removal, mode=mode)),
        strategies=MultiSignalStrategies(search=Replay(curve, review)),
    )
    return evaluate(job, data, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        for row in pool.map(trial, EXPERIMENTS):
            print(json.dumps(row, allow_nan=False), flush=True)
