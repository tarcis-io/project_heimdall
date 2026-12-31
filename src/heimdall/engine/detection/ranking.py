"""Diagnostic ranking separate from the thresholded single-signal detector."""

from dataclasses import replace
from math import remainder, sqrt

import numpy as np

from heimdall.core import (
    Association,
    DetectionResult,
    PeakScore,
    RankedSearch,
    RankingConfig,
    Statistic,
)

from ..evaluation import ConfigurationEvaluation, DetrendingEvaluation
from .bls import BLSDetector, Vector, harmonic_ratio, search_scales
from .events import evidence, refine, samples


def efficiencies(
    power: Vector, index: int, radius: int
) -> tuple[float | None, float | None]:
    """Classical global SDE and local robust SDE excluding the peak itself."""
    local = power[max(0, index - radius) : index + radius + 1]
    background = np.delete(local, min(radius, index))
    center = np.median(background)
    mad = 1.482602218505602 * np.median(abs(background - center))
    scatter = power.std()
    return (
        float((power[index] - power.mean()) / scatter) if scatter else None,
        float((power[index] - center) / mad) if mad else None,
    )


def _diagnose(
    scale: int,
    item: ConfigurationEvaluation,
    result: DetectionResult,
    detector: BLSDetector,
    settings: RankingConfig,
) -> tuple[PeakScore, ...]:
    if not result.peaks:
        return ()
    data = samples(item.scale.curve, result)
    power = np.asarray(result.periodogram.power)
    scores = []
    report = item.noise
    for rank, original in enumerate(result.peaks):
        peak = (
            refine(data, result, original, detector.settings)
            if rank < settings.refine
            else original
        )
        events = evidence(data, peak, result.reference_bjd)
        sde, local = efficiencies(power, original.index, settings.local_radius)
        i = min(
            range(len(report.durations)),
            key=lambda j: abs(report.durations[j].hours - peak.duration_hours),
        )
        noise = report.durations[i]
        aligned = report.alignments[i]
        precision = aligned.precision_ppm
        coverage = sum(e.coverage for e in events.events)
        scores.append(
            PeakScore(
                scale,
                item.scale.window_days,
                original,
                peak,
                events,
                noise.hours,
                aligned.reliability,
                peak.snr / max(1.0, noise.beta) if noise.beta is not None else None,
                peak.candidate.fractional_depth * 1e6 * sqrt(coverage) / precision
                if precision
                else None,
                sde,
                local,
            )
        )
    return tuple(scores)


def _compatible(a: PeakScore, b: PeakScore, baseline: float, ratio: float) -> bool:
    x, y = a.peak, b.peak
    p, q = x.candidate, y.candidate
    width = min(x.duration_hours, y.duration_hours)
    if (
        max(x.duration_hours, y.duration_hours) > width * ratio
        or abs(p.period_days - q.period_days)
        * baseline
        / min(p.period_days, q.period_days)
        > width / 24
    ):
        return False
    return (
        abs(remainder(p.epoch_bjd_tdb - q.epoch_bjd_tdb, p.period_days)) <= width / 48
    )


def associate(
    peaks: tuple[PeakScore, ...], baseline: float, settings: RankingConfig
) -> tuple[Association, ...]:
    """Greedy association to a fixed representative, at most one vote per scale."""

    def value(p: PeakScore) -> float | None:
        score = {
            Statistic.RAW: p.peak.snr,
            Statistic.BETA: p.beta_snr,
            Statistic.DURATION: p.duration_snr,
            Statistic.LOCAL: p.local_sde,
            Statistic.EVENT: p.evidence.snr,
        }[settings.statistic]
        consistency = (
            p.evidence.support * p.evidence.effective_events / len(p.evidence.events)
        )
        return (
            None
            if score is None
            else score - abs(score) * settings.event_weight * (1 - consistency)
        )

    def sortable(score: float | None) -> float:
        return score if score is not None else -float("inf")

    groups: list[list[PeakScore]] = []
    for peak in sorted(peaks, key=lambda p: sortable(value(p)), reverse=True):
        for group in groups:
            if all(p.scale != peak.scale for p in group) and _compatible(
                group[0], peak, baseline, settings.duration_ratio
            ):
                group.append(peak)
                break
        else:
            groups.append([peak])
    ranked = []
    for group in groups:
        score = value(group[0])
        # Bounded agreement bonus. Independent-trial arithmetic would double-count data.
        if score is not None:
            score += max(score, 0.0) * settings.consensus_bonus * (1 - 1 / len(group))
        ranked.append(Association(tuple(group), score))
    ranked.sort(key=lambda g: sortable(g.score), reverse=True)
    return tuple(
        replace(
            g,
            harmonic_of_primary=harmonic_ratio(
                g.members[0].peak.candidate.period_days,
                ranked[0].members[0].peak.candidate.period_days,
                settings.harmonic_tolerance,
            ),
        )
        for g in ranked
    )


_DEFAULT = RankingConfig()


def rank_scales(
    evaluation: DetrendingEvaluation,
    detector: BLSDetector,
    settings: RankingConfig = _DEFAULT,
) -> RankedSearch:
    searches = search_scales(evaluation, detector)
    peaks = tuple(
        peak
        for i, (item, result) in enumerate(
            zip(evaluation.configurations, searches, strict=True)
        )
        for peak in _diagnose(i, item, result, detector, settings)
    )
    return RankedSearch(
        settings,
        searches,
        associate(peaks, max(r.baseline_days for r in searches), settings),
    )
