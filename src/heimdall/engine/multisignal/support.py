"""Test for repeatable shallow dips without changing review eligibility."""

from dataclasses import dataclass
from math import sqrt
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from heimdall.core import (
    AdaptiveSearchConfig,
    EligibilityAssessment,
    EligibilityState,
    LightCurve,
    MultiSignalConfig,
    ReviewRoute,
    SignalSupportAssessment,
    SystemReassessment,
    TransitCandidate,
)


def _phase(t: NDArray[np.float64], box: TransitCandidate) -> NDArray[np.float64]:
    dt = t - box.epoch_bjd_tdb
    return dt - box.period_days * np.rint(dt / box.period_days)


def reassess(
    curve: LightCurve,
    box: TransitCandidate,
    hours: float,
    peers: tuple[SignalSupportAssessment, ...],
    config: AdaptiveSearchConfig,
) -> SystemReassessment:
    """Contrast equal-weight events with local shoulders and off-transit time bins."""
    t = np.asarray(curve.times)
    y = np.asarray(curve.fluxes)
    keep = np.ones(len(t), bool)
    for other in peers:
        keep &= abs(_phase(t, other.candidate)) > other.duration_hours / 36
    radius = hours / 48
    phase = abs(_phase(t, box))
    center = phase <= radius
    excluded = int((center & ~keep).sum())
    cycle = np.rint((t - box.epoch_bjd_tdb) / box.period_days)
    inside = keep & center
    sides = keep & (phase >= 1.5 * radius) & (phase <= 3.5 * radius)
    depths = []
    for n in np.unique(cycle[inside]):
        local = cycle == n
        ref = y[local & sides]
        if ref.size >= 2:
            depths.append(float(np.median(ref) - np.mean(y[local & inside])))
    # Adjacent duration bins retain within-transit correlation. Discard gap pairs.
    ref_mask = keep & (phase > 1.5 * radius)
    bins, inv, count = np.unique(
        np.floor((t[ref_mask] - t[0]) / (2 * radius)),
        return_inverse=True,
        return_counts=True,
    )
    means = np.bincount(inv, weights=y[ref_mask]) / count
    diff = np.diff(means)[np.diff(bins) == 1]
    if len(depths) < 3 or len(diff) < 8:
        return SystemReassessment(
            len(depths), sum(x > 0 for x in depths), excluded, 0, 0, 0, 0, False
        )
    depth = float(np.mean(depths))
    # Allow for independent baseline noise in the shoulder estimate.
    noise = max(1e-12, float(np.median(abs(diff))) * 1.4826 * sqrt(0.75))
    n = len(depths)
    positive = sum(x > 0 for x in depths)
    score = depth * sqrt(n) / noise
    weakest = (sum(depths) - max(depths)) / (sqrt(n - 1) * noise)
    supported = (
        positive * 3 >= 2 * n
        and score >= config.minimum_contrast
        and weakest >= config.minimum_contrast * 0.6
    )
    return SystemReassessment(
        n, positive, excluded, depth * 1e6, noise * 1e6, score, weakest, supported
    )


class SignalSupportStrategy(Protocol):
    def assess(
        self,
        row: EligibilityAssessment,
        iteration: int,
        curve: LightCurve,
        peers: tuple[SignalSupportAssessment, ...],
        independent: bool,
        baseline: MultiSignalConfig,
        settings: AdaptiveSearchConfig,
    ) -> SignalSupportAssessment: ...


@dataclass(frozen=True, slots=True)
class CoherentSupport:
    def assess(
        self,
        row: EligibilityAssessment,
        iteration: int,
        curve: LightCurve,
        peers: tuple[SignalSupportAssessment, ...],
        independent: bool,
        baseline: MultiSignalConfig,
        settings: AdaptiveSearchConfig,
    ) -> SignalSupportAssessment:
        review = row.source
        evidence = review.original.evidence
        group = evidence.group
        m = group.members[0]
        event = m.evidence
        peak = m.peak
        scales = len({x.scale for x in group.members})
        duration = m.duration_snr or 0.0
        leave = min((x.without_snr for x in event.events), default=0.0)
        original = reassess(curve, peak.candidate, peak.duration_hours, peers, settings)
        legacy = tuple(
            name
            for name, ok in (
                ("rank", evidence.rank <= baseline.candidates_per_pass),
                (
                    "route",
                    review.decision.route
                    in (ReviewRoute.REVIEW, ReviewRoute.FOLLOW_UP),
                ),
                ("score", (review.decision.score or 0) >= baseline.minimum_score),
                ("cycles", review.evidence.positive_cycles >= 3),
                ("consistency", review.evidence.consistent),
                ("measurement", row.selected is not None),
            )
            if not ok
        )
        failures = tuple(
            name
            for name, ok in (
                (
                    "alias",
                    not group.harmonic_of_primary
                    and review.decision.route != ReviewRoute.ALIAS,
                ),
                ("scales", scales >= 3),
                ("duration", duration >= settings.minimum_duration_snr),
                (
                    "repeat",
                    event.effective_events >= 2.5
                    and event.support >= 0.75
                    and event.dominance <= 0.55,
                ),
                ("leave_one_out", leave >= settings.minimum_leave_one_out),
                ("local_peak", (m.local_sde or 0) >= 4),
                ("original", original.supported),
            )
            if not ok
        )
        return SignalSupportAssessment(
            iteration,
            evidence.rank,
            row,
            peak.candidate,
            peak.duration_hours,
            scales,
            duration,
            leave,
            legacy,
            failures,
            not legacy or not failures,
            independent,
            independent and not legacy,
            row.state == EligibilityState.FOLLOW_UP,
            original,
        )
