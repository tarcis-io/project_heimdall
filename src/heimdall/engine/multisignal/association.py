"""Compare event trains on the observed cadence grid before accepting a new period."""

from dataclasses import dataclass
from math import remainder
from typing import Protocol

import numpy as np

from heimdall.core import (
    EligibilityAssessment,
    LightCurve,
    RecoveredSignal,
    SignalAssociation,
    SignalRelation,
    TransitCandidate,
)


class SignalAssociationStrategy(Protocol):
    def compare(
        self,
        curve: LightCurve,
        row: EligibilityAssessment,
        prior: RecoveredSignal,
        tolerance: float,
    ) -> SignalAssociation: ...


def _centers(
    curve: LightCurve, box: TransitCandidate, hours: float
) -> tuple[float, ...]:
    dt = np.asarray(curve.times) - box.epoch_bjd_tdb
    cycles = np.rint(dt / box.period_days)
    observed = np.unique(cycles[abs(dt - cycles * box.period_days) <= hours / 48])
    return tuple(box.epoch_bjd_tdb + float(n) * box.period_days for n in observed)


@dataclass(frozen=True, slots=True)
class EventAssociation:
    def compare(
        self,
        curve: LightCurve,
        row: EligibilityAssessment,
        prior: RecoveredSignal,
        tolerance: float,
    ) -> SignalAssociation:
        peak = row.source.original.evidence.group.members[0].peak
        a, b = peak.candidate, prior.candidate
        ratio = a.period_days / b.period_days
        width = (peak.duration_hours + prior.duration_hours) / 48
        left = _centers(curve, a, peak.duration_hours)
        right = _centers(curve, b, prior.duration_hours)
        # Count one-to-one shared windows, including events removed by earlier masks.
        i = j = shared = 0
        while i < len(left) and j < len(right):
            if abs(left[i] - right[j]) <= width:
                shared += 1
                i += 1
                j += 1
            elif left[i] < right[j]:
                i += 1
            else:
                j += 1
        overlap = shared / max(1, min(len(left), len(right)))
        similar = abs(ratio - 1) <= tolerance
        harmonic = any(
            abs(ratio / f - 1) <= tolerance
            for f in (0.25, 1 / 3, 0.5, 2 / 3, 1.5, 2.0, 3.0, 4.0)
        )
        relation = SignalRelation.INDEPENDENT
        if shared >= 2 and overlap >= 0.6:
            relation = (
                SignalRelation.DUPLICATE
                if similar
                else SignalRelation.HARMONIC
                if harmonic
                else SignalRelation.AMBIGUOUS
            )
        elif (similar or harmonic) and shared and overlap >= 0.3:
            relation = SignalRelation.AMBIGUOUS
        return SignalAssociation(
            row.source.original.evidence.rank,
            prior.iteration,
            relation,
            ratio,
            shared,
            overlap,
            24
            * abs(
                remainder(
                    a.epoch_bjd_tdb - b.epoch_bjd_tdb, min(a.period_days, b.period_days)
                )
            ),
        )
