"""Correlated detectors share a maximum statistic and one candidate ledger."""

from dataclasses import replace
from math import remainder
from typing import Protocol

from heimdall.core import (
    CombinedCalibration,
    DiscoveryResult,
    FusedCandidate,
    InvalidInput,
    MorphologySearch,
    SystemRecoveryResult,
    TransitCandidate,
)

from .detection.morphology import ComplementaryDetector, MorphologyDetector
from .multisignal.support import reassess


class CandidateFusionStrategy(Protocol):
    def fuse(
        self,
        source: SystemRecoveryResult,
        searches: tuple[MorphologySearch, ...],
        calibration: CombinedCalibration | None,
    ) -> DiscoveryResult: ...


def _related(
    x: TransitCandidate, hours: float, g: FusedCandidate, harmonics: bool
) -> bool:
    y = g.candidate
    short, long = sorted((x.period_days, y.period_days))
    ratio = long / short
    return (
        any(abs(ratio / f - 1) <= 0.01 for f in ((2, 3, 4) if harmonics else (1,)))
        and abs(remainder(x.epoch_bjd_tdb - y.epoch_bjd_tdb, short)) * 24
        <= (hours + g.duration_hours) / 2
    )


class MaximumFusion:
    """Keep Phase 15.1 intact. Only calibrated additions enter human review."""

    def fuse(
        self,
        source: SystemRecoveryResult,
        searches: tuple[MorphologySearch, ...],
        calibration: CombinedCalibration | None = None,
    ) -> DiscoveryResult:
        if (
            not searches
            or any(s.settings != searches[0].settings for s in searches)
            or (calibration and searches[0].settings != calibration.settings)
        ):
            raise InvalidInput("Search and null settings must match")
        cfg = searches[0].settings
        groups = [
            FusedCandidate(
                a.candidate,
                a.duration_hours,
                ("phase15.1",),
                a.duration_snr,
                calibration.tail(a.duration_snr) if calibration else None,
                True,
                "baseline",
            )
            for a in source.signals
        ]
        evidence = (
            *source.assessments,
            *(a for b in source.branches for a in b.candidates),
        )
        maximum = max((a.duration_snr for a in evidence), default=0.0)
        proposals = sorted(
            ((peak, search.residual) for search in searches for peak in search.peaks),
            key=lambda item: -item[0].score,
        )
        for p, residual in proposals:
            maximum = max(maximum, p.score)
            origin = ("residual" if residual else "original") + "/" + p.shape.value
            x, h = p.candidate, p.duration_hours
            tail = calibration.tail(p.score) if calibration else None
            match = next(
                (
                    i
                    for i, g in enumerate(groups)
                    if g.retained and _related(x, h, g, False)
                ),
                None,
            )
            if match is not None:
                g = groups[match]
                groups[match] = replace(
                    g,
                    sources=tuple(dict.fromkeys((*g.sources, origin))),
                    score=max(g.score, p.score),
                    tail=tail if p.score > g.score else g.tail,
                )
                continue
            supported = reassess(
                source.baseline.original, x, h, source.signals, source.settings
            )
            reasons = (
                ("uncalibrated", tail is None),
                (
                    "maximum_screen",
                    tail is not None
                    and (tail > cfg.alpha or p.score < cfg.minimum_score),
                ),
                ("repeat", p.positive * 3 < 2 * p.events or p.dominance > 0.55),
                ("alias", any(g.retained and _related(x, h, g, True) for g in groups)),
                ("original", not supported.supported),
                (
                    "budget",
                    sum(g.retained for g in groups) >= source.settings.max_signals,
                ),
            )
            reason = next((label for label, failed in reasons if failed), "review")
            groups.append(
                FusedCandidate(
                    x, h, (origin,), p.score, tail, reason == "review", reason
                )
            )
        for a in evidence:
            index = next(
                (
                    i
                    for i, g in enumerate(groups)
                    if _related(a.candidate, a.duration_hours, g, False)
                ),
                None,
            )
            if index is not None:
                g = groups[index]
                groups[index] = replace(
                    g, sources=tuple(dict.fromkeys((*g.sources, "bls")))
                )
        return DiscoveryResult(source, searches, tuple(groups), maximum, calibration)


_DETECTOR = MorphologyDetector()
_FUSION = MaximumFusion()


def discover_transits(
    source: SystemRecoveryResult,
    calibration: CombinedCalibration | None = None,
    *,
    detector: ComplementaryDetector = _DETECTOR,
    fusion: CandidateFusionStrategy = _FUSION,
) -> DiscoveryResult:
    base = source.baseline
    seconds = base.settings.physical.exposure_seconds
    searches: tuple[MorphologySearch, ...] = (detector.search(base.original, seconds),)
    if base.residual is not base.original:
        searches += (replace(detector.search(base.residual, seconds), residual=True),)
    return fusion.fuse(source, searches, calibration)
