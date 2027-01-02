"""Rank scientific review opportunities without altering the blind search."""

from dataclasses import dataclass
from math import isfinite, remainder
from typing import ClassVar

from heimdall.core import (
    AdaptiveProfile,
    CandidateAssessment,
    CandidatePriorities,
    EvidenceState,
    Finding,
    GeometryState,
    PriorityPolicy,
    PrioritySource,
    ReviewDecision,
    ReviewedCandidate,
    ReviewEvidence,
    ReviewFlag,
    ReviewRoute,
    ReviewStrategy,
    ScientificReview,
    Severity,
)

from .priority import prioritize_candidates

_MAJOR = {"secondary", "odd_even", "aliases", "inverted"}


def _related(a: CandidateAssessment, b: CandidateAssessment, tolerance: float) -> bool:
    x, y = (r.evidence.group.members[0].peak for r in (a, b))
    p, q = x.candidate.period_days, y.candidate.period_days
    if abs(max(p, q) / min(p, q) / 2 - 1) > tolerance:
        return False
    offset = remainder(x.candidate.epoch_bjd_tdb - y.candidate.epoch_bjd_tdb, min(p, q))
    return abs(offset) * 24 <= max(x.duration_hours, y.duration_hours)


def _describe(
    row: CandidateAssessment,
    peers: tuple[CandidateAssessment, ...],
    policy: PriorityPolicy,
) -> ReviewEvidence:
    e = row.evidence
    peak = e.group.members[0].peak
    score = e.group.score
    flags: list[ReviewFlag] = []
    v = e.vetted
    diagnostics = v.diagnostics if v else None
    events = {event.cycle: event for event in diagnostics.events} if diagnostics else {}
    depths = [event.depth_ppm for event in events.values() if event.depth_ppm > 0]
    count = len(events)
    # Sparse pairs must agree within the larger of the formal error screen
    # and a fractional tolerance. Dense candidates require repeated dips.
    consistent = len(depths) >= max(2, (2 * count + 2) // 3)
    if count == 2 and consistent:
        consistent = max(depths) - min(depths) <= max(
            policy.depth_fraction * max(depths),
            policy.error_multiple * max(t.error_ppm for t in events.values()),
        )
    primary = (
        next((p for p in diagnostics.periods if p.ratio == 1), None)
        if diagnostics
        else None
    )
    reliability = e.refinement.quality.reliability if e.refinement else None
    geometry = e.profile.source.source.geometry if e.profile else None
    grazing = bool(
        geometry and geometry.state in (GeometryState.POSSIBLE, GeometryState.GRAZING)
    )
    fallback = not e.refinement or e.refinement.preferred is peak
    if score is None or not isfinite(score) or score <= 0:
        flags.append(
            ReviewFlag("signal", Severity.BLOCK, "No finite positive blind score")
        )
    if (
        min(peak.event_count, count) < 2
        or not diagnostics
        or not any(f.state != Finding.INCONCLUSIVE for f in diagnostics.evidence)
    ):
        flags.append(
            ReviewFlag(
                "support", Severity.BLOCK, "Need two distinct events and usable vetting"
            )
        )
    if not consistent:
        flags.append(
            ReviewFlag(
                "consistency", Severity.MAJOR, "Insufficient repeatable positive dips"
            )
        )
    if diagnostics:
        for finding in diagnostics.evidence:
            if finding.state == Finding.REVIEW:
                flags.append(
                    ReviewFlag(
                        "vetting",
                        Severity.MAJOR if finding.name in _MAJOR else Severity.CAUTION,
                        f"{finding.name} {finding.detail}",
                    )
                )
    if count == 2:
        flags.append(
            ReviewFlag(
                "period",
                Severity.CAUTION,
                "Only two vetted cycles, intervening transits may be unobserved",
            )
        )
    if fallback:
        flags.append(
            ReviewFlag(
                "refinement",
                Severity.CAUTION,
                "Use blind parameters, refinement unavailable or unreliable",
            )
        )
    if grazing:
        flags.append(
            ReviewFlag(
                "geometry",
                Severity.CAUTION,
                "Possible grazing geometry, inspect contact constraints",
            )
        )
    # Ignore the old policy's eligibility conclusions and reuse its scientific notes.
    for n in row.notes:
        if n.family in {
            "depth",
            "geometry",
            "timing",
            "profile",
            "orbit",
            "posterior",
            "adaptive",
        }:
            severity = {
                EvidenceState.CONFLICT: Severity.MAJOR,
                EvidenceState.CONCERN: Severity.CAUTION,
            }.get(n.state, Severity.INFO)
            flags.append(ReviewFlag(n.family, severity, n.reason))
    # Compare independently vetted hypotheses, including untagged harmonics.
    alternatives = tuple(
        sorted(
            other.evidence.rank
            for other in peers
            if other is not row and _related(row, other, policy.period_fraction)
        )
    )
    if alternatives:
        flags.append(
            ReviewFlag(
                "period",
                Severity.CAUTION,
                f"Phase-compatible half/double alternatives at blind ranks {alternatives}",
            )
        )
    return ReviewEvidence(
        score,
        peak.event_count,
        count,
        len(depths),
        primary.predicted if primary else None,
        primary.missing if primary else None,
        consistent,
        reliability,
        grazing,
        fallback,
        v.source.preferred.candidate if v else peak.candidate,
        alternatives,
        tuple(flags),
    )


def _abstain(reason: str) -> ReviewDecision:
    return ReviewDecision(ReviewRoute.ABSTAIN, None, (), reason)


@dataclass(frozen=True, slots=True)
class LegacyPriorityPolicy:
    name: ClassVar[str] = "legacy"

    def decide(
        self, row: CandidateAssessment, evidence: ReviewEvidence, policy: PriorityPolicy
    ) -> ReviewDecision:
        return ReviewDecision(
            ReviewRoute(row.queue.value),
            row.score,
            row.contributions,
            "Original Phase 14 decision",
        )


@dataclass(frozen=True, slots=True)
class SparseEventPolicy:
    """A two-event opportunity never receives ordinary follow-up status."""

    name: ClassVar[str] = "sparse"

    def decide(
        self, row: CandidateAssessment, evidence: ReviewEvidence, policy: PriorityPolicy
    ) -> ReviewDecision:
        s = evidence.blind_score
        if (
            s is None
            or s < policy.minimum_score
            or evidence.blind_events != 2
            or evidence.vetted_cycles != 2
            or not evidence.consistent
            or evidence.covered_non_dips != 0
            or any(f.severity == Severity.BLOCK for f in evidence.flags)
        ):
            return _abstain(
                "Need two consistent, covered dips and sufficient blind strength"
            )
        value = min(s, policy.signal_cap)
        return ReviewDecision(
            ReviewRoute.SPARSE,
            value,
            (("blind score", value),),
            "Two supported dips only, verify period and unobserved cycles",
        )


@dataclass(frozen=True, slots=True)
class ReliabilityAwarePolicy:
    name: ClassVar[str] = "reliability_aware"
    sparse: SparseEventPolicy = SparseEventPolicy()

    def decide(
        self, row: CandidateAssessment, evidence: ReviewEvidence, policy: PriorityPolicy
    ) -> ReviewDecision:
        s = evidence.blind_score
        blocks = [f.reason for f in evidence.flags if f.severity == Severity.BLOCK]
        if blocks or s is None:
            return _abstain(", ".join(blocks))
        if evidence.blind_events == 2:
            return self.sparse.decide(row, evidence, policy)
        if min(evidence.blind_events, evidence.vetted_cycles) < max(
            3, policy.minimum_events
        ):
            return _abstain("Too few supported cycles for dense review")
        major = any(f.severity == Severity.MAJOR for f in evidence.flags)
        alias = any(rank < row.evidence.rank for rank in evidence.alternatives) or bool(
            row.evidence.group.harmonic_of_primary
        )
        terms = [("blind score", min(s, policy.signal_cap))]
        # All downstream diagnostics share photons. Apply only the largest concern once.
        if major or alias:
            terms.append(("shared risk discount", -policy.concern_penalty))
        score = sum(v for _, v in terms)
        route = ReviewRoute.REVIEW
        reason = "Inspect measurement limitations or weak signal"
        if alias:
            route = ReviewRoute.ALIAS
            reason = (
                "Compare against stronger blind harmonic before adopting this period"
            )
        elif major:
            reason = "Inspect conflicting signal or astrophysical evidence"
        elif (
            evidence.use_blind or evidence.grazing
        ) and evidence.positive_cycles < max(4, policy.minimum_events):
            reason = "Retain the detection for manual geometry and refinement review"
        elif (
            score >= policy.minimum_score
            and row.evidence.profile
            and row.evidence.profile.source.prediction
            and (row.evidence.profile.primary.depth.deficit_ppm or 0) > 0
        ):
            route = ReviewRoute.FOLLOW_UP
            reason = "Repeated positive dips with physical support, inspect cautions"
        return ReviewDecision(route, score, tuple(terms), reason)


@dataclass(frozen=True, slots=True)
class ConservativePriorityPolicy:
    name: ClassVar[str] = "conservative"

    def decide(
        self, row: CandidateAssessment, evidence: ReviewEvidence, policy: PriorityPolicy
    ) -> ReviewDecision:
        decision = ReliabilityAwarePolicy().decide(row, evidence, policy)
        if decision.route == ReviewRoute.FOLLOW_UP and any(
            f.severity == Severity.CAUTION for f in evidence.flags
        ):
            return ReviewDecision(
                ReviewRoute.REVIEW,
                decision.score,
                decision.contributions,
                "Conservative review of remaining cautions",
            )
        return decision


_DEFAULT = ReliabilityAwarePolicy()
_SETTINGS = PriorityPolicy()


def review_priorities(
    baseline: CandidatePriorities, strategy: ReviewStrategy = _DEFAULT
) -> ScientificReview:
    """Rescore the same evidence under a supplied strategy. Preserve blind ties."""
    peers = tuple(r for r in baseline.candidates if r.evidence.vetted)
    results = []
    for row in baseline.candidates:
        evidence = _describe(row, peers if row.evidence.vetted else (), baseline.policy)
        results.append(
            ReviewedCandidate(
                row, evidence, strategy.decide(row, evidence, baseline.policy)
            )
        )
    results.sort(
        key=lambda r: (
            r.decision.score is None,
            -(r.decision.score or 0),
            r.original.evidence.rank,
        )
    )
    return ScientificReview(baseline, strategy, tuple(results))


def review_candidates(
    source: PrioritySource,
    policy: PriorityPolicy = _SETTINGS,
    *,
    adaptive: tuple[AdaptiveProfile | None, ...] | None = None,
    strategy: ReviewStrategy = _DEFAULT,
) -> ScientificReview:
    """Build the Phase 14 baseline once and retain it alongside the new decisions."""
    return review_priorities(
        prioritize_candidates(source, policy, adaptive=adaptive), strategy
    )
