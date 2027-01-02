"""Select one supported measurement path. Never sum evidence from shared flux."""

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from heimdall.core import (
    EligibilityAssessment,
    EligibilityConfig,
    EligibilityState,
    EligibilityStrategy,
    EvidencePath,
    ExposureMode,
    FitStatus,
    FollowUpAssessment,
    MeasurementSupport,
    ReviewedCandidate,
    ReviewRoute,
    ScientificReview,
    Severity,
)


def _positive(value: float | None) -> bool:
    return value is not None and isfinite(value) and value > 0


def _paths(
    row: ReviewedCandidate, cfg: EligibilityConfig
) -> tuple[MeasurementSupport, ...]:
    e = row.original.evidence
    p = e.profile
    center = p.primary.depth if p else None
    a = e.adaptive
    overlap = a if a and a.settings.exposure == ExposureMode.OVERLAP else None
    fit = p.source.source.fit if p else None
    events = e.vetted.diagnostics.events if e.vetted else ()
    reliable = {
        v.cycle
        for v in events
        if _positive(v.error_ppm)
        and _positive(v.depth_ppm)
        and v.depth_ppm >= cfg.event_snr * v.error_ppm
    }
    covered = (
        {
            v.cycle
            for v in overlap.events
            if v.exclusion is None
            and (v.central_coverage or 0) >= cfg.minimum_coverage
            and _positive(v.depth_ppm)
        }
        if overlap
        else set()
    )
    repeat = len(reliable) >= cfg.minimum_events and len(reliable) * 3 >= 2 * len(
        events
    )
    integrated = bool(
        fit
        and fit.status == FitStatus.CONVERGED
        and fit.config.samples > 1
        and fit.solution
        and fit.events >= cfg.minimum_events
        and fit.solution.rms_ppm <= fit.solution.box_rms_ppm
    )
    return (
        MeasurementSupport(
            EvidencePath.CENTER,
            bool(center and center.deficit_ppm is not None),
            bool(
                center and _positive(center.deficit_ppm) and p and p.source.prediction
            ),
            center.events if center else 0,
            "Center-sampled mean with physical prediction",
        ),
        MeasurementSupport(
            EvidencePath.OVERLAP,
            bool(overlap and overlap.depth_ppm is not None),
            bool(
                overlap
                and _positive(overlap.depth_ppm)
                and len(covered) >= cfg.minimum_events
                and overlap.effective_events >= cfg.minimum_events - 0.5
                and repeat
            ),
            len(covered),
            "Exposure overlap with positive, adequately covered events",
        ),
        MeasurementSupport(
            EvidencePath.MODEL,
            bool(fit and fit.solution),
            integrated and repeat,
            fit.events if fit else 0,
            "Integrated fit residual RMS no larger than box RMS",
        ),
        MeasurementSupport(
            EvidencePath.EVENTS,
            bool(events),
            repeat,
            len(reliable),
            "Distinct positive event depths above the error screen",
        ),
    )


def _changed_width(row: ReviewedCandidate) -> bool:
    r = row.original.evidence.refinement
    return bool(
        r
        and r.primary.final
        and abs(r.primary.final.duration_hours / r.initial.duration_hours - 1) > 0.25
    )


@dataclass(frozen=True, slots=True)
class FollowUpPolicy:
    name: ClassVar[str] = "measurement_support_v1"
    settings: EligibilityConfig = EligibilityConfig()

    def assess(
        self, candidate: ReviewedCandidate, review: ScientificReview
    ) -> EligibilityAssessment:
        support = _paths(candidate, self.settings)
        decision = candidate.decision
        evidence = candidate.evidence
        limits = review.baseline.policy
        blocks = []
        cautions = []
        if decision.route in (
            ReviewRoute.SPARSE,
            ReviewRoute.ALIAS,
            ReviewRoute.ABSTAIN,
        ):
            blocks.append(decision.route.value)
        if decision.score is None or decision.score < limits.minimum_score:
            blocks.append("below_score_threshold")
        if min(evidence.positive_cycles, evidence.vetted_cycles) < max(
            limits.minimum_events, 4 if evidence.grazing or evidence.use_blind else 3
        ):
            blocks.append("too_few_positive_cycles")
        for flag in evidence.flags:
            # Box widths determine which samples enter the mean. Preserve the
            # warning when the windows change, without treating it as a repeat.
            if (
                flag.dimension == "depth"
                and flag.reason.startswith("Box depth changed")
                and _changed_width(candidate)
            ):
                cautions.append("Different box widths: " + flag.reason)
            elif flag.severity in (Severity.BLOCK, Severity.MAJOR):
                blocks.append(flag.dimension + ": " + flag.reason)
            elif flag.severity == Severity.CAUTION:
                cautions.append(flag.reason)
        e = candidate.original.evidence
        if (
            e.adaptive
            and e.adaptive.settings.exposure == ExposureMode.OVERLAP
            and e.adaptive.depth_ppm is not None
            and not _positive(e.adaptive.depth_ppm)
        ):
            blocks.append("nonpositive_overlap")
        path = next((m.path for m in support if m.supported), None)
        if path is None:
            blocks.append("no_supported_measurement")
        if not support[0].available:
            cautions.append("Center-sampled profile unavailable")
        state = EligibilityState.FOLLOW_UP
        if blocks:
            state = (
                EligibilityState.ABSTAIN
                if decision.score is None
                else EligibilityState.REVIEW
            )
        return EligibilityAssessment(
            candidate,
            state,
            path,
            support,
            tuple(dict.fromkeys(blocks)),
            tuple(dict.fromkeys(cautions)),
        )


_DEFAULT = FollowUpPolicy()


def assess_follow_up(
    review: ScientificReview, strategy: EligibilityStrategy = _DEFAULT
) -> FollowUpAssessment:
    """Assess human follow-up in existing order, independently of timing recovery."""
    return FollowUpAssessment(
        review,
        strategy,
        tuple(strategy.assess(row, review) for row in review.candidates),
    )
