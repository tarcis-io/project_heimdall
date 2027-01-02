"""Bounded iterative search. Only accepted transformations advance the snapshot."""

from dataclasses import dataclass
from typing import Protocol

from heimdall.core import (
    EligibilityAssessment,
    InvalidInput,
    LightCurve,
    MultiSignalConfig,
    MultiSignalResult,
    RecoveredSignal,
    ReviewRoute,
    SearchIteration,
    SignalAssociation,
    SignalRelation,
    SignalRemovalResult,
    StopReason,
)

from ..arrays import NumericalCurve
from ..eligibility import assess_follow_up
from ..timing_recovery import recover_timing
from .association import EventAssociation, SignalAssociationStrategy
from .removal import SignalRemovalStrategy, SignalRemover
from .search import ResidualSearch, ResidualSearchStrategy


class SignalSelectionStrategy(Protocol):
    def select(
        self, candidates: tuple[EligibilityAssessment, ...]
    ) -> EligibilityAssessment: ...


class StoppingStrategy(Protocol):
    def check(
        self,
        proposal: SignalRemovalResult,
        original_size: int,
        config: MultiSignalConfig,
    ) -> StopReason | None: ...


@dataclass(frozen=True, slots=True)
class ReviewOrder:
    def select(
        self, candidates: tuple[EligibilityAssessment, ...]
    ) -> EligibilityAssessment:
        return candidates[0]


@dataclass(frozen=True, slots=True)
class ResidualSafeguards:
    def check(
        self,
        proposal: SignalRemovalResult,
        original_size: int,
        config: MultiSignalConfig,
    ) -> StopReason | None:
        d = proposal.diagnostics
        if len(proposal.indices) < max(
            config.minimum_samples, original_size * config.minimum_retained
        ):
            return StopReason.SUPPORT
        if d.artifact:
            return StopReason.ARTIFACT
        if d.noise_ratio > config.maximum_noise_ratio:
            return StopReason.NOISE
        if d.improvement < config.minimum_improvement:
            return StopReason.STALLED
        return None


@dataclass(frozen=True, slots=True)
class MultiSignalStrategies:
    search: ResidualSearchStrategy = ResidualSearch()
    selection: SignalSelectionStrategy = ReviewOrder()
    association: SignalAssociationStrategy = EventAssociation()
    removal: SignalRemovalStrategy = SignalRemover()
    stopping: StoppingStrategy = ResidualSafeguards()


def _supported(row: EligibilityAssessment, config: MultiSignalConfig) -> bool:
    r = row.source
    return bool(
        r.decision.route in (ReviewRoute.FOLLOW_UP, ReviewRoute.REVIEW)
        and r.decision.score is not None
        and r.decision.score >= config.minimum_score
        and r.evidence.consistent
        and r.evidence.positive_cycles >= 3
        and row.selected is not None
    )


def _signal(
    number: int, curve: NumericalCurve, row: EligibilityAssessment
) -> RecoveredSignal:
    ev = row.source.original.evidence
    peak = ev.group.members[0].peak
    timing = recover_timing(curve, row.source)
    # The local timing alternative is for window placement only.
    return RecoveredSignal(
        number,
        row,
        timing.primary.candidate or peak.candidate,
        peak.duration_hours,
        timing,
        row.source.evidence.positive_cycles,
    )


_DEFAULT = MultiSignalConfig()
_METHODS = MultiSignalStrategies()


def search_system(
    curve: NumericalCurve,
    config: MultiSignalConfig = _DEFAULT,
    *,
    strategies: MultiSignalStrategies = _METHODS,
) -> MultiSignalResult:
    """Search normalized observations, preserving every pass and rejected proposal."""
    if curve.detrending or (
        not curve.segments and config.physical.exposure_seconds is None
    ):
        raise InvalidInput("Expected normalized photometry with exposure metadata")
    dy, quality = curve.uncertainties, curve.quality
    original = LightCurve(
        tuple(curve.times),
        tuple(curve.fluxes),
        tuple(dy) if dy is not None else None,
        tuple(map(int, quality)) if quality is not None else None,
        curve.normalization,
    )
    current = original
    indices = tuple(range(len(current.times)))
    history: list[SearchIteration] = []
    signals: list[RecoveredSignal] = []
    stop: StopReason | None = None
    while stop is None:
        n = len(history) + 1
        if len(indices) < config.minimum_samples:
            stop = StopReason.SUPPORT
            break
        review = strategies.search.search(curve, config)
        assessment = assess_follow_up(review)
        rows = tuple(
            row
            for row in assessment.candidates
            if row.source.original.evidence.rank <= config.candidates_per_pass
        )
        relations: tuple[SignalAssociation, ...] = tuple(
            strategies.association.compare(
                original, row, prior, config.period_tolerance
            )
            for row in rows
            for prior in signals
        )
        blocked = {
            a.rank for a in relations if a.relation != SignalRelation.INDEPENDENT
        }
        supported = tuple(r for r in rows if _supported(r, config))
        options = tuple(
            r for r in supported if r.source.original.evidence.rank not in blocked
        )
        selected = None
        proposal = None
        if not options:
            stop = StopReason.REPEATED if supported else StopReason.EXHAUSTED
        else:
            row = strategies.selection.select(options)
            if not any(row is item for item in options):
                raise InvalidInput(
                    "Selector must return a supported independent candidate"
                )
            selected = _signal(n, curve, row)
            signals.append(selected)
            if n == config.max_iterations:
                stop = StopReason.BUDGET
            else:
                proposal = strategies.removal.remove(
                    current, indices, selected, config.removal
                )
                stop = (
                    StopReason.UNSAFE
                    if proposal is None
                    else strategies.stopping.check(
                        proposal, len(original.times), config
                    )
                )
        history.append(
            SearchIteration(n, indices, assessment, relations, selected, proposal, stop)
        )
        if proposal and stop is None:
            current = proposal.residual
            indices = proposal.indices
            curve = NumericalCurve(current)
    names = tuple(
        type(s).__qualname__
        for s in (
            strategies.search,
            strategies.selection,
            strategies.association,
            strategies.removal,
            strategies.stopping,
        )
    )
    return MultiSignalResult(
        original, config, names, tuple(history), tuple(signals), current, stop
    )
