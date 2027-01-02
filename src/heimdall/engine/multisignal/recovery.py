"""Recover additional review signals without editing the frozen Phase 15 path."""

from dataclasses import replace

from heimdall.core import (
    AdaptiveSearchConfig,
    InvalidInput,
    MultiSignalConfig,
    MultiSignalResult,
    SignalRelation,
    StopReason,
    SystemRecoveryResult,
)

from ..arrays import NumericalCurve
from .exploration import explore
from .pipeline import MultiSignalStrategies, _signal, search_system
from .support import CoherentSupport, SignalSupportStrategy, reassess

_BASE = MultiSignalConfig()
_SETTINGS = AdaptiveSearchConfig()
_METHODS = MultiSignalStrategies()
_SUPPORT = CoherentSupport()


def recover_system(
    base: MultiSignalResult,
    settings: AdaptiveSearchConfig = _SETTINGS,
    *,
    support: SignalSupportStrategy = _SUPPORT,
    strategies: MultiSignalStrategies = _METHODS,
) -> SystemRecoveryResult:
    """Evaluate a saved blind search. Original selections always keep their positions."""
    if len(base.signals) > settings.max_signals:
        raise InvalidInput("Signal budget cannot discard existing selections")
    cfg = base.settings
    original = base.original
    selected = []
    prior = list(base.signals)
    for s in prior:
        a = support.assess(s.assessment, s.iteration, original, (), True, cfg, settings)
        selected.append(replace(a, candidate=s.candidate))
    audits = list(selected)
    expanded = []
    for step in base.iterations:
        # Reuse the stored groups. Only expand after the refined ranks failed.
        limit = cfg.candidates_per_pass
        if (
            step.stop in (StopReason.EXHAUSTED, StopReason.REPEATED)
            and settings.expanded_rank > limit
        ):
            expanded.append(step.number)
            limit = settings.expanded_rank
        for row in step.assessment.candidates:
            rank = row.source.original.evidence.rank
            if (
                step.signal
                and rank == step.signal.assessment.source.original.evidence.rank
            ):
                continue
            independent = all(
                strategies.association.compare(
                    original, row, s, cfg.period_tolerance
                ).relation
                == SignalRelation.INDEPENDENT
                for s in prior
            )
            a = support.assess(
                row, step.number, original, tuple(selected), independent, cfg, settings
            )
            if rank > limit:
                a = replace(
                    a,
                    detected=False,
                    recovery_rejections=(*a.recovery_rejections, "budget"),
                )
            audits.append(a)
    branches = explore(base, settings, tuple(selected), support, strategies)
    pool = [*audits[len(selected) :], *(a for b in branches for a in b.candidates)]
    # Compare proposals from every history on the same, unmodified data.
    for a in sorted(
        pool,
        key=lambda a: (
            -a.original.weakest_subset,
            -a.duration_snr,
            a.iteration,
            a.rank,
        ),
    ):
        if len(selected) >= settings.max_signals:
            break
        if not (a.detected and a.independent and a.original.supported):
            continue
        if any(
            strategies.association.compare(
                original, a.source, s, cfg.period_tolerance
            ).relation
            != SignalRelation.INDEPENDENT
            for s in prior
        ):
            continue
        check = reassess(
            original, a.candidate, a.duration_hours, tuple(selected), settings
        )
        if check.supported:
            prior.append(
                replace(
                    _signal(a.iteration, NumericalCurve(original), a.source),
                    candidate=a.candidate,
                )
            )
            selected.append(replace(a, original=check))
    final = tuple(
        replace(
            a,
            original=reassess(
                original,
                a.candidate,
                a.duration_hours,
                tuple(other for other in selected if other is not a),
                settings,
            ),
        )
        for a in selected
    )
    return SystemRecoveryResult(
        base,
        settings,
        tuple(audits),
        final,
        branches,
        tuple(expanded),
        sum(b.searched for b in branches),
    )


def search_adaptive(
    curve: NumericalCurve,
    config: MultiSignalConfig = _BASE,
    *,
    settings: AdaptiveSearchConfig = _SETTINGS,
    support: SignalSupportStrategy = _SUPPORT,
    strategies: MultiSignalStrategies = _METHODS,
) -> SystemRecoveryResult:
    """Run the Phase 15 path and a separately budgeted recovery pass."""
    return recover_system(
        search_system(curve, config, strategies=strategies),
        settings,
        support=support,
        strategies=strategies,
    )
