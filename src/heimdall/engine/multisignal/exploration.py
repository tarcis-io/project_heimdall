"""Budgeted residual alternatives. Never remove a detection-only candidate."""

from dataclasses import dataclass, replace

from heimdall.core import (
    AdaptiveSearchConfig,
    LightCurve,
    MultiSignalResult,
    RecoveredSignal,
    RemovalMode,
    ResidualBranch,
    SignalRelation,
    SignalSupportAssessment,
    StopReason,
)

from ..arrays import NumericalCurve
from ..eligibility import assess_follow_up
from .pipeline import MultiSignalStrategies, _signal
from .support import SignalSupportStrategy


@dataclass(frozen=True, slots=True)
class _Path:
    parent: int
    curve: LightCurve
    indices: tuple[int, ...]
    target: RecoveredSignal
    prior: tuple[RecoveredSignal, ...]
    score: float


def explore(
    base: MultiSignalResult,
    settings: AdaptiveSearchConfig,
    peers: tuple[SignalSupportAssessment, ...],
    support: SignalSupportStrategy,
    methods: MultiSignalStrategies,
) -> tuple[ResidualBranch, ...]:
    """Continue at the budget boundary or revisit the first mask in beam mode."""
    if (
        not base.signals
        or not settings.extra_searches
        or len(peers) >= settings.max_signals
    ):
        return ()
    queue = []
    if base.stop == StopReason.BUDGET:
        queue.append(
            _Path(
                0,
                base.residual,
                base.iterations[-1].input_indices,
                base.signals[-1],
                base.signals,
                0.0,
            )
        )
    if settings.beam_width > 1 and base.iterations[0].stop is None:
        queue.append(
            _Path(
                0,
                base.original,
                base.iterations[0].input_indices,
                base.signals[0],
                base.signals[:1],
                0.0,
            )
        )
    branches: list[ResidualBranch] = []
    visited = {(base.original.times, base.original.fluxes)}
    visited.update(
        (s.removal.residual.times, s.removal.residual.fluxes)
        for s in base.iterations
        if s.removal and not s.stop
    )
    spent = 0
    while queue and spent < settings.extra_searches:
        children = []
        for path in queue:
            target = path.target
            cfg = base.settings.removal
            diagnostics = target.timing.primary.diagnostics
            if settings.adaptive_mask and diagnostics:
                # Pad each side by two empirical RMS timing residuals.
                cfg = replace(
                    cfg,
                    mask_width=min(
                        cfg.mask_width,
                        1.1
                        + 4 * diagnostics.rms_seconds / (3600 * target.duration_hours),
                    ),
                )
            modes = (cfg.mode, RemovalMode.MASK, RemovalMode.BOX)[: settings.beam_width]
            for mode in dict.fromkeys(modes):
                if spent >= settings.extra_searches:
                    break
                p = methods.removal.remove(
                    path.curve, path.indices, target, replace(cfg, mode=mode)
                )
                if p is None:
                    continue
                key = (p.residual.times, p.residual.fluxes)
                if key in visited:
                    continue
                visited.add(key)
                number = len(branches) + 1
                iteration = target.iteration + 1
                stop = methods.stopping.check(
                    p, len(base.original.times), base.settings
                )
                options = []
                if not stop:
                    spent += 1
                    curve = NumericalCurve(p.residual)
                    config = replace(
                        base.settings,
                        candidates_per_pass=max(
                            settings.expanded_rank, base.settings.candidates_per_pass
                        ),
                    )
                    review = methods.search.search(curve, config)
                    for row in assess_follow_up(review).candidates:
                        if (
                            row.source.original.evidence.rank
                            > config.candidates_per_pass
                        ):
                            continue
                        independent = all(
                            methods.association.compare(
                                base.original, row, s, config.period_tolerance
                            ).relation
                            == SignalRelation.INDEPENDENT
                            for s in path.prior
                        )
                        a = support.assess(
                            row,
                            iteration,
                            base.original,
                            peers,
                            independent,
                            config,
                            settings,
                        )
                        options.append(replace(a, branch=number))
                        if a.removal_eligible and iteration < settings.max_signals:
                            signal = _signal(iteration, curve, row)
                            children.append(
                                _Path(
                                    number,
                                    p.residual,
                                    p.indices,
                                    signal,
                                    (*path.prior, signal),
                                    path.score + a.duration_snr,
                                )
                            )
                branches.append(
                    ResidualBranch(
                        number,
                        path.parent,
                        iteration,
                        target,
                        p,
                        cfg.mask_width,
                        stop,
                        not stop,
                        tuple(options),
                        False,
                    )
                )
        queue = sorted(children, key=lambda x: -x.score)[: settings.beam_width]
        for child in queue:
            idx = child.parent - 1
            branches[idx] = replace(branches[idx], retained=True)
    return tuple(branches)
