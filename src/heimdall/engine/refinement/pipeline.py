"""Bounded, independent candidate reconstruction. No detection is promoted here."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from heimdall.core import (
    AnalysisConfig,
    Association,
    Baseline,
    CandidateHandoff,
    CandidateRefinement,
    DetectionPeak,
    FitStatus,
    FitStep,
    InvalidInput,
    RefinementConfig,
    RefinementPath,
    RefinementResult,
)

from ..arrays import NumericalCurve
from .baseline import reconstruct
from .fitting import fit_box
from .reliability import diagnose
from .windows import predict_windows


@dataclass(frozen=True, slots=True)
class RefinementContext:
    original: NumericalCurve
    handoff: CandidateHandoff

    def __post_init__(self) -> None:
        curve = self.original
        if curve.detrending:
            raise InvalidInput("Refinement requires the original normalized snapshot")
        for search in self.handoff.search.searches:
            n = len(curve.times)
            if (
                (curve.normalization is None) != (search.normalization is None)
                or search.samples + len(search.excluded_indices) != n
                or (
                    curve.normalization
                    and (
                        curve.normalization.sources != search.sources
                        or curve.normalization.config != search.normalization
                    )
                )
            ):
                raise InvalidInput("Incompatible refinement inputs")
            times = np.delete(curve.times, search.excluded_indices)
            if (
                times[0] != search.reference_bjd
                or times[-1] - times[0] != search.baseline_days
            ):
                raise InvalidInput("Incompatible search timing")


class CandidateRefiner(Protocol):
    @property
    def config(self) -> AnalysisConfig: ...
    @property
    def settings(self) -> RefinementConfig: ...
    def refine(
        self, context: RefinementContext, group: Association
    ) -> CandidateRefinement: ...


def refine_path(
    original: NumericalCurve,
    peak: DetectionPeak,
    settings: RefinementConfig,
    mask: float,
    baseline: Baseline,
) -> RefinementPath:
    """Independently reconstruct from the original input on every iteration."""
    if original.detrending or baseline not in settings.baselines:
        raise InvalidInput("Expected original samples and a configured baseline")
    current = peak.candidate
    hours = peak.duration_hours
    steps = []
    status = FitStatus.LIMIT
    for i in range(settings.iterations):
        try:
            windows = predict_windows(original, current, hours, mask, settings)
        except OverflowError:
            steps.append(FitStep(current, hours, (), None, None))
            status = FitStatus.TOO_MANY
            break
        local = reconstruct(original, windows, baseline)
        if sum(w.reason is None for w in local.windows) < settings.min_events:
            status = (
                FitStatus.INVALID
                if any(w.reason == "invalid_baseline" for w in local.windows)
                else FitStatus.SUPPORT
            )
            steps.append(FitStep(current, hours, local.windows, None, None))
            break
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                fit = fit_box(original, local, current, hours, i, settings)
        except FloatingPointError:
            status = FitStatus.NUMERICAL
            steps.append(FitStep(current, hours, local.windows, None, None))
            break
        if fit is None:
            steps.append(FitStep(current, hours, local.windows, None, None))
            status = FitStatus.NO_DIP
            break
        candidate = fit.candidate
        drift = max(
            abs(
                (candidate.epoch_bjd_tdb - current.epoch_bjd_tdb)
                + w.cycle * (candidate.period_days - current.period_days)
            )
            for w in local.windows
        )
        change = max(
            drift * 24 / hours,
            abs(fit.duration_hours / hours - 1),
            abs(candidate.fractional_depth / current.fractional_depth - 1),
        )
        steps.append(FitStep(current, hours, local.windows, fit, change))
        if change <= settings.tolerance:
            status = FitStatus.CONVERGED
            break
        current, hours = candidate, fit.duration_hours
    return RefinementPath(mask, baseline, status, tuple(steps))


def _spread(paths: tuple[RefinementPath, ...]) -> float | None:
    depths = [p.final.candidate.fractional_depth for p in paths if p.final is not None]
    return (max(depths) - min(depths)) * 1e6 if len(depths) > 1 else None


@dataclass(frozen=True, slots=True)
class BoxRefiner:
    settings: RefinementConfig = RefinementConfig()

    @property
    def config(self) -> AnalysisConfig:
        return AnalysisConfig(
            "local-box", "1.1.0", parameters=(("numpy", np.__version__),)
        )

    def refine(
        self, context: RefinementContext, group: Association
    ) -> CandidateRefinement:
        settings = self.settings
        paths = tuple(
            refine_path(context.original, group.members[0].peak, settings, m, b)
            for b in settings.baselines
            for m in settings.masks
        )
        return CandidateRefinement(
            group,
            paths,
            _spread(tuple(p for p in paths if p.baseline == paths[0].baseline)),
            _spread(tuple(p for p in paths if p.mask == paths[0].mask)),
            diagnose(context.original, group.members[0].peak, paths, settings),
        )


_DEFAULT = BoxRefiner()


def refine_candidates(
    context: RefinementContext, refiner: CandidateRefiner = _DEFAULT
) -> RefinementResult:
    settings = refiner.settings
    groups = context.handoff.selected[: settings.max_candidates]
    return RefinementResult(
        context.handoff,
        refiner.config,
        settings,
        tuple(refiner.refine(context, g) for g in groups),
    )
