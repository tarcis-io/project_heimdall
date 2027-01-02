"""Reapply the single-pass pipeline to a normalized residual snapshot."""

from dataclasses import dataclass
from typing import Protocol

from heimdall.core import (
    AssessmentConfig,
    CandidateHandoff,
    MultiSignalConfig,
    RefinementConfig,
    ScientificReview,
    StrategyResult,
    TransitAssessment,
)

from ..arrays import NumericalCurve
from ..characterization import characterize_candidates
from ..detection import BLSDetector, rank_scales
from ..detrending import Detrender
from ..ephemeris import refine_ephemeris
from ..evaluation import evaluate_detrending
from ..modeling import assess_candidates
from ..multiscale import DurationFamily
from ..profiles import adaptive_profile, profile_candidates
from ..refinement import BoxRefiner, RefinementContext, refine_candidates
from ..review import review_candidates
from ..vetting import vet_candidates


class ResidualSearchStrategy(Protocol):
    def search(
        self, curve: NumericalCurve, settings: MultiSignalConfig
    ) -> ScientificReview: ...


class OptionalInference(Protocol):
    def __call__(
        self, curve: NumericalCurve, assessment: TransitAssessment
    ) -> StrategyResult | None: ...


@dataclass(frozen=True, slots=True)
class ResidualSearch:
    inference: OptionalInference | None = None

    def search(
        self, curve: NumericalCurve, settings: MultiSignalConfig
    ) -> ScientificReview:
        evaluation = evaluate_detrending(
            curve,
            (Detrender(2.0),),
            families=(DurationFamily(1, 12, settings.windows),),
        )
        search = rank_scales(evaluation, BLSDetector(settings.bls), settings.ranking)
        ctx = RefinementContext(curve, CandidateHandoff(search))
        boxes = refine_candidates(
            ctx,
            BoxRefiner(RefinementConfig(max_candidates=settings.candidates_per_pass)),
        )
        model = assess_candidates(
            curve,
            vet_candidates(curve, boxes),
            settings.physical,
            AssessmentConfig(profile_steps=0, bootstrap_draws=0),
        )
        inference = (
            tuple(self.inference(curve, a) for a in model.assessments)
            if self.inference
            else None
        )
        chars = characterize_candidates(model, inference=inference)
        timings = tuple(refine_ephemeris(curve, c) for c in chars.candidates)
        profiles = profile_candidates(curve, chars, timing=timings)
        return review_candidates(
            profiles,
            adaptive=tuple(adaptive_profile(curve, p) for p in profiles.candidates),
        )
