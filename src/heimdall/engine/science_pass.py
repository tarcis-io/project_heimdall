"""Instrument the established residual-search stages without exposing labels."""

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    ExecutionProfile,
    InvalidInput,
    MultiSignalConfig,
    ScienceConfig,
    ScienceStage,
    ScientificReview,
    StrategyResult,
    TransitAssessment,
    canonical,
    digest,
)

from .arrays import NumericalCurve
from .characterization import characterize_candidates
from .detection import BLSDetector, rank_scales
from .detrending import Detrender
from .ephemeris import refine_ephemeris
from .evaluation import evaluate_detrending
from .inference import infer_strategy
from .modeling import assess_candidates
from .multiscale import DurationFamily
from .noise import NoiseCharacterizer
from .profiles import adaptive_profile, profile_candidates
from .refinement import BoxRefiner, RefinementContext, refine_candidates
from .review import review_candidates
from .vetting import vet_candidates

NUMERICAL = (ArithmeticError, np.linalg.LinAlgError)


class Journal:
    """Run-local append-only record. Include deterministic outputs in the chain."""

    def __init__(self, root: str, previous: tuple[ScienceStage, ...] = ()) -> None:
        self.root = root
        self.stages = list(previous)
        self.limitations: list[str] = []
        self.number = 0
        self.passes: dict[int, int] = {}

    def record(
        self, name: str, version: str, state: str, summary: object, elapsed: float = 0.0
    ) -> None:
        payload = json.dumps(
            summary,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=lambda x: x.item(),
        )
        source = self.stages[-1].fingerprint if self.stages else self.root
        self.stages.append(
            ScienceStage(name, version, self.number, state, source, payload, elapsed)
        )

    def run[T](
        self,
        name: str,
        version: str,
        compute: Callable[[], T],
        describe: Callable[[T], object],
    ) -> T:
        start = perf_counter()
        try:
            value = compute()
        except (InvalidInput, *NUMERICAL) as exc:
            self.record(
                name, version, "failed", {"error": str(exc)}, perf_counter() - start
            )
            raise
        self.record(name, version, "ok", describe(value), perf_counter() - start)
        return value


def curve_digest(curve: NumericalCurve) -> str:
    return digest(
        canonical(
            [
                x.tobytes().hex()
                for x in (curve.times, curve.fluxes, curve.uncertainties, curve.quality)
                if x is not None
            ]
        )
    )


class SciencePass:
    """One recorded pass per original, residual or alternative branch."""

    def __init__(self, cfg: ScienceConfig, log: Journal) -> None:
        self.cfg = cfg
        self.log = log

    def posterior(
        self, curve: NumericalCurve, row: TransitAssessment
    ) -> StrategyResult | None:
        try:
            result = self.log.run(
                "inference",
                "11.3",
                lambda: infer_strategy(curve, row, self.cfg.inference),
                lambda r: dict(
                    method=r.attempts[-1].strategy,
                    failures=r.attempts[-1].failures,
                    parameters=[asdict(p) for p in r.parameters],
                    grazing_mass=r.attempts[-1].grazing_mass,
                ),
            )
        except (InvalidInput, *NUMERICAL):
            self.log.limitations.append("posterior_unavailable")
            return None
        if result.attempts[-1].failures:
            self.log.limitations.append("posterior_failed")
        return result

    def search(
        self, curve: NumericalCurve, settings: MultiSignalConfig
    ) -> ScientificReview:
        cfg, log = self.cfg, self.log
        log.number += 1
        log.record(
            "pass",
            "16.0",
            "ok",
            dict(
                samples=len(curve.times),
                curve=curve_digest(curve),
                rank_budget=settings.candidates_per_pass,
            ),
        )
        evaluation = log.run(
            "detrending_and_noise",
            "6.1",
            lambda: evaluate_detrending(
                curve,
                (Detrender(2.0),),
                NoiseCharacterizer(durations_hours=cfg.noise_hours),
                families=(DurationFamily(1, 12, settings.windows),),
            ),
            lambda e: dict(
                original=[asdict(d) for d in e.original_noise.durations],
                scales=[
                    dict(
                        window_days=s.scale.window_days,
                        noise=[asdict(d) for d in s.noise.durations],
                        skipped=s.skipped_fraction,
                        fallback=s.fallback_fraction,
                    )
                    for s in e.configurations
                ],
            ),
        )
        ranked = log.run(
            "detection",
            "7.2",
            lambda: rank_scales(
                evaluation, BLSDetector(settings.bls), settings.ranking
            ),
            lambda r: [
                dict(
                    peak=asdict(g.members[0].peak),
                    score=g.score,
                    harmonic=g.harmonic_of_primary,
                )
                for g in r.groups
            ],
        )
        boxes = log.run(
            "refinement",
            "8.1",
            lambda: refine_candidates(
                RefinementContext(curve, CandidateHandoff(ranked)),
                BoxRefiner(
                    replace(cfg.refinement, max_candidates=settings.candidates_per_pass)
                ),
            ),
            lambda r: [
                dict(
                    status=c.primary.status,
                    reliability=c.quality.reliability,
                    candidate=asdict(c.preferred.candidate),
                )
                for c in r.candidates
            ],
        )
        vetted = log.run(
            "vetting",
            "9.1",
            lambda: vet_candidates(curve, boxes, cfg.vetting),
            lambda v: [
                [asdict(f) for f in c.diagnostics.evidence] for c in v.candidates
            ],
        )
        model = log.run(
            "physical",
            "10.1",
            lambda: assess_candidates(curve, vetted, settings.physical, cfg.assessment),
            lambda m: [
                dict(
                    status=a.fit.status,
                    uncertainty=a.fit.uncertainty,
                    orbit=asdict(a.fit.solution.orbit) if a.fit.solution else None,
                    warnings=a.fit.solution.warnings if a.fit.solution else (),
                    constraints=[p.state for p in a.parameters],
                )
                for a in m.assessments
            ],
        )
        for a in model.assessments:
            if not a.fit.solution:
                log.limitations.append("physical_" + a.fit.status.value)
        if cfg.profile == ExecutionProfile.DEEP:
            inference = tuple(self.posterior(curve, a) for a in model.assessments)
        else:
            log.record("inference", "11.3", "skipped", "disabled by profile")
            inference = None
        chars = log.run(
            "characterization",
            "12",
            lambda: characterize_candidates(model, cfg.cycles, inference=inference),
            lambda cs: [
                dict(
                    posterior=c.posterior_state,
                    prediction=asdict(c.prediction) if c.prediction else None,
                )
                for c in cs.candidates
            ],
        )
        timings = log.run(
            "timing",
            "12.1",
            lambda: tuple(
                refine_ephemeris(curve, c, cfg.timing) for c in chars.candidates
            ),
            lambda ts: [
                dict(
                    state=t.state,
                    flags=t.flags,
                    ephemeris=asdict(t.ephemeris) if t.ephemeris else None,
                )
                for t in ts
            ],
        )
        profiles = log.run(
            "folding",
            "13",
            lambda: profile_candidates(curve, chars, cfg.folding, timing=timings),
            lambda ps: [
                dict(
                    depth=asdict(p.primary.depth),
                    bins=[asdict(b) for b in p.primary.bins],
                )
                for p in ps.candidates
            ],
        )
        adaptive = log.run(
            "adaptive_profile",
            "13.1",
            lambda: tuple(
                adaptive_profile(curve, p, cfg.adaptive) for p in profiles.candidates
            ),
            lambda ps: [
                dict(
                    depth_ppm=p.depth_ppm,
                    intervals=[asdict(i) for i in p.intervals],
                    effective_events=p.effective_events,
                )
                for p in ps
            ],
        )
        review = log.run(
            "prioritization",
            "14.1",
            lambda: review_candidates(profiles, cfg.priority, adaptive=adaptive),
            lambda r: [
                dict(
                    rank=c.original.evidence.rank,
                    decision=asdict(c.decision),
                    flags=[asdict(f) for f in c.evidence.flags],
                )
                for c in r.candidates
            ],
        )
        log.passes.update((id(row), log.number) for row in review.candidates)
        return review
