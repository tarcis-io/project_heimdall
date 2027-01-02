"""Observation-to-review execution. Every invocation owns its journal."""

import json
import platform
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version

from heimdall.core import (
    ExecutionProfile,
    InvalidInput,
    PreparationConfig,
    RawObservation,
    ScienceConfig,
    ScienceResult,
    ScienceSignal,
    ScienceStage,
    ScienceState,
    canonical,
    digest,
)

from .arrays import NumericalCurve
from .discovery import discover_transits
from .multisignal import MultiSignalStrategies, recover_system, search_system
from .normalization import normalize
from .quality import preprocess
from .science_pass import NUMERICAL, Journal, SciencePass, curve_digest
from .weak import search_weak


def environment() -> str:
    return canonical(
        dict(
            python=platform.python_version(),
            packages={
                name: version(name)
                for name in ("project-heimdall", "numpy", "scipy", "astropy")
            },
        )
    )


def describe_observations(products: tuple[RawObservation, ...]) -> str:
    # Include actual row content even for transformed inputs with archive provenance.
    return canonical(
        [
            dict(
                target=asdict(p.target),
                source=asdict(p.provenance),
                part=p.sector_or_quarter,
                release=p.data_release,
                pipeline=p.pipeline_version,
                column=p.flux_column,
                cadence=p.cadence_seconds,
                exposure=p.exposure_seconds,
                rows=len(p.rows),
                content=sha256(repr(p.rows).encode()).hexdigest(),
            )
            for p in products
        ]
    )


@dataclass(frozen=True, slots=True)
class PreparedScience:
    settings: PreparationConfig
    observations: str
    curve: NumericalCurve
    stages: tuple[ScienceStage, ...]


def _prepare(
    products: tuple[RawObservation, ...],
    info: str,
    cfg: PreparationConfig,
    log: Journal,
) -> PreparedScience:
    reports = log.run(
        "quality",
        "1",
        lambda: tuple(
            preprocess(p, quality_mask=cfg.quality_mask, gap_factor=cfg.gap_factor)
            for p in products
        ),
        lambda rs: [
            dict(
                mask=r.quality_mask,
                retained=r.retained,
                rejected=r.rejected_by_reason,
                segments=len(r.segments),
            )
            for r in rs
        ],
    )
    curve = log.run(
        "normalization",
        "4.1",
        lambda: NumericalCurve(
            normalize(reports[0], *reports[1:], policy=cfg.segments).curve
        ),
        lambda c: dict(
            curve=curve_digest(c),
            segments=[(s.start, s.stop, s.normalization_scale) for s in c.segments],
        ),
    )
    return PreparedScience(cfg, info, curve, tuple(log.stages))


@dataclass(frozen=True, slots=True)
class SciencePipeline:
    config: ScienceConfig = ScienceConfig()

    def prepare(
        self, first: RawObservation, *others: RawObservation
    ) -> PreparedScience:
        products = (first, *others)
        info = describe_observations(products)
        return _prepare(products, info, self.config.preparation, Journal(digest(info)))

    def run(
        self, first: RawObservation | PreparedScience, *others: RawObservation
    ) -> ScienceResult:
        cfg = self.config
        if isinstance(first, PreparedScience):
            if (
                others
                or cfg.preparation != first.settings
                or json.loads(first.stages[-1].evidence)["curve"]
                != curve_digest(first.curve)
            ):
                raise InvalidInput("Incompatible prepared observations")
            prepared = first
            info = first.observations
            log = Journal(digest(info), first.stages)
        else:
            products = (first, *others)
            info = describe_observations(products)
            log = Journal(digest(info))
            try:
                prepared = _prepare(products, info, cfg.preparation, log)
            except InvalidInput:
                return ScienceResult(
                    cfg.manifest,
                    environment(),
                    info,
                    ScienceState.INVALID,
                    tuple(log.stages),
                    (),
                    ("invalid_observation",),
                )
        curve = prepared.curve
        log.record("configuration", "16.0", "ok", cfg.fingerprint)
        signals: tuple[ScienceSignal, ...] = ()
        if (
            len(curve.times) < cfg.search.minimum_samples
            or curve.times[-1] - curve.times[0] < cfg.search.bls.min_period_days
        ):
            log.record("search", "15.1", "skipped", "insufficient observations")
            state = ScienceState.INSUFFICIENT
        else:
            methods = MultiSignalStrategies(search=SciencePass(cfg, log))
            try:
                base = log.run(
                    "iterative_search",
                    "15.0",
                    lambda: search_system(curve, cfg.search, strategies=methods),
                    lambda r: dict(
                        stop=r.stop,
                        passes=[
                            dict(
                                number=i.number,
                                relations=[asdict(a) for a in i.associations],
                                selected=asdict(i.signal.candidate)
                                if i.signal
                                else None,
                                removal=i.removal.mode if i.removal else None,
                                stop=i.stop,
                            )
                            for i in r.iterations
                        ],
                    ),
                )
                # Retain accepted Phase 15 signals if adaptive expansion fails.
                signals = tuple(
                    ScienceSignal(
                        s.candidate,
                        s.duration_hours,
                        s.iteration,
                        log.passes[id(s.assessment.source)],
                        s.assessment.source.original.evidence.rank,
                        0,
                        s.assessment.source.decision.route.value,
                        True,
                        s.assessment.state.value == "follow_up",
                    )
                    for s in base.signals
                )
                recovered = log.run(
                    "recovery",
                    "15.1",
                    lambda: recover_system(base, cfg.recovery, strategies=methods),
                    lambda r: dict(
                        branches=[
                            (
                                b.number,
                                b.parent,
                                b.iteration,
                                b.searched,
                                b.retained,
                                b.stop,
                            )
                            for b in r.branches
                        ],
                        expanded=r.expanded,
                        signals=[
                            dict(
                                iteration=a.iteration,
                                rank=a.rank,
                                branch=a.branch,
                                blockers=a.source.blockers,
                                cautions=a.source.cautions,
                                original=asdict(a.original),
                            )
                            for a in r.signals
                        ],
                    ),
                )
                signals = tuple(
                    ScienceSignal(
                        a.candidate,
                        a.duration_hours,
                        a.iteration,
                        log.passes[id(a.source.source)],
                        a.rank,
                        a.branch,
                        a.source.source.decision.route.value,
                        a.original.supported,
                        a.follow_up,
                    )
                    for a in recovered.signals
                )
                if signals:
                    log.limitations.append("uncalibrated_measurements")
                if cfg.profile == ExecutionProfile.EXPERIMENTAL:
                    if calibration := cfg.morphology:
                        from .detection import MorphologyDetector

                        log.run(
                            "morphology",
                            "15.2",
                            lambda: discover_transits(
                                recovered,
                                calibration,
                                detector=MorphologyDetector(calibration.settings),
                            ),
                            lambda r: dict(
                                maximum=r.maximum, groups=[asdict(g) for g in r.groups]
                            ),
                        )
                    exposures = {
                        s.report.observation.exposure_seconds for s in curve.segments
                    }
                    if len(exposures) == 1:
                        log.run(
                            "weak",
                            "15.3",
                            lambda: (
                                search_weak(
                                    curve, exposures.pop(), cfg.weak.settings, cfg.weak
                                )
                                if cfg.weak
                                else search_weak(curve, exposures.pop())
                            ),
                            lambda w: dict(
                                maximum=w.maximum,
                                review=[asdict(p) for p in w.review],
                                calibrated=cfg.weak is not None,
                            ),
                        )
                    else:
                        log.record("weak", "15.3", "skipped", "mixed exposure times")
                        log.limitations.append("mixed_exposures")
                state = ScienceState.EMPTY if not signals else ScienceState.LIMITED
            except (InvalidInput, *NUMERICAL) as exc:
                log.limitations.append(str(exc))
                state = ScienceState.LIMITED if signals else ScienceState.NUMERICAL
        return ScienceResult(
            cfg.manifest,
            environment(),
            info,
            state,
            tuple(log.stages),
            signals,
            tuple(dict.fromkeys(log.limitations)),
        )
