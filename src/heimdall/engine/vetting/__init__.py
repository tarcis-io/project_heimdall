"""Bounded diagnostic checks on preferred parameters, preserving all decisions."""

from dataclasses import replace
from typing import Protocol

import numpy as np

from heimdall.core import (
    AnalysisConfig,
    Comparison,
    Diagnostics,
    ErrorModel,
    Finding,
    InvalidInput,
    RefinementResult,
    ScanKind,
    TransitCandidate,
    VettedCandidate,
    VettingConfig,
    VettingEvidence,
    VettingResult,
)

from ..arrays import NumericalCurve
from ..refinement import RefinementContext
from .calibration import calibrate_depth, interval_coverage
from .events import compare, measure, morphology, periods, windows
from .phase import secondary_scan, significance

__all__ = [
    "DiagnosticCheck",
    "calibrate_depth",
    "inspect_candidate",
    "interval_coverage",
    "vet_candidates",
    "secondary_scan",
    "significance",
]


_DEFAULT = VettingConfig()


class DiagnosticCheck(Protocol):
    """Extensions consume immutable diagnostics and append one named finding."""

    def __call__(self, diagnostics: Diagnostics, /) -> VettingEvidence: ...


def inspect_candidate(
    curve: NumericalCurve,
    c: TransitCandidate,
    hours: float,
    settings: VettingConfig = _DEFAULT,
) -> Diagnostics:
    if curve.detrending or not 0 < hours < 24 * c.period_days or len(curve.times) < 2:
        raise InvalidInput("Use original normalized samples and a valid duration")
    regions = windows(curve, c, hours, settings)
    events, x, y = measure(curve, regions, hours)
    n = settings.min_per_group
    limit = settings.contrast_limit
    odd = compare(
        tuple(e for e in events if e.cycle % 2),
        tuple(e for e in events if not e.cycle % 2),
        n,
    )
    pivot = len(events) // 2
    split = compare(events[:pivot], events[pivot:], n)
    shape = morphology(x, y, hours, c.period_days)
    aliases = periods(curve, c, hours, settings)
    assessment = secondary_scan(curve, c, hours, settings)
    dip = assessment.scan(ScanKind.FREE).best(ErrorModel.EVENT)
    bright = assessment.scan(ScanKind.INVERTED).best(ErrorModel.EVENT)
    second = dip.signal if dip else None
    inverse = bright.signal if bright else None
    record_support = assessment.primary_events >= n
    excluded = tuple((w.cycle, w.reason) for w in regions if w.reason)
    evidence = []

    def record(name: str, available: bool, flag: bool, reason: str) -> None:
        status = (
            Finding.INCONCLUSIVE
            if not available
            else Finding.REVIEW
            if flag
            else Finding.MEASURED
        )
        evidence.append(VettingEvidence(name, status, reason))

    def contrast(name: str, groups: Comparison | None) -> None:
        record(
            name,
            groups is not None,
            groups is not None
            and abs(groups.first_depth_ppm - groups.second_depth_ppm)
            >= limit * groups.difference_error_ppm,
            "Depth contrast across disjoint events",
        )

    contrast("odd_even", odd)
    contrast("early_late", split)
    record(
        "odd_even_duration",
        odd is not None
        and min(odd.first_duration_hours, odd.second_duration_hours) > 0,
        odd is not None
        and abs(odd.first_duration_hours - odd.second_duration_hours) > 0.25 * hours,
        "Odd and even positive-deficit widths differ by over a quarter duration",
    )
    record(
        "timing",
        split is not None
        and min(split.first_duration_hours, split.second_duration_hours) > 0,
        split is not None and abs(split.timing_shift_hours) > 0.2 * hours,
        "Early and late median centroids differ by over a fifth of a duration",
    )
    for label, signal in (("secondary", second), ("inverted", inverse)):
        record(
            label,
            signal is not None and (label == "inverted" or record_support),
            signal is not None and abs(signal.depth_ppm) >= limit * signal.error_ppm,
            "Largest signed off-primary contrast on the phase grid",
        )
    record(
        "primary_secondary_support",
        record_support and second is not None,
        False,
        "Both primary and secondary require bilateral support",
    )
    primary = next((a for a in aliases if a.ratio == 1), None)
    record(
        "aliases",
        primary is not None and len(aliases) > 1,
        primary is not None
        and any(
            a.ratio != 1
            and a.depth_ppm > 1.5 * max(0, primary.depth_ppm)
            and a.missing == 0
            for a in aliases
        ),
        "Alternative period with deeper repeated dips",
    )
    record(
        "missing",
        primary is not None,
        primary is not None and primary.missing > 0,
        "Supported windows with nonpositive depth",
    )
    record(
        "shape",
        shape is not None,
        shape is not None and (shape.flat_fraction < 0.2 or shape.asymmetry > 0.5),
        "Short flat bottom or asymmetric binned profile",
    )
    record(
        "boundaries",
        bool(regions),
        bool(excluded),
        "Unsupported primary windows at gaps, edges or sparse coverage",
    )
    record(
        "quality",
        bool(events) and curve.quality is not None,
        any(e.quality_flags for e in events),
        "Retained in-event quality bits",
    )
    record(
        "outliers",
        bool(events),
        any(e.largest_share > 0.8 for e in events),
        "Single sample dominates positive deficit",
    )
    record(
        "baseline",
        bool(events),
        any(
            e.baseline_step_ppm > max(abs(e.depth_ppm), limit * e.error_ppm)
            for e in events
        ),
        "Sideband level change exceeds event scale",
    )
    return Diagnostics(
        events,
        odd,
        split,
        second,
        inverse,
        aliases,
        shape,
        tuple(evidence),
        excluded,
        assessment,
    )


def vet_candidates(
    original: NumericalCurve,
    result: RefinementResult,
    settings: VettingConfig = _DEFAULT,
    checks: tuple[DiagnosticCheck, ...] = (),
) -> VettingResult:
    """Validate the original snapshot and preserve candidate order, rank and selection."""

    RefinementContext(original, result.handoff)
    vetted = []
    for ref in result.candidates:
        p = ref.preferred
        data = inspect_candidate(original, p.candidate, p.duration_hours, settings)
        evidence = data.evidence + tuple(check(data) for check in checks)
        if len({e.name for e in evidence}) != len(evidence):
            raise InvalidInput("Duplicate diagnostic names")
        vetted.append(VettedCandidate(ref, replace(data, evidence=evidence)))
    return VettingResult(
        result,
        settings,
        AnalysisConfig(
            "eclipse-diagnostics", "1.1.0", parameters=(("numpy", np.__version__),)
        ),
        tuple(vetted),
    )
