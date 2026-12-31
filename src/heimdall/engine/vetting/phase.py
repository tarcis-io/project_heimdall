"""Off-primary phase scans with a shared trial grid and explicit event support."""

from math import sqrt

import numpy as np

from heimdall.core import (
    AnalysisConfig,
    AssessmentState,
    CalibrationDomain,
    ErrorModel,
    InvalidInput,
    PhaseSignal,
    ScanKind,
    SecondaryAssessment,
    SecondaryEvent,
    SecondaryHypothesis,
    SecondaryScanResult,
    SecondarySupport,
    TransitCandidate,
    TrendEstimate,
    VettingCalibrationProfile,
    VettingConfig,
    VettingSignificance,
)

from ..arrays import NumericalCurve
from ..noise import NoiseCharacterizer
from ..refinement.baseline import Vector
from .events import windows


def support_level(n: int) -> SecondarySupport:
    if n < 2:
        return SecondarySupport.INSUFFICIENT
    if n == 2:
        return SecondarySupport.VERY_LIMITED
    if n == 3:
        return SecondarySupport.LIMITED
    return SecondarySupport.MODERATE if n < 6 else SecondarySupport.EXTENDED


def _hypothesis(
    signal: PhaseSignal,
    cycles: Vector,
    depths: Vector,
    errors: Vector,
    band_errors: Vector,
    samples: Vector,
    precision: float | None,
) -> SecondaryHypothesis:
    n = len(depths)
    total = float(depths.sum())
    shares = abs(depths) / abs(depths).sum()
    events = tuple(
        SecondaryEvent(
            int(c),
            float(d),
            float(e),
            float(err),
            int(k),
            float(f),
            float((total - d) / (n - 1)),
        )
        for c, d, e, err, k, f in zip(
            cycles, depths, errors, band_errors, samples, shares, strict=True
        )
    )
    # The variance of center minus two equally weighted independent reference
    # bands is 1.5 times one bin's variance. Treat this as a sensitivity model.
    floor = None if precision is None else precision * sqrt(1.5 / n)
    measurement = float(np.linalg.norm(errors)) / n
    prior = max(measurement, floor or 0.0, 1e-9)
    # Four prior degrees of freedom prevent a near-zero two-event scatter
    # from dominating. The prior already contains measurement noise.
    regularized = max(
        measurement, sqrt(((n - 1) * signal.error_ppm**2 + 4 * prior**2) / (n + 3))
    )
    return SecondaryHypothesis(
        signal,
        events,
        support_level(n),
        floor,
        regularized,
        float(1 / (shares @ shares)),
        float(max(shares)),
        max(abs(e.omitted_depth_ppm - signal.depth_ppm) for e in events),
        (float(depths[: n // 2].mean()), float(depths[n // 2 :].mean()))
        if n >= 4
        else None,
    )


def _trials(
    curve: NumericalCurve,
    c: TransitCandidate,
    hours: float,
    cfg: VettingConfig,
    margin: float,
    exclude: PhaseSignal | None,
    precision: dict[float, float | None],
) -> tuple[tuple[SecondaryHypothesis, ...], tuple[int, ...], tuple[int, ...]]:
    p = c.period_days
    t, y, dy = curve.times, curve.fluxes, curve.uncertainties
    cycles = (t - c.epoch_bjd_tdb) / p
    usable = abs(cycles - np.rint(cycles)) * p * 24 > margin * hours
    if exclude:
        delta = cycles - exclude.phase
        usable &= abs(delta - np.rint(delta)) * p * 24 > 0.75 * exclude.duration_hours
    edges = np.unique(
        [
            0,
            *(s.start for s in curve.segments),
            *(1 + np.flatnonzero(np.diff(t) > 5 * np.median(np.diff(t)))),
        ]
    )
    segment = np.searchsorted(edges, np.arange(len(t)), side="right")
    trials = []
    attempts = []
    eligible = []
    for i in range(1, cfg.phase_bins):
        phase = i / cfg.phase_bins
        number = np.rint(cycles - phase)
        offset = (cycles - phase - number) * p * 24
        for width in (hours / 2, hours):
            if min(phase, 1 - phase) * p * 24 < margin * hours + width / 2:
                continue
            attempts.append(i)
            nearby = usable & (abs(offset) <= 1.5 * width)
            keys = number[nearby].astype(np.int64) * (len(edges) + 1) + segment[nearby]
            unique, index = np.unique(keys, return_inverse=True)
            band = np.where(
                abs(offset[nearby]) <= width / 2, 1, np.where(offset[nearby] < 0, 0, 2)
            )
            bins = index * 3 + band
            counts = np.bincount(bins, minlength=len(unique) * 3).reshape(-1, 3)
            good = counts.min(axis=1) >= 2
            n = int(good.sum())
            if n < cfg.min_per_group:
                continue
            eligible.append(i)
            sums = np.bincount(bins, weights=y[nearby], minlength=counts.size).reshape(
                -1, 3
            )
            left, center, right = (sums[good] / counts[good]).T
            depths = ((left + right) / 2 - center) * 1e6
            depth = float(depths.mean())
            if (
                float(left.mean() - center.mean()) * depth <= 0
                or float(right.mean() - center.mean()) * depth <= 0
            ):
                continue
            noise = float(np.std(depths, ddof=1)) / sqrt(n)
            sigma = 0.0 if dy is None else float(np.median(dy[nearby])) * 1e6
            a, b, d = counts[good].T
            variances = 1 / b + 0.25 / a + 0.25 / d
            floor = sigma * sqrt(float(variances.sum())) / n
            signal = PhaseSignal(
                phase,
                width,
                depth,
                max(noise, floor, 1e-9),
                n,
                depth / (1e6 * c.fractional_depth),
            )
            # Recenter per band before squaring to avoid cancellation at unit flux.
            # This event-level diagnostic is separate from the scan statistic.
            residual = y[nearby] - sums.ravel()[bins] / counts.ravel()[bins]
            scatter = np.bincount(
                bins, weights=residual**2, minlength=counts.size
            ).reshape(-1, 3)
            sem2 = scatter[good] / (counts[good] * (counts[good] - 1))
            band_errors = 1e6 * np.sqrt(sem2 @ np.array([0.25, 1.0, 0.25]))
            event_cycles = unique[good] // (len(edges) + 1)
            trials.append(
                _hypothesis(
                    signal,
                    event_cycles.astype(float),
                    depths,
                    sigma * np.sqrt(variances),
                    band_errors,
                    b.astype(float),
                    precision[width],
                )
            )
    return tuple(trials), tuple(attempts), tuple(eligible)


def assess_secondary(
    curve: NumericalCurve,
    c: TransitCandidate,
    hours: float,
    cfg: VettingConfig,
    primary_events: int,
) -> SecondaryAssessment:
    """Use the same noise estimate for every competing phase and mask."""
    t = curve.times
    cycles = (t - c.epoch_bjd_tdb) / c.period_days
    mask = tuple(
        map(
            int,
            np.flatnonzero(
                abs(cycles - np.rint(cycles)) * c.period_days * 24 <= 0.75 * hours
            ),
        )
    )
    masked = curve.remove_trend(
        TrendEstimate(
            AnalysisConfig("exclude-primary", "1.0"),
            (1.0,) * len(t),
            (1,) * len(t),
            mask,
            (),
        )
    )
    noise = NoiseCharacterizer(
        (hours / 2, hours), max_gap_days=5 * float(np.median(np.diff(t)))
    )(masked)
    precision = {a.estimates[0].hours: a.robust_ppm for a in noise.alignments}
    trials, attempts, eligible = _trials(curve, c, hours, cfg, 0.75, None, precision)
    positive = tuple(v for v in trials if v.signal.depth_ppm > 0)
    free = SecondaryScanResult(ScanKind.FREE, len(attempts), len(eligible), positive)
    best = free.best(ErrorModel.EVENT)
    middle = cfg.phase_bins // 2
    quarter = round(cfg.phase_bins / 4)

    def subset(kind: ScanKind, indices: set[int], sign: int) -> SecondaryScanResult:
        return SecondaryScanResult(
            kind,
            sum(i in indices for i in attempts),
            sum(i in indices for i in eligible),
            tuple(
                v
                for v in trials
                if round(v.signal.phase * cfg.phase_bins) in indices
                and sign * v.signal.depth_ppm > 0
            ),
        )

    def control(
        kind: ScanKind, margin: float, exclude: PhaseSignal | None
    ) -> SecondaryScanResult:
        values, a, e = _trials(curve, c, hours, cfg, margin, exclude, precision)
        return SecondaryScanResult(
            kind, len(a), len(e), tuple(v for v in values if v.signal.depth_ppm < 0)
        )

    scans = (
        free,
        subset(ScanKind.TARGETED, {middle - 1, middle, middle + 1}, 1),
        subset(ScanKind.MATCHED, {quarter, cfg.phase_bins - quarter}, -1),
        SecondaryScanResult(
            ScanKind.INVERTED,
            len(attempts),
            len(eligible),
            tuple(v for v in trials if v.signal.depth_ppm < 0),
        ),
        control(ScanKind.WIDE, 1.25, None),
        control(ScanKind.EXCLUDED, 0.75, best.signal if best else None),
        SecondaryScanResult(ScanKind.JOINT, len(attempts), len(eligible), trials),
    )
    sources = tuple(
        dict.fromkeys(
            (
                s.report.observation.target.mission.value,
                s.report.observation.cadence_seconds,
                s.report.observation.target.catalog_id,
                s.report.observation.sector_or_quarter,
            )
            for s in curve.segments
        )
    )
    return SecondaryAssessment(primary_events, cfg.min_per_group, scans, cfg, sources)


def secondary_scan(
    curve: NumericalCurve, c: TransitCandidate, hours: float, cfg: VettingConfig
) -> SecondaryAssessment:
    if curve.detrending or len(curve.times) < 2 or not 0 < hours < c.period_days * 24:
        raise InvalidInput("Expected normalized observations and a valid eclipse width")
    regions = windows(curve, c, hours, cfg)
    if not regions:
        return SecondaryAssessment(
            0,
            cfg.min_per_group,
            tuple(SecondaryScanResult(k, 0, 0, ()) for k in ScanKind),
            cfg,
        )
    return assess_secondary(
        curve, c, hours, cfg, sum(w.reason is None for w in regions)
    )


def significance(
    data: SecondaryAssessment,
    domain: CalibrationDomain,
    profile: VettingCalibrationProfile,
) -> VettingSignificance:
    best = data.scan(domain.kind).best(domain.estimator)
    maximum = best.statistic(domain.estimator) if best else 0.0
    if (
        data.settings != domain.settings
        or (domain.template is not None and not data.observations)
        or any(
            m != domain.mission
            or cadence != domain.cadence_seconds
            or domain.template is not None
            and domain.template != (target, sector)
            for m, cadence, target, sector in data.observations
        )
    ):
        return VettingSignificance(AssessmentState.OUTSIDE, maximum, None)
    return profile.evaluate(
        domain,
        maximum,
        data.primary_events >= data.minimum,
    )
