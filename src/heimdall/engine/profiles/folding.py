"""Stack normalized light curves without letting densely sampled events dominate."""

from math import sqrt
from statistics import fmean, stdev

import numpy as np

from heimdall.core import (
    CandidateCharacterizations,
    CandidateProfiles,
    CenterComparison,
    ConstraintState,
    EphemerisAssessment,
    EphemerisState,
    FoldedTransit,
    FoldSource,
    GeometryState,
    InvalidInput,
    PosteriorState,
    ProfileBin,
    ProfileConfig,
    ProfileEstimate,
    ProfileEvent,
    ProfileParameter,
    ProfileState,
    TransitCharacterization,
    TransitProfile,
)

from ..arrays import NumericalCurve

_DEFAULT = ProfileConfig()


def _estimate(
    values: list[tuple[int, float]], state: ProfileState, settings: ProfileConfig
) -> ProfileEstimate:
    samples = sum(n for n, _ in values)
    if len(values) < settings.min_events:
        return ProfileEstimate(
            samples, len(values), None, None, ProfileState.UNAVAILABLE
        )
    means = [v for _, v in values]
    sem = stdev(means) / sqrt(len(means))
    # A calibrated ephemeris cannot calibrate a flux measurement.
    reliability = (
        ProfileState.UNCALIBRATED if state == ProfileState.CALIBRATED else state
    )
    return ProfileEstimate(samples, len(means), fmean(means), sem or None, reliability)


def _fold(
    curve: NumericalCurve,
    settings: ProfileConfig,
    origin: FoldSource,
    period: float,
    epoch: float,
    hours: float,
    state: ProfileState,
    geometry_ambiguous: bool = False,
) -> FoldedTransit:
    measurement_state = state
    if geometry_ambiguous and state in (
        ProfileState.UNCALIBRATED,
        ProfileState.CALIBRATED,
    ):
        measurement_state = ProfileState.AMBIGUOUS
    t, y = curve.times, curve.fluxes
    duration = hours / 24
    if not (np.isfinite([period, epoch, hours]).all() and period > 0 and duration > 0):
        raise InvalidInput("Invalid profile ephemeris")
    start, stop = (round(float(v - epoch) / period) for v in (t[0], t[-1]))
    if stop - start > 10000:
        raise InvalidInput("Too many profile cycles")
    edges = np.linspace(-1.5, 1.5, settings.bins + 1)
    cells: list[list[tuple[int, float]]] = [[] for _ in range(settings.bins)]
    depths: list[tuple[int, float]] = []
    records = []
    for cycle in range(start, stop + 1):
        center = epoch + cycle * period
        lo, hi = np.searchsorted(t, [center - 1.5 * duration, center + 1.5 * duration])
        x = (t[lo:hi] - center) / duration
        flux = y[lo:hi]
        left, right = x < -0.8, x > 0.8
        central = abs(x) <= 0.25
        a, b, n = int(left.sum()), int(right.sum()), int(central.sum())
        reason = None
        depth = None
        if 3 * duration >= period:
            reason = "overlapping_windows"
        elif min(a, b) < settings.min_shoulder_samples:
            reason = "missing_baseline"
        elif not n:
            reason = "missing_center"
        else:
            # Interpolate between the two robust shoulder levels, never across cycles.
            level = np.interp(
                x,
                [np.median(x[left]), np.median(x[right])],
                [np.median(flux[left]), np.median(flux[right])],
            )
            if np.min(level) <= 0:
                reason = "invalid_baseline"
            else:
                deficit = (1 - flux / level) * 1e6
                depth = float(deficit[central].mean())
                depths.append((n, depth))
                index = np.clip(
                    np.searchsorted(edges, x, side="right") - 1, 0, settings.bins - 1
                )
                counts = np.bincount(index)
                sums = np.bincount(index, weights=deficit)
                for j in np.flatnonzero(counts):
                    cells[j].append((int(counts[j]), float(sums[j] / counts[j])))
        records.append(ProfileEvent(cycle, center, a, b, n, depth, reason))
    bins = tuple(
        ProfileBin(
            float(edges[i]),
            float(edges[i + 1]),
            _estimate(cell, measurement_state, settings),
        )
        for i, cell in enumerate(cells)
    )
    return FoldedTransit(
        origin,
        period,
        epoch,
        hours,
        state,
        tuple(records),
        bins,
        _estimate(depths, measurement_state, settings),
    )


def profile_transit(
    curve: NumericalCurve,
    source: TransitCharacterization,
    settings: ProfileConfig = _DEFAULT,
    *,
    timing: EphemerisAssessment | None = None,
) -> TransitProfile:
    """Keep a deterministic profile even if refinement or sampling failed."""
    if curve.detrending or (timing is not None and timing.source is not source):
        raise InvalidInput(
            "Require original normalized flux and matching characterization"
        )
    fit = source.source.fit
    pred = source.prediction
    if pred is None:
        primary = _fold(
            curve,
            settings,
            FoldSource.CANDIDATE,
            fit.candidate.period_days,
            fit.candidate.epoch_bjd_tdb,
            fit.duration_hours,
            ProfileState.AMBIGUOUS,
        )
    else:
        geometry = source.source.geometry
        ambiguous = (
            geometry is None
            or geometry.state != GeometryState.RESOLVED
            or any(
                p.state != ConstraintState.WELL_CONSTRAINED
                for p in source.source.parameters
                if p.name in ("period_days", "epoch_bjd_tdb", "radius_ratio", "impact")
            )
        )
        state = ProfileState.AMBIGUOUS if ambiguous else ProfileState.UNCALIBRATED
        primary = _fold(
            curve,
            settings,
            FoldSource.PHYSICAL,
            pred.orbit.period_days,
            pred.orbit.epoch_bjd_tdb,
            pred.duration_hours,
            state,
        )
    posterior = {}
    if (
        source.posterior_state == PosteriorState.EXPERIMENTAL
        and source.inference is not None
    ):
        posterior = {p.name: p for p in source.inference.parameters}
    parameters = tuple(
        ProfileParameter(
            p,
            getattr(pred.orbit, p.name, None) if pred else None,
            posterior.get(p.name),
        )
        for p in source.source.parameters
    )
    comparisons = []
    refined = None
    if timing is not None and timing.ephemeris is not None:
        if pred is None or timing.state in (
            EphemerisState.INSUFFICIENT,
            EphemerisState.UNRESOLVED,
        ):
            raise InvalidInput("Unsupported timing cannot provide a refined ephemeris")
        line = timing.ephemeris
        epoch = line.epoch_bjd_tdb - line.period_days * line.reference_cycle
        refined = _fold(
            curve,
            settings,
            FoldSource.REFINED,
            line.period_days,
            epoch,
            primary.duration_hours,
            ProfileState(timing.state.value),
            primary.alignment_state == ProfileState.AMBIGUOUS,
        )
        for contact in pred.contacts:
            center, sigma = line.predict(contact.cycle)
            comparisons.append(
                CenterComparison(
                    contact.cycle,
                    contact.center,
                    center,
                    (center - contact.center) * 86400,
                    contact.center_sigma_seconds,
                    sigma,
                )
            )
    return TransitProfile(
        source, settings, primary, timing, refined, parameters, tuple(comparisons)
    )


def profile_candidates(
    curve: NumericalCurve,
    source: CandidateCharacterizations,
    settings: ProfileConfig = _DEFAULT,
    *,
    timing: tuple[EphemerisAssessment | None, ...] | None = None,
) -> CandidateProfiles:
    slots = timing if timing is not None else (None,) * len(source.candidates)
    if len(slots) != len(source.candidates):
        raise InvalidInput("Expected one optional timing slot per candidate")
    return CandidateProfiles(
        source,
        tuple(
            profile_transit(curve, item, settings, timing=e)
            for item, e in zip(source.candidates, slots, strict=True)
        ),
    )
