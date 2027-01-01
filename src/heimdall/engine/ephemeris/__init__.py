"""Optional event-level refinement independent of all posterior estimates."""

from heimdall.core import (
    EphemerisAssessment,
    EphemerisState,
    InvalidInput,
    TimingConfig,
    TransitCharacterization,
)

from ..arrays import NumericalCurve
from .calibration import EphemerisCalibrator, fit_timing_scale, timing_width
from .regression import EphemerisEstimator, fit_ephemeris
from .timing import (
    TimingUncertaintyEstimator,
    TransitTimingEstimator,
    block_error,
    measure_events,
)

_DEFAULT = TimingConfig()


def refine_ephemeris(
    curve: NumericalCurve,
    source: TransitCharacterization,
    settings: TimingConfig = _DEFAULT,
    *,
    timing: TransitTimingEstimator = measure_events,
    estimator: EphemerisEstimator = fit_ephemeris,
    ambiguous: bool = False,
) -> EphemerisAssessment:
    """Attach a second ephemeris. Never replace the original fit or its contact times."""
    prediction = source.prediction
    if prediction is None:
        return EphemerisAssessment(
            source, settings, (), EphemerisState.UNRESOLVED, ("no_physical_fit",)
        )
    orbit = prediction.orbit
    events = timing(curve, orbit, source.source.fit.config, settings)
    used = tuple(e for e in events if e.reason is None)
    if len(used) < 3:
        return EphemerisAssessment(
            source, settings, events, EphemerisState.INSUFFICIENT, ("few_events",)
        )
    try:
        fit, d = estimator(used)
    except InvalidInput:
        return EphemerisAssessment(
            source, settings, events, EphemerisState.AMBIGUOUS, ("cycle_assignment",)
        )
    flags = []
    if d.outliers:
        flags.append("timing_outlier")
    if d.reduced_chi_square > 3:
        flags.append("possible_variability")
    if abs(d.drift_seconds_per_cycle) > 3 * fit.covariance[2] ** 0.5:
        flags.append("period_disagreement")
    if any(
        abs(e.baseline_shift_seconds or 0) > 3 * (e.sigma_seconds or 0) for e in used
    ):
        flags.append("baseline_sensitive")
    state = EphemerisState.UNSTABLE if flags else EphemerisState.UNCALIBRATED
    if ambiguous:
        flags.append("period_alias")
        state = EphemerisState.AMBIGUOUS
    return EphemerisAssessment(source, settings, events, state, tuple(flags), fit, d)


__all__ = [
    "EphemerisCalibrator",
    "EphemerisEstimator",
    "TimingUncertaintyEstimator",
    "TransitTimingEstimator",
    "block_error",
    "fit_ephemeris",
    "fit_timing_scale",
    "measure_events",
    "refine_ephemeris",
    "timing_width",
]
