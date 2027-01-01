# Phase 12.1 · Event timing and predictive validation

This optional stage measures transit centers with a fixed circular
shape, then estimates a second period and epoch from the accepted events.
It retains the [Phase 12 prediction](characterization.md), including
the input vetting and posterior evidence available through the caller's
original objects. Both fits share the photometry and the timing estimator
uses the fitted shape. Treat agreement as a diagnostic. Their errors
are correlated.

## Usage

```python
from heimdall.core import TimingConfig
from heimdall.engine import characterize_transit, refine_ephemeris

# Use the normalized, pre-detrending curve that produced assessment.
original = characterize_transit(assessment, (0, 10))
result = refine_ephemeris(curve, original, TimingConfig(seed=121))
print(result.state, result.flags)
for event in result.events:
    print(event.cycle, event.oc_seconds, event.sigma_seconds, event.reason)

if result.ephemeris is not None:
    # Absolute integer cycle relative to the original fitted epoch.
    center_bjd_tdb, local_sigma_seconds = result.ephemeris.predict(10)
    print(center_bjd_tdb, local_sigma_seconds)
```

A fit can be present even when the result is unstable or ambiguous.
Inspect the state and flags before interpreting any numbers. Supplying
`ambiguous=True` carries a known unresolved alias into the assessment.
The estimator does not resolve aliases by searching other periods.
The same call works with a characterization carrying an experimental
or failed inference result. Neither affects the regression.

## Event measurements

* Use the period and epoch to assign cycles, including gaps. A local
  window extends 1.5 durations on either side of each center. Require
  at least three in-transit samples, two on each shoulder beyond 0.8
  durations, one exposure length and no neighboring-window overlap.
  The engine rejects detrended input and missing error or exposure data.
* Integrate the annular model at native exposure length, interpolate
  an 801-point template and scan 81 shifts across ±0.25 durations.
  Profile out a weighted additive linear baseline at each shift.
  Refine the minimum using the local timing derivative. The signal
  statistic is the square root of the nonnegative improvement in
  chi-square over a linear continuum. Its default minimum is four.
  It has no interpretation as a search false-alarm probability.
* Missing support, a shift at the search boundary, a flat local profile
  or a weak or unbounded measurement leaves the observed time absent.
  Each record retains the sampled counts and reason. The observed
  time minus the original prediction is recorded in seconds.
* Estimate local timing error from the profiled derivative. Circular
  moving blocks of standardized residuals are projected onto the timing
  influence vector. This is a linearized residual bootstrap with 128
  replicates and five-sample blocks by default, shortened for small
  windows. A separate constant-baseline fit measures sensitivity to
  continuum slope. No uncertainty is propagated from shape selection.

## Regression and reliability

At least three measured, ordered events are required. Cycle labels may
skip gaps. Duplicate cycles, inconsistent reference times and shifts of
half a period or more are rejected. The independent variable is centered
at the rounded precision-weighted cycle. Regression uses the larger of
analytical and bootstrap errors for each event and fits the timing
residuals in seconds. Huber weighting reduces the influence of outliers
above 1.5 standardized residuals, with a maximum of 12 iterations.
The covariance is scaled up when reduced chi-square exceeds one.

The ephemeris stores its reference cycle, reference epoch, period and
the epoch/period covariance in seconds squared. Predictions retain the
signed covariance term. O−C values refer to the original physical fit.
The diagnostic residuals refer to the refined line. With at least four
events each omitted center is also compared with a fit to the other
events. The standardized comparison combines its measurement variance
with the omitted-fit prediction variance. These leave-one-out checks
reuse the original fitted shape and do not replace future-data tests.

| State | Interpretation |
| --- | --- |
| unresolved | No usable physical prediction |
| insufficient_support | Fewer than three measured events |
| ambiguous | Cycle assignment failed or the caller supplied an alias warning |
| unstable | At least one diagnostic flagged the fit |
| uncalibrated | A fit is available without a flagged instability |
| calibrated | Reserved for future independently validated use |

Instability flags cover a residual or omitted-event discrepancy above
three standard errors, reduced chi-square above three, a period shift
above three fitted period errors or a baseline shift above three local
analytical errors. The period comparison is heuristic because the fits
share data. One flagged event can flag the whole series. Possible
variability warrants investigation and does not identify a dynamical cause.

## Extensibility and calibration

`TransitTimingEstimator` and `EphemerisEstimator` can be passed to
`refine_ephemeris` as `timing` and `estimator`. Supply a
`TimingUncertaintyEstimator` to `measure_events` via `error`.
`EphemerisCalibrator` describes a development-only scale estimator.
For a given horizon, `fit_timing_scale` accepts a mapping from independent
series IDs to signed prediction errors divided by their local errors.
It requires 50 finite scores and uses the median absolute standardized
error divided by the Gaussian 75th percentile, with a floor of one.

`timing_width` returns an experimental two-sided Gaussian half width in
seconds for 68%, 90% or 95%. It rejects an overlapping series ID or
different horizon. Callers must group repeated observations of a target
before splitting. The engine never promotes an empirical scale to a
calibrated reliability state.

## Offline experiments

Run `make phase121 PHASE121_WORKERS=4` for the full suite. The default
output directory is `benchmarks/cache/phase121`. Component targets are
`phase121-synthetic`, `phase121-real`, `phase121-chronological` and
`phase121-report`. Run the last target with
`PHASE121_DIR=benchmarks/v12_1` to rebuild the
[archived report](../benchmarks/v12_1/report.json) from stored trials.
The [manifest](../benchmarks/v12_1/baseline.sha256) freezes the Phase 12
report and its earlier baseline. The [plan](../benchmarks/v12_1/plan.json)
records horizons and acceptance thresholds.

The 976 injected simulations use independent Cartesian-strip fluxes,
a perturbed starting ephemeris, the injected duration and a 21-day
baseline. They test timing conditional on a supplied candidate.
Kepler-like and TESS-like cadences alternate. The correlated-noise
group adds a four-point moving average. Cases with index divisible by
three in each group are development cases. The remaining cases are
evaluation cases. Of 328 development series, 290 returned fits.
They set all ten pooled scale factors to 1.0. No extra widening was
indicated by that statistic.

Forecasts start at the final accepted cycle. The six cycle horizons
are 1, 5, 10, 25, 50 and 100. The four elapsed horizons use the first
whole cycle at or beyond 30, 90, 180 or 365 days. Each simulation
contributes once per horizon. Horizon results and overlapping subgroups
are correlated. The truth cycle is aligned to the original prediction
at the final accepted event. Alias errors can therefore affect scores.

### Held-out results

| Simulation population | Fitted / attempted | Availability | Unstable fits |
| --- | ---: | ---: | ---: |
| Resolved | 170 / 170 | 100% | 2 |
| Grazing | 118 / 170 | 69.4% | 3 |
| Contact boundary | 126 / 138 | 91.3% | 3 |
| Correlated noise | 166 / 170 | 97.6% | 12 |
| Overall | 580 / 648 | 89.5% | 20 |

Availability counts all returned fits, including those flagged unstable.
The resolved population passed the 95% target. Grazing availability
failed the 80% target with a 95% Wilson interval of 62.1–75.8%.
Fifty grazing series had too few usable events and two lacked a
physical solution. All 68 unavailable evaluation fits occurred in the
long-cadence simulations. Exclusions stay in end-to-end denominators.

Conditional coverage targets are 60–76%, 85–95% and 91–99% at the
three nominal levels. Require at least 50 independent cases and the
entire 95% Wilson interval within the target. An interval disjoint from
the target fails. Overlap alone is inconclusive. Of 210 coverage checks
across seven overlapping groups, 92 passed and 118 were inconclusive.
All absolute median standardized biases were at most 0.2. At cycle +10,
556 of 580 available 95% intervals covered the truth (95.9%). Counting
the 68 abstentions as misses gives 556 of 648 (85.8%).

### Mission observations and controls

* Seventeen of 20 archive cases returned a line. The unmodified pi Men
  observation is a known-signal control and recovered a period of
  6.267755 days. The unmodified 16 Cyg A observation is an observational
  control without a null guarantee. KIC 10661783 and AI Phe are eclipsing
  binary controls. A periodic fit does not classify the object.
* None of 500 independent noise-only trials returned an accepted center.
  These trials use white or correlated noise and a prespecified template.
  This measures false event acceptance under that template. It cannot
  estimate a blind survey false-alarm rate.
* Two hundred raw-flux injections ran through normalization, detection,
  refinement, vetting, physical fitting and timing. Of 183 available
  fits, 99 were unstable. All 83 available 16 Cyg A fits and eight of
  100 pi Men fits triggered baseline sensitivity. The other 17 injections
  on 16 Cyg A had insufficient event support. At cycle +10, the median
  absolute error was 13.0 seconds and the maximum was 276.7 seconds.
  Nominal 95% intervals covered 170 of 183 available predictions.
  Repeated injections into these two products share data and are
  excluded from scale training and independent coverage gates.
* Eight archive series were split chronologically by row count. Search,
  normalization and shape fitting were repeated on the first 70%.
  Later rows were normalized separately. Of 81 measurable later events,
  77 were within 1.96 combined errors of the extrapolated centers.
  This comparison adds measurement and prediction variances. The search
  for held-out centers remains local to the training fit. Missed events
  can bias conditional coverage. The TrES-2 series overlap in time, so
  the eight series are not eight independent targets.

**Decision.** The eight software checks passed. Grazing availability,
baseline sensitivity and the many inconclusive coverage checks prevent
automatic timing certification. Keep the Phase 12 predictions and the
refined timing fit together for review. Phase 13 is deferred.
