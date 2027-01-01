# Phase 13.1 · Adaptive transit profiles

Use this optional stage to compare a [Phase 13 profile](transit-profiles.md)
with a measurement that can extend its baseline when sampling is sparse.
Depth is the signed central half-duration flux deficit in ppm. Keep the
reference measurement for all comparisons. The original public API and
its defaults are unchanged.

## Example

```python
from dataclasses import replace

from heimdall.core import AdaptiveProfileConfig, ExposureMode, ProfileWindow
from heimdall.engine import adaptive_profile, profile_transit

# Use the original normalized, pre-detrending curve for both calls.
reference = profile_transit(curve, characterization, timing=timing)
settings = AdaptiveProfileConfig(window=ProfileWindow.COUNT, shoulder_target=4)
result = adaptive_profile(curve, reference, settings)
print(result.state, result.flags, result.depth_ppm, result.effective_events)
for interval in result.intervals:
    print(interval.method, interval.level, interval.low_ppm, interval.high_ppm)

centered = adaptive_profile(
    curve, reference, replace(settings, exposure=ExposureMode.CENTER)
)
```

Omit `timing` if unavailable. For a batch, apply the function to each
item in `profile_candidates(...).candidates`. Provide the same normalized
snapshot that was used for the reference. The caller owns that association.
The result retains the original reference, including the source parameters,
experimental posterior and failure history, the adaptive configuration,
and the names of the six estimator callables.

## Selection and local continuum

* Coordinates are offsets in units of the original duration. Each
  shoulder must contain at least two samples or the higher Phase 13
  minimum. An exposure used as baseline must lie entirely beyond
  ±0.8 durations. The template is not refitted.
* `FIXED` uses a 1.5 duration half-window. `CADENCE` allows 0.8 durations
  plus the desired count times local median cadence plus half an
  exposure, with a floor of 1.5 durations. `COUNT` expands to the
  farther of the two target samples. If fewer are available, retain
  the actual counts and require the minimum on both sides.
* The default expansion limit is four durations on either side. Windows
  cannot overlap neighboring cycles. Only the contiguous run bracketing
  the prediction is eligible. Break at segment boundaries, gaps larger
  than three local median cadences, or exposures touching a supplied
  mask. Provide other known events and artifacts as closed BJD TDB
  ranges in `masks=((start, end), ...)`. The stage does not discover
  other candidates automatically.
* Constant fits use the median shoulder flux. Linear fits use ordinary
  least squares. The default robust line starts there and makes four
  Huber reweighting updates using the median absolute residual. A
  constant fit provides the comparison for linear fits and vice versa.
  Nonpositive fitted levels exclude an event.
* Event records include support counts, chosen window size, central
  exposure coverage, signed depth, alternative-baseline shift, weight
  and leave-one-event-out change. Insufficient events preserve their
  exclusion reasons. The three-event minimum applies separately to
  the depth and each bin. A single-event diagnostic may still be
  inspected when the combined estimate is unavailable.

## Exposure and aggregation

Use the reference exposure override or each segment's native exposure.
Center mode selects by timestamp. Overlap mode allocates each sample by
the fraction of its integration inside each bin or the central interval.
It normalizes these fractions within an event before combining events.
Consequently the two modes measure different averages when an exposure
straddles a boundary. Neither recovers unresolved sub-exposure structure.

For each bin the output gives actual contributor counts and effective
exposures, calculated as the inverse sum of squared normalized weights.
For supplied measurement errors the propagated covariance is
`A diag(variance) Aᵀ`, where A maps the original exposures to bins and
variance is expressed in normalized ppm squared. Shared integrations
produce off-diagonal terms. This calculation conditions on the fitted
baseline and aggregation weights and assumes independent input errors.
It excludes correlated stellar noise and baseline uncertainty. Missing
errors leave the covariance absent. Unsupported entries are `None`.
The central coverage diagnostic sums overlap time relative to the
central interval, capped at one.

The default is an arithmetic mean of supported event depths. Alternatives
are a median, a five-step Huber location estimate and inverse-variance
weights capped at twice the median precision. Without measurement errors,
precision uses the fitted shoulder residual scatter. Effective event count
and omission diagnostics expose concentration of weight. All point
estimators preserve negative flux deficits.

## Uncertainty and reliability

Each interval is diagnostic. The stage compares 68%, 90% and 95% levels.

| Method | Procedure |
| --- | --- |
| Student | Arithmetic event mean ± Student critical value times the sample SEM with N−1 degrees of freedom |
| Event | Resample whole events and recompute the selected aggregate |
| Block | Resample circular residual blocks within individual shoulders and refit each local baseline |
| Hierarchical | Resample events and draw a separate block realization for each copy |

The SEM and Student interval always describe the arithmetic mean, even
when a different aggregation strategy was requested. The three bootstrap
methods use percentile endpoints. Block draws add shoulder noise to the
fitted continuum and observed central flux. A block wraps only within
its own shoulder. The block length is limited by both shoulder counts.
The same integration is not turned into separate draws for each profile
bin. Estimates describe central depth. The bin covariance is separate.
The default is 256 replicates with block length five. A zero scatter
withholds the SEM and Student intervals. Degenerate bootstrap intervals
are absent. If a bootstrap baseline becomes nonpositive, the block and
hierarchical intervals are unavailable.

When supplied, the independent Phase 12.1 ephemeris yields a second
measurement with the same baseline and aggregation settings. Its signed
shift is relative to the primary depth. Missing support leaves the shift
unknown. This comparison is conditional on the selected ephemerides
and accepted events. It does not integrate over timing or duration priors.
A timing warning, missing scatter, baseline shift exceeding three SEM,
or timing or omission shift exceeding two SEM marks a result unstable.
These are review flags. No posterior median changes the measurement,
no interval becomes calibrated, and no candidate is promoted.

## Custom algorithms

Pass `methods=ProfileEstimators(...)` to override individual strategies.
The protocols are exported from `heimdall.engine`.

| Field | Protocol | Contract |
| --- | --- | --- |
| window | ProfileWindowStrategy | Return a half-width in duration units |
| baseline | ProfileBaselineEstimator | Return one intercept and slope per flux row |
| binning | ExposureBinner | Return a bin-by-exposure fraction matrix |
| aggregate | EventAggregator | Return normalized weights per event row |
| uncertainty | ProfileUncertaintyEstimator | Return SEM and a tuple of depth intervals |
| reliability | ProfileReliabilityEstimator | Return diagnostic flag names |

Custom functions must preserve array shape, finite output and physical
units. Baseline and aggregation strategies also operate on bootstrap
draws. Supply deterministic implementations for reproducible comparisons.

## Validation and reproducibility

Run `make phase131 PHASE131_WORKERS=4` to regenerate the offline
experiment in `benchmarks/cache/phase131`. Rebuild the
[archived report](../benchmarks/v13_1/report.json) from the trial rows
with `make phase131-report PHASE131_DIR=benchmarks/v13_1`. The
[baseline manifest](../benchmarks/v13_1/baseline.sha256) pins the Phase
13 artifacts, domain contracts and original fold after moving it into
the package and adjusting its relative array import. The
[plan](../benchmarks/v13_1/plan.json) fixes targets and populations.
The benchmark uses 128 draws per trial. Its timer covers the adaptive
measurement, uncertainty and optional second fold, excluding upstream
fit, ingestion and additional comparison variants.

The 884 trials comprise the 240 original simulations, 20 archive cases,
40 raw-flux injections, 96 development trials, 384 independent evaluation
trials, 100 null trials and four posterior replays. Development compares
a three-sample cadence window, five-sample count window, fixed window,
constant and linear baselines, center selection and alternative event
aggregators. The evaluation uses the fixed default strategy. There is
no selection of the best estimator for each evaluation object.

The controlled design crosses three geometries with 120 and 1,800 second
cadences, 30 and 110 second exposures and white or moving-average noise.
The noise scale is 200 ppm with a sinusoidal baseline of amplitude
100 ppm. Development and evaluation use disjoint seeds. Starting periods
and epochs are perturbed and the true duration is supplied. The separate
Phase 13 replays retain the original near-full-cadence exposure lengths.
The nulls use fixed candidate positions with no injected dip and test
interval behavior under forced measurement. They do not estimate blind
detection false alarms. The real observations include Kepler-447,
TOI-564, both TrES-2 cadences, pi Men, 16 Cyg A and binary controls.

The availability targets are 95% for resolved and shallow profiles, 80%
for grazing and 70% for long-cadence grazing. Median absolute fractional
error targets are 3% for resolved and 10% for grazing and correlated
noise. Nominal 68%, 90% and 95% coverage targets are 60–76%, 85–95%
and 91–99%. Gates require 30 applicable cases. A 95% Wilson interval
must fit wholly within a rate target to pass. A disjoint interval fails.
Overlap alone remains inconclusive. Coverage is reported conditionally
and with missing intervals scored as misses, alongside median full width.

### Availability and accuracy

| Population | Phase 13 | Adaptive | Adaptive median absolute fractional error |
| --- | ---: | ---: | ---: |
| Longer Phase 13 replays | 102/120 | 120/120 | 3.33% |
| Long-cadence grazing replays | 2/20 | 20/20 | 7.58% |
| Independent evaluation | 321/384 | 384/384 | 1.42% |
| Long-cadence grazing evaluation | 1/64 | 64/64 | 3.16% |
| Raw mission injections | 38/40 | 40/40 | 0.59% |

All 120 two-event replays still abstained. The archive supplied 19 of
20 measurements. All availability and point-error gates passed in the
independent evaluation. On the 321 evaluation cases with measurements
from both estimators, median error changed from 1.16% to 1.07%.
The larger adaptive population includes harder cases. A returned value
does not imply a reliable fit. Of 384 evaluation profiles, 293 were
ambiguous and 61 were unstable. Of 40 raw injections, 27 were unstable.

### Depth definitions and uncertainty

The original benchmark target averages noiseless integrated exposures
whose centers are in the central half-duration. The opt-in overlap
estimator can also use exposures crossing its edges. On long integrations
those are materially different observables. The report keeps the
original target for its gates. A supplementary diagnostic computes
the exact geometric overlap with the true central interval and averages
the independently integrated, noiseless flux with those weights.

| Mission injections | Overlap measurement vs original target | Overlap measurement vs matched target |
| --- | ---: | ---: |
| 16 Cyg A, nominal 95% Student hits | 3/20 | 19/20 |
| pi Men, nominal 95% Student hits | 19/20 | 19/20 |
| Combined median absolute fractional error | 0.59% | 0.25% |

For continuity with a center-defined measurement, select
`ExposureMode.CENTER`. That adaptive variant recovered all 40 injections
with median error 0.31% and 39/40 hits under the original Gaussian SEM
convention. These repeated injections reuse just two hosts. The
matched-target comparison was added after inspecting the discrepancy.
It is exploratory and cannot certify coverage.

| Method | Nominal 95% hits, evaluation | Correlated subset | Null intervals excluding zero |
| --- | ---: | ---: | ---: |
| Student | 368/384 | 183/192 | 3/100 |
| Event bootstrap | 325/384 | 159/192 | 15/100 |
| Residual block bootstrap | 281/384 | 119/192 | 28/100 |
| Hierarchical bootstrap | 357/384 | 177/192 | 4/100 |

Student intervals passed the three pooled coverage gates. The correlated
subset passed the 95% gate, with 68% and 90% inconclusive. On the older
correlated-noise replays the adaptive Student interval covered 53/60,
while the original Gaussian interval covered 41/50 available depths.
Both the sample and estimator changed. Small event counts and limited
residual support remain important limitations for resampling.

**Readiness.** Keep the reference API and the adaptive path side by side.
Use the Student interval as a comparison for the mean. The bootstrap
methods show undercoverage in important populations. No automatic
certification or candidate decision is enabled. See [Phase 14](priority.md) for candidate review.
