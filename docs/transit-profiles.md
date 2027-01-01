# Phase 13 · Event-balanced transit profiles

This stage measures a transit directly from normalized photometry. It
produces a binned profile, a signed central depth and a record of support
for each event. A dense sequence of samples in one event should not
outweigh every other event in a candidate's history. The estimator
therefore averages within events first and gives each contributing
event one vote.

## Single candidate

```python
from heimdall.core import ProfileConfig
from heimdall.engine import characterize_transit, profile_transit, refine_ephemeris

# Supply the normalized curve used to fit this assessment.
source = characterize_transit(assessment, (0, 10))
settings = ProfileConfig(bins=30, min_events=3, min_shoulder_samples=2)
result = profile_transit(curve, source, settings)
depth = result.primary.depth
print(depth.state, depth.events, depth.deficit_ppm, depth.standard_error_ppm)

# Optional timing comparison. Use the very same characterization object.
timing = refine_ephemeris(curve, source)
paired = profile_transit(curve, source, settings, timing=timing)
assert paired.primary == result.primary
for event in paired.primary.events:
    print(event.cycle, event.central_samples, event.exclusion)
for comparison in paired.comparisons:
    print(comparison.cycle, comparison.shift_seconds)
```

Use the pre-detrending `NumericalCurve`. The caller is responsible for
supplying the matching snapshot. The engine rejects a detrended curve
or an ephemeris attached to a different characterization object.

## Batch integration

```python
from heimdall.engine import characterize_candidates, profile_candidates

# modeled is the ModelingAssessment returned by assess_candidates.
batch = characterize_candidates(modeled, (0, 10))
profiles = profile_candidates(curve, batch)
assert profiles.source.source.vetting is modeled.vetting
```

To attach timing, pass a tuple of one assessment or `None` per item as
`timing=`. To attach experimental posterior evidence, use the
[Phase 12 interface](characterization.md) when creating the input
characterization. The profile stage never initiates sampling.

## Measurement definition

1. Prefer the deterministic fitted period, epoch and first-to-fourth
   contact duration. Without a physical solution, use the supplied
   candidate ephemeris and duration, marking the alignment ambiguous.
   Cycle labels refer to the original epoch in BJD TDB. A span greater
   than 10,000 cycles raises an input error.
2. For each center, express signed time offsets in units of one duration.
   Select the half-open interval from −1.5 to +1.5. Exclude a cycle
   if its window could overlap an adjacent cycle. Missing cycles within
   the observed span remain visible.
3. Require two samples by default on each side beyond ±0.8 durations,
   and at least one central sample within ±0.25 durations. Record
   missing baselines, missing centers, overlap or nonpositive baseline
   levels as exclusions. Excluded events contribute to no bin.
4. Estimate the left and right baseline levels and times by their
   respective medians. Interpolate linearly between them, extending
   the endpoint levels outside that range. Form signed deficits
   `1e6 * (1 - flux / baseline)`. A brightening remains negative.
5. Average central samples within each event, then average those event
   means. This gives the central half-duration depth in ppm. Apply
   the same two-stage averaging separately to each equal-width bin.
   The central depth is independent of the selected bin count.
   Sampling, dilution, limb darkening and exposure integration affect
   this observable. It does not directly estimate radius ratio squared.
6. Require at least three contributing events for each reported depth or
   bin. Preserve sample and event counts if support falls short. The
   standard error is the sample standard deviation of event means divided
   by the square root of their count. A zero scatter gives an absent
   standard error. A measured zero depth remains zero.

The standard error assumes independent events. Baseline estimation,
shape selection, ephemeris error and shared stellar variability can
invalidate that assumption. The estimator has no calibrated intervals.

## Interpreting evidence

| Field | Interpretation |
| --- | --- |
| `primary` | Original physical or fallback candidate fold |
| `refined` | Optional second fold with the refined period and epoch, retaining the primary duration |
| `parameters` | Physical value, full constraint assessment and optional experimental posterior evidence joined by parameter name |
| `timing` | Original event measurements, O−C residuals, omitted-event checks, fit status and flags |
| `comparisons` | Both center estimates, signed refined-minus-original shift and separate timing errors for requested cycles |
| `source` | Original characterization including posterior attempts and failures |

The timing regression pivots its epoch near the middle of the series.
The refined fold translates that epoch back to cycle zero. Timing
comparisons retain both errors separately because the fits share
photometry. No timing result leaves the second fold absent. A timing
result with no fitted line still retains its diagnostics.

Missing support overrides measurement availability. The primary profile
marks unresolved geometry or weak period, epoch, radius-ratio or impact
constraints as ambiguous. The refined profile carries the supplied
timing state. An unstable alignment remains unstable. Better alignment
cannot resolve ambiguous physical geometry. Even a future calibrated
ephemeris cannot certify a measured depth. Posterior point estimates
never replace observed photometry or deterministic orbital values.

A profile on an unmodified observation or eclipsing binary can contain
a nonzero depth. No candidate is confirmed, rejected or reordered here.

## Reproduction and acceptance

Run `make phase13 PHASE13_WORKERS=4` to regenerate trials and the report
under `benchmarks/cache/phase13`. Use
`make phase13-report PHASE13_DIR=benchmarks/v13` to rebuild the
[versioned report](../benchmarks/v13/report.json) from the stored
[trial records](../benchmarks/v13/trials.jsonl). The
[baseline checksums](../benchmarks/v13/baseline.sha256) pin the Phase 12.1
artifacts, including their earlier baseline. The
[plan](../benchmarks/v13/plan.json) fixes populations and thresholds.

Nine software checks cover the frozen baseline, case order and
completeness, primary fold invariance, evidence retention, uncertainty
withholding, sparse abstention, both inference outcomes, center
comparison counts and archive control identities. Any failure makes
the benchmark command exit unsuccessfully. These checks are separate
from scientific targets.

The 240 synthetic inputs use paired cadence, noise, duration of
observation and geometry conditions with seeds starting at 10024000.
The physical fitter receives a perturbed candidate and the true duration.
These simulations test characterization conditional on candidate supply.
Half cover six days with only two transit opportunities. The longer
18-day series contribute to the geometry and noise subgroup metrics.
The groups overlap and should not be added together.

For known injections, the reference is the event-balanced central
deficit of the noiseless strip-integrated model sampled at the actual
cadence, using the true orbit, duration, dilution and exposure.
This comparison includes errors in alignment and window selection.
The primary targets are at least 90% availability, at most 10% median
absolute fractional error and 91–99% empirical coverage of the nominal
95% interval formed with 1.96 standard errors. At least 30 applicable
observations are required per criterion. Rate gates require a 95%
Wilson interval fully within target. A disjoint interval fails and
partial overlap remains inconclusive. Accuracy and interval coverage
are conditional on available estimates. Availability counts all cases.

### Results

| Synthetic group | Depth available | Median absolute fractional error | Nominal 95% hits |
| --- | ---: | ---: | ---: |
| Six-day observations | 0/120 | Unknown | Unknown |
| Eighteen-day observations | 102/120 | 2.68% | 88/102 |
| Resolved | 40/40 | 0.57% | 33/40 |
| Grazing | 22/40 | 4.54% | 20/22 |
| Shallow | 40/40 | 7.32% | 35/40 |
| White noise | 52/60 | 1.31% | 47/52 |
| Correlated noise | 50/60 | 4.21% | 41/50 |

The six-day series deliberately lack three events. Among longer
grazing simulations, 20/20 TESS-like and 2/20 Kepler-like cases
returned a depth. All 18 missing cases lacked sufficient baseline
samples. Exposure and noise also vary with cadence. Grazing availability
failed and its accuracy sample was too small to pass a gate.
The correlated-noise coverage gate failed. Other interval checks were
inconclusive. The timing-refined fold returned 100 of 120 longer-series
depths. It is always presented separately.

The 20 archive cases include both TrES-2 cadences, known-signal pi Men,
unmodified 16 Cyg A, eclipsing binaries and six blind injections.
Nineteen yielded a depth. AI Phe lacked support. The unmodified 16 Cyg A
candidate yielded an ambiguous fallback measurement after physical
fitting reached its iteration limit.

Forty additional raw-flux injections ran through search, refinement,
vetting, physical fitting, independent timing and profiling. Thirty-eight
returned primary depths with 0.51% median absolute fractional error.
The nominal 95% comparison covered 35 of those 38. Twenty-two refined
alignments were unstable. Repeated injections into 16 Cyg A and pi Men
share the same observational noise. They provide regression evidence
with limited stellar diversity.

Two longer inference replays (7 and 306) produced experimental estimates.
Two short grazing replays (308 and 309) failed their sampling checks.
All 304 paired primary folds were identical with and without the optional
evidence. The archived median runtime of about 1.5 ms measures the
profile call alone, excluding fitting, timing, sampling and I/O. Hardware
and concurrent workload affect timings.

**Decision.** Keep the profiles available for diagnostic review. Depth
uncertainties remain uncalibrated. Preserve the event support rules and
the original physical and timing evidence. See [Phase 14](priority.md) for candidate review.
