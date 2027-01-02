# Phase 16.2 · Population validation and readiness

The [protocol](../benchmarks/v16_2/protocol.json) fixes the campaign
budgets, population targets and numerical gates. The
[baseline digests](../benchmarks/v16_2/baseline.sha256) preserve Phase 16.1
and its prior baselines. Phase 16.2 adds offline evidence. Detection,
ranking, physical fitting and production sampling remain unchanged.

## Reproduction

```sh
make phase162 PHASE162_WORKERS=4
make phase162-pilot PHASE162_WORKERS=3
make phase162-report PHASE162_TIER=pilot
```

The first two commands require the locked reference group for the
independent nested sampler. FITS inputs for both are local. Standard CI
runs archive replays and checks the pinned results without running large
campaigns or installing the optional nested backend.

Campaigns write to `benchmarks/cache/162-<tier>`. Override
`PHASE162_DIR` to isolate experiments. Repeat the command to resume
verified trials. The `phase162-trials`, `phase162-bayes` and
`phase162-report` targets separate expensive computation from reporting.
The pilot also runs `phase162-sbc`. Science jobs use process isolation,
one numerical thread per worker and periodic worker recycling. The
science checkpoint key includes the full design, manifest, environment
and implementation digests. An unsuccessful job records an error and
does not enter the cache. Results appear in schedule order. The posterior
cache is independent and separates budgets, methods, environments and
case IDs. Successful execution can include a diagnostic failure.

The default commands leave the holdout sealed. The separate
`phase162-holdout` target executes only the reserved partition and
writes a combined `final` report, preserving the pre-holdout report.
Use this once after fixing the analysis plan, on the same tier, manifest,
directory, software and environment. The seal is a scheduling boundary.
The public files are accessible. An inspected holdout subsequently
belongs in regression only.

### New MAST populations

```sh
make phase162-archive PHASE162_REQUESTS=/data/requests.json PHASE162_MANIFEST=/data/stars.json
make phase162-extended PHASE162_MANIFEST=/data/stars.json
make phase162-full PHASE162_MANIFEST=/data/independent-full.json
```

The input is a JSON array. Each object contains a mission name
(`Kepler` or `TESS`), a numeric catalog ID as a string in `id`, an exact
MAST `filename` and, for TESS, a numeric `sector`. Optional fields are
`sha256` and `references`, an array of period in days, midpoint in BJD TDB
and duration in hours for each signal. See the
[pilot products](../benchmarks/v16_2/products.json) for the output
format. Discovery can use the public worker `search_products` adapter.
The manifest builder verifies each MAST target, caches the original file,
measures the median absolute successive normalized flux difference and
creates a new manifest. Store it with the run.

| Tier | Archive stars | Injections per star | Singles | Doubles | Nulls | Binaries | Strong primaries | Bayesian cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Offline | 16 | 6 | 100 | 30 | 50 | 20 | 10 | 5 |
| Pilot | 8 | 6 | 0 | 0 | 0 | 0 | 0 | 5 |
| Extended | 400 | 10 | 2,000 | 300 | 1,000 | 200 | 100 | 100 |
| Full | 1,200 | 20 | 20,000 | 3,000 | 10,000 | 2,000 | 1,000 | 1,000 |

These counts include the reserved partition. Native controls and a
seeded subset of transformed controls are additional. Extended and full
star counts are minima with at least half the stated minimum from each
mission. Use independent manifests spanning stellar brightness, activity,
cadence and observing windows. All observations of a target share one
split. The inventory excludes historical, regression and pilot IDs from
new cohorts. Mission IDs and file hashes cannot resolve cross-catalog
aliases. Cross-match stars and exclude any previously inspected external
campaigns when preparing requests.

## Experimental design

The 16 Phase 16.1 stars now contribute development regression only.
Within each mission the new design inherits seeded assignment inside
noise-sorted blocks of four stars. The pilot reserves one star from
each mission. Simulation IDs have an independent shuffled split.
The noise model, gaps, orbital geometry, depth, period range, overlap,
resonance and dilution use separately keyed streams. Marginal counts
within each archive star differ by at most one per level. Six injections
give three shallow cases, two grazing cases and two in each period range.
These marginals do not imply a full factorial design. Synthetic noise
covers white, correlated and time-variable activity, flares and jumps.

The independent strip integrator multiplies raw flux before quality cuts.
Only the scorer sees the references. Each native input is separately
searched for coincident periods and competing signals. Unknown native
astrophysical events exclude archive controls from synthetic purity.
Eclipsing binaries, diluted systems, residuals from a strong primary
and null measurements remain separate. Doubles measure complete systems,
near-resonance, overlapping events and recovery of the second signal.

### Detectability and loss attribution

For a dimensionless integrated deficit vector d, the white-noise SNR is
`sqrt(sum(d²)) / sigma`. Sigma comes from the robust scatter of successive
native flux differences after two-day detrending, divided by √2. The
correlated SNR divides this value by the larger of one and the measured
beta at the nearest duration. Missing noise evidence is unavailable.
The expected SNR bands are below 7, 7 to below 12, and at least 12.
These are prespecified diagnostic categories. They never change the
search threshold.

The ledger records radius ratio squared, instantaneous mid-transit
depth, maximum observed exposure-integrated depth, sampled events and
effective samples `sum(d²) / max(d)²`. Paired native-minus-injected
flux differences projected onto d measure transmission after normalization
and after two-day detrending. A negative value or amplification is retained.
For multiple planets the projection includes overlapping signals.
The two-day curve is a diagnostic scale, not a reconstruction of the
multiscale search statistic.

At the nearest period grid point in each first-pass scale the ledger
records power and rank among all sampled grid points. The top-ten local
peak test spans all passes. Candidate traces record pass, rank, harmonic
factor and wrapped epoch distance in transit durations. One-to-one matches
use the frozen 1% period and half-duration criteria. Loss attribution
distinguishes absence from top peaks, harmonics, epoch mismatch, extraction,
rank pressure, refinement and retention. Association is descriptive.
The comparison subset is the first real injection per star and every
tenth scheduled synthetic index when in scope. Phase 15, adaptive,
morphology, diagonal and autoregressive methods receive identical inputs.
Report gains and lost matches together.

## Calibration and precision

Archive and synthetic measurements have separate training and evaluation
populations. Fit global, mission, SNR, conditional, empirical and conformal
scales on calibration hosts alone. Every row retains raw intervals.
Each method reports its applicability, abstentions, training digest,
paired raw comparison, interval score, sharpness, bias and adjusted
coverage. Missing intervals count against availability. Coverage is
conditional on a matched measurement. No adjustment is published by
the production pipeline.

The minimum of 30 calibration hosts is a fitting floor. For planning,
the approximate sample count is `ceil(1.96² p (1-p) / half_width²)`,
using the exact normal quantile in code. Divide by recovery, measurement
availability and split fraction and round up. The study assumes 85%
recovery and 80% availability for interval planning. A 90% target with
three percentage points of precision calls for 385 independent usable
hosts in a split, or about 2,265 enrolled across four splits under
those assumptions. Even a full budget may need expansion. Plan per
mission and signal stratum. The approximation does not guarantee power
or handle all selection effects.

Resample complete hosts 2,000 times and guard proportion intervals with
host-count Wilson bounds. Clustered bounds and matched differences
describe the sampled population. After 30 hosts a 95% interval wholly
inside the target passes, one wholly outside fails and overlap remains
inconclusive. Only separate validation and final holdout evidence feeds
the detection and characterization decisions. The latter evaluates raw
measurements. Engineering requires execution, balance, replay and
removal checks. Automatic release stays disabled regardless of outcomes.

## Bayesian checks

The main comparison uses the same five conditional cases across the
two small tiers. These cover matched priors, central geometry, grazing,
shallow and sparse signals. Each method receives identical observations
and fitting assumptions. Metropolis, differential evolution, tempered,
umbrella and automatic routing use two chains with increasing draw budgets
and stop on successful diagnostics. The pilot reaches 5,000 draws.
Dynesty uses its own two-run agreement and evidence budget. Compare actual
calls, elapsed time and effective samples per second because algorithm
costs differ.

Inspect `bayes.jsonl` for R-hat, bulk and tail ESS, relative MCSE,
boundary occupancy, failure reasons, prior refits, sensitivity and
predictive checks. The readiness decision uses automatic routing and
conditional interval coverage. A successful diagnostic is insufficient
for publication. The pilot supplement uses 20 fresh matched-prior cases
under two strategies and records rank histograms for converged runs.
Selection on convergence can bias those ranks. Its additional two
first-rank archive checks use development stars selected after inspection
and remain outside the certification decision.

## Frozen results

The [offline campaign](../benchmarks/v16_2/offline/report.md) completed
279 trials and the [independent pilot](../benchmarks/v16_2/pilot/report.md)
completed 46. All 39 replay fingerprints matched. Both campaigns
reported zero execution failures and zero unsupported baseline removals.
The offline checkpoint replay also reproduced the entire trial ledger
byte for byte. Both holdouts remain sealed.

| Archive cohort | Overall | Low expected SNR | Moderate | High |
|---|---:|---:|---:|---:|
| Regression, 16 stars | 44/96 | 3/44 | 5/8 | 36/44 |
| Pilot, 6 scored stars | 21/36 | 1/12 | 4/6 | 16/18 |

The pilot losses comprised seven cases without a top peak, four epoch
mismatches, two harmonics and two retention losses. On 33 paired
regression trials the morphology search gained two matches and lost
none. It gained no matches on the six paired pilot injections.
This sample cannot establish superiority. Seven of 23 synthetic doubles
had both planets recovered. No synthetic null yielded a retained
candidate in 38 trials, while the 15 binary trials produced five
follow-up signals. Zero null detections still allow a nonzero false
alarm rate.

The largest available interval training groups contained two archive
stars and 21 simulations. All six adjustment strategies abstained.
The pilot's nominal 68% Student depth intervals covered five of seven
available validation injections on only two stars.

In the pilot, four of 30 strategy and case combinations converged.
Tempered sampling passed two cases, differential evolution one and nested
sampling one. Automatic routing passed none. On the 20 additional
matched-prior draws, automatic routing passed once and differential
evolution twice. Neither strategy converged on either of the two
development-star fits. These counts describe conditional experiments.
They cannot certify interval calibration or justify promoting a strategy.

Engineering passed. Detection, characterization and Bayesian readiness
remain inconclusive. Extended and full campaigns have no pinned results.
