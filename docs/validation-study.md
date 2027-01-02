# Phase 16.1 validation study

This study measures the frozen pipeline's recovery and uncertainty on
previously unused stars. It does not modify detections, adjust published
measurements or promote a search method. The [protocol](../benchmarks/v16_1/protocol.json)
sets the sample budgets, gates and seed. The
[baseline](../benchmarks/v16_1/baseline.sha256) pins the Phase 16 study,
configuration, reports and pipeline sources. Its own baseline protects
earlier searches.

## Run and audit

```sh
make phase161 PHASE161_WORKERS=4
make phase161-resume
make phase161-report
make phase161-extended PHASE161_MANIFEST=/data/extended.json
make phase161-full PHASE161_MANIFEST=/data/full.json
```

The default study uses checked-in FITS files and requires no archive
access. The last two commands require a new manifest following
[products.json](../benchmarks/v16_1/products.json). Use absolute or
repository-relative file paths, string catalog IDs and reference triples
in days, BJD TDB and hours. Empty reference arrays are valid. Select
disjoint stars for each campaign, including across mission catalogs
where cross-identifications are known. The automated checks operate on
mission and catalog ID, FITS target identity and SHA-256. They cannot
resolve aliases between catalogs. Larger studies reject prior and offline
fixture stars. Archive the input manifest with each run.

| Budget | New stars | Real injections | Synthetic singles | Nulls | Binaries | Doubles | Deep subset |
|---|---:|---:|---:|---:|---:|---:|---:|
| Offline | 16 | 16 | 16 | 10 | 4 | 8 | 2 |
| Extended | 100 | 1,000 | 2,000 | 1,000 | 200 | 300 | 100 |
| Full | 500 | 10,000 | 20,000 | 10,000 | 2,000 | 3,000 | 1,000 |

Star counts are minima with at least half the listed minimum from each
mission. Additional trials cover native observations, inverted and
phase-randomized controls, strong primaries and two previously studied
multi-product systems. Only the latter enter as legacy development cases.

Output goes to `benchmarks/cache/phase161-<tier>`. Override
`PHASE161_DIR` for separate campaigns. Supply the same directory, manifest
and `PHASE161_TIER` to resume or rebuild a larger report. Each worker
prepares the curve once and reuses the immutable input for comparisons.
Results use the same ordering regardless of process count. A completed
trial is stored atomically with an integrity digest. The key includes
code, environment, study protocol, full dataset identity, profile and
trial recipe. A changed input invalidates reuse. Failed jobs remain in
the ledger for diagnosis and make the run exit unsuccessfully. Fix the
cause and resume. An interruption can leave a partial ledger. The report
requires all scheduled keys in order.

The [ledger](../benchmarks/v16_1/trials.jsonl) includes candidate
ephemerides, truth, per-stage hits, raw intervals, run fingerprints and
costs. The [JSON report](../benchmarks/v16_1/report.json) records the
ledger and metadata digests. Runtime and worker high-water memory are
telemetry. Nested stage times overlap. Exact repeats compare deterministic
scientific fingerprints only.

## Population and matching

1. Group all sectors or quarters by star. Within each mission, sort by
   the measured noise proxy, then shuffle blocks of four by seeded hash.
   Assign development, calibration, validation and holdout once per star.
   Treat the offline holdout as spent after inspecting this report.
2. Inject independent, exposure-integrated Cartesian-strip transits into
   raw flux before quality cuts. Periods span 0.71 to 15 days for singles.
   Geometry sets duration. Shallow means squared radius ratio at most
   500 ppm. Doubles include overlapping epochs and near 2:1 periods.
   The injected model assumes circular orbits and fixed limb darkening.
3. Retain native variability. Score the native and injected selections
   against the same injection ephemeris to flag coincidences. Inversion
   and Fourier phase randomization in sample order are stress tests.
   Unknown native signals preclude using them as certified nulls.
   Synthetic controls cover white and correlated noise, evolving activity,
   flares, jumps, diluted and undiluted eclipses, and strong primaries.
4. Match one-to-one by the Phase 15 assignment with 1% period tolerance
   and half a duration in wrapped epoch. Observable catalog references
   require a searched period and at least two distinct events sampled
   after preparation. Availability alone does not imply sufficient SNR.
5. The stage matrix counts top-ten local periodogram maxima per scale by
   period only, then matches extracted and refined candidates by period
   and epoch across all passes. Vetting and prioritization count processed
   candidates. Physical and characterization rows require a solution
   and prediction respectively. The last rows measure retained signals,
   original support and follow-up. Conditional fractions use intersections
   with the preceding row. Alternate branches can recover a missed target.
   Unsupported removals concern applied baseline steps. A wrong removal
   means no one-to-one planet match in a fully labeled simulation.

## Uncertainty and decisions

The depth target repeats the exact Phase 16 adaptive measurement on the
isolated injected planet at the selected cadence grid. Four native depth
methods supply 68%, 90% and 95% intervals. The remaining levels are
unavailable for depth. Physical covariance supplies normal approximations
at six levels. Duration uses first-order covariance propagation. Timing
uses the linear ephemeris ten cycles after its reference epoch. These
diagnostics include potentially unreliable fits and remain conditional
on detection, fitting and interval availability. The JSON gives signed
bias, absolute error, width, normal-equivalent standardized residuals
and the interval score, which adds twice the miss distance divided by
the nominal tail probability to the width.

Each calibration strategy takes the largest absolute error divided by
the corresponding one-sided interval width per star. Global, mission,
SNR and joint mission/SNR scopes use the root mean square of those
ratios. The SNR split is 10. Empirical and split-conformal strategies use
the ceiling of the nominal level times n and n + 1 respectively. Scales
only widen intervals. Unseen strata, fewer than 30 training hosts or
an unavailable rank yield no adjustment. Each fitted group records
training identity and version. Compare adjusted intervals to the paired
raw subset. Exchangeability across stars, particularly across simulated
and observed populations, remains an assumption.

Bootstrap 2,000 whole-star resamples. Proportion bounds include a Wilson
guard using the independent host count so zero observed failures still
have a positive upper bound. These are descriptive bounds. After 30
hosts, an interval wholly inside the protocol target passes, one wholly
outside fails, and overlap remains inconclusive. Evaluate validation
and holdout separately. The main interval gates use Student depth
intervals. Method-specific results are also reported. Operational checks
cover failed trials, unsupported baseline removals and replay equality.

Paired comparisons reuse identical inputs across Phase 15, adaptive
15.1, morphology 15.2, diagonal and autoregressive 15.3, and standard
Phase 16. The deep subset also compares standard and Bayesian runs.
The short offline chains exercise failure diagnostics. Ranks on detected
signals are selection-conditioned. A separate matched-prior population
uses the Phase 11 simulator with fresh seeds for simulation-based
calibration. Ranks from ineligible runs cannot certify calibration.
No experimental method is promoted automatically.

## Offline findings

The [78-trial report](../benchmarks/v16_1/report.md) shows eight new
matches in 16 real injections. None matched the same ephemeris in the
native control. The validation stars yielded three of four and the
holdout stars one of four. Only one of 12 catalog references was matched
across all native inputs, including periods outside the search range.
The synthetic doubles yielded both planets in two of eight systems.
One of ten synthetic nulls produced a retained signal and none reached
follow-up. One binary and one inverted observation reached follow-up.

The nominal 68% Student depth interval covered seven of nine matched
validation injections and four of eight holdout injections. These
counts include simulated and real inputs. No calibration group reached
30 independent training hosts. The short sampler failed diagnostics on
all 12 attempts and neither matched-prior run qualified. The evidence
supports regression testing only. All scientific gates remain inconclusive.
