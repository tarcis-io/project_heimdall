# Offline archive fixtures v1

These five original NASA mission products come from the Mikulski Archive
for Space Telescopes (MAST) at STScI. See the [MAST data use policy](https://archive.stsci.edu/publishing/data-use).
The [manifest](manifest.json) records each source URL, mission identifier,
release, processing version, file path, SHA-256 digest and reference file.
The digest covers both the archive and fixture copy because they are identical.

| Mission | Product | Targets | Rows per file |
| --- | --- | --- | ---: |
| Kepler | DR25 quarter 2, long cadence | 16 Cyg A, HAT-P-7, Kepler-10, Kepler-17 | 4,354 |
| TESS | SPOC sector 1, two-minute cadence | pi Men | 20,076 |

All five belong to the [development split](../../benchmarks/v1/products.json).
The files total about 3.7 MiB. Keep the full products to preserve headers,
checksums, gaps and original zero-based row numbers. The evaluation targets
stay out of these tests. No observation cache or network is required.

## Independent references

Run `make test-regression` from the repository root. For both SAP and PDCSAP,
the suite reads the table bytes with Python's struct module to check every
timestamp, flux, uncertainty and quality flag against the application reader.
It also checks the original header values recorded in the manifest.

[reference.py](reference.py) measures filtering and segmentation independently
using NumPy, without importing Heimdall or using a FITS reader. Its table layout is specific
to these products. The light-curve data start at byte 20,160 with 100-byte
big-endian records. The two mission epochs, nominal cadence and quality bits
are explicit. The mask uses [Lightkurve's default bit choices](https://github.com/lightkurve/lightkurve/blob/main/src/lightkurve/utils.py).
The script labels rejected rows using vectorized predicates, splits on
intervals over five nominal cadences and measures coverage by subtracting
overlapping windows. The retained times in these files are strictly increasing.
Synthetic tests separately exercise unsorted rows and duplicate timestamps.

For Phase 4 the reference script splits the selected flux samples at the
independently detected gaps and measures their medians in float64. The
regression tests divide the archived flux and error columns by those frozen
scales and compare every normalized row, timestamp, quality flag and segment
mapping for SAP and PDCSAP. Independent durations use the time range of each
retained group in seconds. Tests check sample and duration warnings against
those frozen lengths and durations, and pass the normalized curves through
two snapshot stages and a test detector. The pi Men product includes segments
of just one or two samples. No samples are removed by the warning policy.

For Phase 5 the script selects edge and middle rows of representative segments.
It directly selects samples within 0.25 days on either side, then records the
support count, NumPy median and Astropy biweight location (unity below five
samples). Tests compare the two baselines at relative tolerance 1e-13 and
check inversion of flux and uncertainty scaling across every row.

Paired tests inject a 0.3% dip lasting 0.1 days at the middle cadence of the
longest segment in each product and flux column. They compare the in-transit
flux ratio with the same observations processed without injection. A masked
fit must preserve the injected depth to absolute tolerance 1e-12. For an
unmasked fit, the expected depth comes from independent window calculations.
These tests measure the filter response on the chosen intervals only.

The frozen JSON files in `expected/` encode rejected rows as
`[start, stop, reason]` with an exclusive stop. Segment lengths partition the
remaining ordered rows. Together they specify every retained index and segment
boundary. These are independent checks of the chosen preprocessing policy.
They do not establish whether that policy preserves transit signals.

## Tolerances

| Quantity | Comparison |
| --- | --- |
| IDs, header versions, counts, flags, row selections and membership | Exact |
| Flux and error | Exact, including matching NaN positions, since binary32 widens losslessly |
| Segment median in native units | Exact median of promoted binary32 samples |
| Relative flux, scaled error and unit median | Relative tolerance 1e-14 and zero absolute tolerance |
| Full BJD timestamp | Absolute 50 microseconds, just over one binary64 spacing here |
| Intervals, baseline, coverage, cadence and exposure | Absolute 100 microseconds |
| Input integrity | Exact SHA-256 before and after preprocessing |

Timing checks use zero relative tolerance so a large Julian date cannot hide
a timing error.

## Reviewing a change

Expected values are never regenerated during normal tests. To independently
inspect a reference for one catalog ID, run from the repository root

```sh
uv run --locked python tests/fixtures/reference.py 261136679 | diff -u tests/fixtures/expected/261136679.json -
```

For a new revision, verify the source digest, headers, table layout and
development membership first. Review differences in rejected rows and gaps
before updating the manifest version and expected data together.

## Blind recovery regression

`blind-recovery.json` freezes numerical behavior for the four experimental
configurations on all five development products and both flux columns. Use
`make -s recovery` and select the two-hour, 3,000 ppm central box case for
each target and column. Compare `retention`, `area` and `outside_dip_ppm`
before accepting any update. The relative and absolute tolerances are 1e-8.
These snapshots come from the benchmark runner and complement the independent
reference anchors. Held-out products stay outside the regression fixtures.

## Time-aware regression snapshots

`local-regression.json` records the responses of the linear and quadratic
estimators on SAP and PDCSAP from all five development products. The test
takes 61 samples around the midpoint of the longest segment, applies a full
width of 40 nominal cadences and injects a five-sample 3,000 ppm box centered
on row 30. It checks paired depth, area, maximum induced brightening and dip,
and fallback frequency. Absolute tolerance is 1e-6 and relative tolerance
is 1e-7. Review numerical changes against the exact polynomial and masked
transit controls before updating these snapshots. The separate v2 validation
products are excluded from CI and from snapshot generation.

## Noise characterization

For each column the independent reference script selects the longest
segment, divides native flux and errors by direct 12-hour rolling medians,
and computes three-hour bins with scalar standard-library statistics. Frozen
values include point scatter, scaled MAD, accepted bins and samples, binned
scatter and scaled MAD, independent-sample prediction and propagated errors.
Compare ppm estimates to absolute tolerance 1e-8 and relative tolerance
1e-10. Tests also verify that excluded rows, segment ranges, configuration
history and pooled support agree with the input. These references exercise
the median path. The archive benchmark uses the default biweight estimator.

## Phase 6.1 matched controls

`noise-aware.json` contains one PDCSAP reference per development product.
Run `make -s noise-recovery` and select the one-day biweight, two-hour duration
and the 100 ppm three-event trial offset by half a cadence. Compare the
ordinary and robust medians over offsets, minimum support, depth and area
retention, largest relative artifact and both depth-to-noise ratios. The test
also recomputes every offset with scalar statistics on the full segment.
Tolerances are 1e-8 relative for precision and 1e-7 relative or 1e-8 absolute
for the paired metrics. Review changed values before accepting new references.
The v3 validation products remain outside this offline suite.

## Periodic search

`tests/regression/test_bls_archive.py` searches all five full PDCSAP products
at a two-day detrending width. It checks the sample accounting, top period,
box depth and sampled event count. Catalog comparisons use the v1 manifest.
The 16 Cyg A peak is an unmatched trigger. The v4 validation products are
fetched separately by `make detection-validation` and stay outside CI.

The [ranking regression](../regression/test_ranking_archive.py) uses the
same full 16 Cyg A and pi Men products at two and four days. It checks
how much each sampled event contributes, group membership, harmonic
identification and provenance. The independent v5 validation observations
are available through `make ranking-archive` and stay outside CI.

The Phase 7.2 handoff regression uses complete HAT-P-7 and pi Men products
offline. It checks trial epochs, local peak ranks, harmonic labels and
budgeted alternatives even when the detector's acceptance threshold rejects
every candidate. Kepler-7 and WASP-5 are separate checksum-pinned catalog
observations under `benchmarks/v6`. Run `make handoff-archive` to include them.

The [Phase 8 regression](../regression/test_refinement_archive.py) uses
the full HAT-P-7 and pi Men PDCSAP products. It checks primary timing, local
depth, convergence status, noise and segment boundaries after a five-width
blind search. Catalog truth enters the assertions only. The larger archive
comparison uses existing v1, v4, v5 and v6 manifests outside CI.

## Phase 8.1 additional TESS products

The separate `refinement/` folder contains unmodified two-minute SPOC
products for [WASP-121, sector 7](../../benchmarks/v4/products.json)
and [WASP-5, sector 2](../../benchmarks/v6/products.json). These validation
targets are independent of pi Men and were used in prior archive checks.
The linked manifests pin the TIC IDs, file names, SHA-256 digests and
catalog references. The regression checks both digests before analysis.
Both observations include a one-sided transit window and a gap. The tests
exercise both parameter fallback and use of the refined fit. The original
v1 development manifest and the reserved evaluation split are unchanged.

## Phase 9 eclipsing binary

The [v9 manifest](../../benchmarks/v9/products.json) pins the original
Kepler Q2 long-cadence FITS observation of KIC 10661783 from MAST, including
the archive URL, catalog identification and SHA-256 digest. This separate
validation fixture has 4,354 rows. The blind-search regression uses PDCSAP
flux and verifies the secondary eclipse at half phase. The same diagnostic
pipeline runs on the prior planet references. Neither the reserved
evaluation binary nor its data enter the tests.

## Phase 9.1 secondary support

The [Phase 9.1 manifest](../../benchmarks/v9_1/products.json) pins three
unmodified SPOC two-minute PDCSAP files by MAST URL, TIC ID, sector and
SHA-256. TIC 309658221 (sector 1) exercises a repeated secondary.
AI Phe (sector 2) exercises insufficient primary support. Their observation
lengths are 20,076 and 19,737 rows. The approximate periods follow the
linked literature. For these two stars the epochs are the times of minimum normalized flux
in the products, and the widths are fixed diagnostic choices. These
given-ephemeris tests make no claim of blind recovery. EBLM J0247–51 (sector 2, 19,737 rows) uses the published epoch and period,
with a fixed four-hour box, to test a shallower secondary. None of these
targets trains an empirical profile.

## Phase 10.1 geometry controls

The [physical manifest](../../benchmarks/v10_1/products.json) records the MAST
URLs, full-file SHA-256 digests, Kepler passband, literature references
and asymmetric impact errors for the three unmodified FITS files in
`physical/`. Kepler-447 tests blind grazing recovery. TrES-2 compares a
short-cadence month to the long-cadence quarter containing it. These are
regression controls. The existing AI Phe observation tests sparse support.
The [experiment guide](../../docs/modeling-quality.md) describes the
independent simulations and the injections on original flux samples.

## Phase 11.1 contact geometry

The [additional manifest](../../benchmarks/v11_1/products.json) pins
two more unmodified MAST light curves in `physical/` by SHA-256.
[Kepler-76](https://iopscience.iop.org/article/10.3847/1538-3881/ab1b30)
tests near-contact geometry in Kepler Q2 long cadence.
[TOI-564](https://arxiv.org/abs/1912.10186) tests a grazing system in
TESS Sector 8. Both tests start from a blind search. Literature
parameters are contextual and never enter the likelihood or priors.

## Phase 15 multi-planet observations

The [product list](../../benchmarks/v15/products.json) pins ten unmodified
Kepler Q2 long-cadence FITS files under `multisignal/`. Each record gives
the KIC identifier, MAST download URL, SHA-256 digest and reference signals.
The loader checks the file digest and target before normalizing the data.
The reference periods, midpoints and durations come from the
[NASA Exoplanet Archive cumulative KOI table](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html)
via [TAP](https://exoplanetarchive.ipac.caltech.edu/TAP/sync).

```sql
select kepid, kepler_name, koi_period, koi_time0bk, koi_duration
from cumulative where koi_disposition = 'CONFIRMED'
```

The snapshot uses selected hosts with multiple reference periods in the
0.7–15 day search interval. Add 2,454,833 days to BKJD to obtain BJD TDB.
Durations are in hours. Only the scorer uses these ephemerides. A single
quarter may provide too little evidence to recover some catalog signals.
The separate injection and binary trials reuse the
[Phase 14.2 product list](../../benchmarks/v14_2/products.json).

## Phase 15.1 independent and multi-quarter observations

[The manifest](../../benchmarks/v15_1/products.json) records product paths,
MAST URLs, SHA-256 digests, target IDs and timing references. The first
ten entries are eight Kepler Q2 and two TESS stars held out from the
Phase 14.2 and 15 populations. The next two join existing Kepler-24
and Kepler-80 Q2 products with Q3. The final two reuse unmodified
Kepler-17 and Kepler-6 Q2 products as single-planet controls.

Kepler timings follow the cumulative KOI query above. TESS references
use the [NASA Exoplanet Archive planetary systems table](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html)
with the following query.

```sql
select pl_name, tic_id, pl_orbper, pl_tranmid, pl_trandur
from ps where default_flag = 1 and hostname in ('TOI-270', 'TOI-125')
```

The reference tuples contain period in days, midpoint in BJD TDB and
duration in hours. Only periods in the 0.7–15 day search interval
contribute to scoring. The TOI-125 reference set therefore excludes
its longer-period planet. Native catalog trials use these references.
Injection trials score only the newly injected transit.

## Phase 15.2 discovery observations

The [Phase 15.2 manifest](../../benchmarks/v15_2/products.json) pins
22 additional unmodified MAST products in `discovery/`. Each product has
an archive URL and SHA-256 digest. Entries 1–20 are ten Kepler Q2 and
ten TESS light curves on stars distinct from the Phase 14.2 through
15.1 samples. Each contributes three central and three grazing injections,
plus a run on the unmodified flux. The remaining entries join two
sectors for TOI-125 and TOI-270, and reuse the two-quarter Kepler-24
and Kepler-80 samples. References for these comparisons come from the
[Phase 15.1 manifest](../../benchmarks/v15_1/products.json). They never
enter the search. The worker verifies block lengths and raw FITS
checksums, including products with CHECKSUM but no DATASUM.

## Phase 15.3 weak-signal observations

The [manifest](../../benchmarks/v15_3/products.json) records all 40
unmodified FITS files in `weak/`, with MAST URLs, SHA-256 digests and
target identifiers. The sample uses Kepler quarter 2 long-cadence
observations of catalog planet hosts and TESS sector 1 two-minute
observations selected from the [MIT target list](https://tess.mit.edu/wp-content/uploads/all_targets_S001_v1.txt)
with TESS magnitudes between 8 and 11. These stars are distinct from
the earlier holdouts. Native variability and catalog signals remain.
Each star contributes a native control and ten separate injections on
the same observations. Resample stars when estimating uncertainty.
The four repeated observation tests reuse Phase 15.2 products and
stay outside the independent recovery estimate.

## Phase 16 end-to-end regressions

The [case plan](../../benchmarks/v16/plan.json) reuses single products
from [v1](../../benchmarks/v1/products.json) and the two-sector and
two-quarter groups in [v15.2](../../benchmarks/v15_2/products.json).
Existing files remain unmodified. Injection cases multiply the original
flux before quality filtering and normalization. The run manifest records
the archive digest and a separate digest of the actual input rows.
The noise-only controls use generated observations. Native comparison stars
can contain signals and are excluded from the synthetic false-alarm rate.

## Phase 16.1 independent stars

The [manifest](../../benchmarks/v16_1/products.json) records the MAST URL,
target, FITS digest, median absolute successive normalized flux difference
in ppm and any reference timings for each file under `validation/`.
The eight Kepler Q2 targets come from the confirmed cumulative KOI query
above. The eight TESS targets come from the
[Sector 1 target list](https://tess.mit.edu/wp-content/uploads/all_targets_S001_v1.txt)
with 8 < Tmag < 11. No TESS catalog labels are assumed. Selection used
seed 161, excluded previously sampled identifiers and took the first
eight available products for each mission. The targets span two specific
observing windows and have different selection functions.

Keep all files for one target together. The
[prior fixture inventory](../../benchmarks/v16_1/history.json) lists
mission and catalog identifiers excluded from the new population.
These 16 stars now serve as regression fixtures. Extended and full
studies require separate manifests with fresh stars.

## Phase 16.2 independent archive pilot

The [pilot inventory](../../benchmarks/v16_2/products.json) includes two
Kepler long-cadence products from each of Q3 and Q4 and two TESS two-minute
products from each of Sectors 2 and 3. Identifiers were sampled with
seed 162 from the confirmed KOI query above and the MIT
[Sector 2](https://tess.mit.edu/wp-content/uploads/all_targets_S002_v1.txt)
and [Sector 3](https://tess.mit.edu/wp-content/uploads/all_targets_S003_v1.txt)
target lists, restricting TESS magnitude to 7–12. The first two available
products per window were kept after exclusions. Each inventory entry
includes the MAST URL, SHA-256, catalog identifier, time window, noise
proxy and any catalog reference triples. The TESS products have no
assumed planet labels.

The eight FITS files in `certification/` remain unmodified. The pilot
uses two stars per split, one per mission. The two final holdout products
have inventory and integrity checks only. Keep all eight stars outside
future independent cohorts. The 16 earlier stars under `validation/`
are now eligible only for development regression in Phase 16.2.
