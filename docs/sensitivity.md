# Phase 5.2 controlled detrending comparison

**Keep the one-step biweight as the reference and choose the window explicitly.**
The linear fit improved lower-tail retention on development targets but did
not reproduce that advantage on the new targets. Both regressions produced
larger out-of-event artifacts. They remain opt-in experiments.

## Reproduce the comparison

```sh
make -s sensitivity > /tmp/development.jsonl
make -s sensitivity-validation > /tmp/validation.jsonl
make -s profile-detrending > /tmp/performance.jsonl
```

The development run includes the ten original configurations and two new
fits. The original measurements were taken before adding regression.
The validation run compares three estimators at the same two-day width on
[separate, checksum-pinned products](../benchmarks/v2/products.json) from
Kepler quarter 2 (KIC 11446443) and TESS sector 2 (TIC 25155310). These
targets were excluded from development. Reserve additional products for
future independent checks if tuning against these results. The v1 evaluation
targets remain available via `uv run --locked python -m benchmarks.sensitivity
--split evaluation`. Add `--column SAP` to repeat a sweep on SAP.

Each product contributes 36 paired PDCSAP cases from its longest segment.
The two fits in each pair receive the same cutout with and without the
injected signal. Only the [scorer](recovery.md) receives the truth profile.

- At the middle cadence, inject 1,000 ppm boxes and trapezoids lasting
  0.5, 1, 2, 4, 6, 8 and 12 hours.
- Repeat 2, 6 and 12 hour boxes at 100, 300, 500, 3,000 and 10,000 ppm.
- Move a two-hour 1,000 ppm box to a cadence midpoint, each segment
  boundary, and the steepest rising and falling slopes and extrema of
  a roughly 0.2-day moving average. These are proxies for local structure.
  Edges truncate the event. Gap isolation is also covered by synthetic tests.

Cutouts include 1.05 days on each side of the event where available. The
benchmark reports the largest induced dip and brightening outside the
event, out-of-event RMS change, peak recovered deficit relative to the
injected depth, maximum profile error on clipped windows, convergence and
fallback frequency. Artificial cutout boundaries can affect these diagnostics.
Results describe sampled, single-event perturbations. They cannot establish
population completeness or the false-positive rate of a future detector.

## Results

Group JSON rows by strategy. Count supported pairs with non-null retention,
then compute percentiles over those pairs using linear interpolation.
Depth and area are percentages. The final column is the 95th percentile
of the maximum induced out-of-event dip per pair in ppm. Negative retention
means the paired signal changed sign. The sweep deliberately includes
injections longer than some short fitting windows.

### Development

| Strategy | Supported | Median depth | P5 depth | Median area | P95 dip (ppm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| median | 180/180 | 65.71 | 0.00 | 63.14 | 0.00 |
| iterative | 180/180 | 82.72 | -0.08 | 80.92 | 41.84 |
| asymmetric | 180/180 | 83.83 | -0.08 | 82.09 | 46.91 |
| mask | 180/180 | 84.06 | -0.08 | 82.30 | 45.18 |
| central | 170/180 | 98.54 | 0.81 | 93.74 | 88.63 |
| biweight-0.3 | 180/180 | 43.19 | 0.00 | 38.04 | 41.02 |
| biweight-0.5 | 180/180 | 76.15 | 0.00 | 75.34 | 36.38 |
| biweight-1.0 | 180/180 | 98.70 | 24.50 | 98.15 | 20.26 |
| biweight-1.5 | 180/180 | 99.12 | 59.06 | 98.99 | 11.33 |
| biweight-2.0 | 180/180 | 99.34 | 66.52 | 99.14 | 8.91 |
| linear | 180/180 | 99.70 | 79.46 | 99.66 | 505.45 |
| quadratic | 180/180 | 99.17 | 41.71 | 99.02 | 726.37 |

### Independent validation

| Strategy | Supported | Median depth | P5 depth | Median area | P95 dip (ppm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| biweight-2.0 | 72/72 | 98.82 | 76.52 | 98.80 | 2.89 |
| linear | 72/72 | 98.69 | 75.66 | 98.64 | 406.44 |
| quadratic | 72/72 | 91.54 | 45.49 | 91.36 | 557.92 |

### Operating conditions

The research goals remain 95–105% median depth, at least 85% fifth-percentile
depth and at least 95% median area. Require full support, review amplification
and artifacts, and check performance separately by duration and sampling.
No tested configuration met all three goals across the full validation sweep.

For the 16 interior, 1,000 ppm duration cases up to four hours on the new
targets, two-day biweight retained 99.3% median depth, 93.6% P5 depth and
99.2% median area. Linear regression also cleared the three targets in
this subset. Quadratic regression missed the P5 target. Keep the simpler
biweight as the starting point for these conditions. For longer, partial
or shallow events, compare independent scales and inspect support and
artifacts. The three- and four-day candidates have no general scientific
qualification from this sweep.

## Performance

The profiler uses centered 250- and 1,000-sample PDCSAP sections, fixed
0.5- and 2-day widths, and all seven duration-family widths together
(`width` is null). It times one untraced call and measures peak traced
allocations in a separate call. These are local observations, sensitive
to hardware and load. Traced bytes exclude some native memory.

| Target | Fit | Width | Seconds per 1,000 samples | Peak KiB for 1,000 samples |
| --- | --- | --- | ---: | ---: |
| KIC 11446443 | Biweight | 2 days | 0.021 | 206 |
| KIC 11446443 | Biweight | All seven | 0.148 | 883 |
| KIC 11446443 | Linear | 2 days | 0.122 | 231 |
| KIC 11446443 | Linear | All seven | 0.866 | 1051 |
| KIC 11446443 | Quadratic | 2 days | 0.157 | 231 |
| KIC 11446443 | Quadratic | All seven | 0.971 | 1052 |
| TIC 25155310 | Biweight | 2 days | 0.036 | 273 |
| TIC 25155310 | Biweight | All seven | 0.227 | 1216 |
| TIC 25155310 | Linear | 2 days | 0.183 | 309 |
| TIC 25155310 | Linear | All seven | 1.152 | 1399 |
| TIC 25155310 | Quadratic | 2 days | 0.24 | 309 |
| TIC 25155310 | Quadratic | All seven | 1.506 | 1401 |
