# Blind transit recovery benchmark

Run the development sample first. Freeze configurations before evaluating
the held-out sample. Each command emits one JSON record per paired case.
The archive cache and SHA-256 checks are shared with the ingestion benchmark.

```sh
make -s recovery > /tmp/development.jsonl
make -s recovery-evaluation > /tmp/evaluation.jsonl
```

The compact run covers seven fixed injections per column on each of five
development and four evaluation targets. The grid spans 100–10,000 ppm,
0.5–12 hours, box and trapezoidal profiles, the interior and both edges of
the longest segment. Centering an event at an edge deliberately truncates it.
The trapezoid uses 10% of its duration each for ingress and egress. The
compact cases pair particular durations with particular depths and positions.
For independent sweeps, run `uv run --locked python -m benchmarks.recovery --full`
for the Cartesian grid of 420 cases per product and flux column. Add
`--memory` to trace peak allocations per pair. Tracing slows the timing test.

The runner applies identical stages independently to the unmodified control
and a multiplicatively injected copy. Each cutout keeps the maximum window's
half-width plus 0.05 days beyond the event when available. No mask, event
center, shape or depth is supplied to the stage. Measurements describe
detrending conditional on the sampled data, including any real events.

- Compute the recovered profile as one minus the filtered injection divided
  by the filtered control. Depth retention uses the median across the injected
  flat bottom divided by input depth. Area uses the ratio of in-event sample
  sums. Both refer to observed cadences only.
- Duration uses the ratio of in-event counts above half the injected depth.
  Timing is the shift between mean timestamps of these half-depth samples
  in minutes. No recovered half-depth samples gives a null timing.
- If either fit skips any injected cadence, the four recovery metrics are
  null. Report support alongside quantiles. Unconverged fits are retained
  and flagged separately.
- The maximum positive recovered deficit outside the event measures induced
  dips. Control bias and unscaled median absolute deviation (MAD) describe
  the filtered control. All three are in ppm. Real controls contain stellar
  and instrumental structure. Flat synthetic controls check for spurious
  signals without those confounders.

## Reference results

The compact comparison used both SAP and PDCSAP, for 1,260 filter and
injection combinations. Both columns of a target share observations.
These empirical percentiles do not estimate population completeness.
For each strategy, exclude null recoveries and compute the fifth percentile
(P5) and medians over supported cases. Depth and area are percentages.
Only the one-step biweight varies in width. All other windows are 0.5 days.

### Development

| Strategy | Supported | P5 depth | Median depth | Median area | Median MAD (ppm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| median | 70/70 | 3.2 | 92.1 | 78.9 | 42.6 |
| biweight-0.3 | 70/70 | 0.0 | 79.7 | 61.9 | 40.5 |
| biweight-0.5 | 70/70 | 3.8 | 94.8 | 91.3 | 42.7 |
| biweight-1.0 | 70/70 | 45.2 | 97.8 | 97.8 | 55.0 |
| biweight-1.5 | 70/70 | 65.9 | 99.2 | 98.5 | 66.7 |
| biweight-2.0 | 70/70 | 76.5 | 99.2 | 98.9 | 73.6 |
| iterative | 70/70 | 3.2 | 96.6 | 95.6 | 42.4 |
| asymmetric | 70/70 | 3.2 | 96.6 | 95.4 | 42.2 |
| mask | 70/70 | 3.1 | 96.6 | 95.1 | 42.6 |
| central | 50/70 | 3.5 | 100.0 | 100.0 | 47.7 |

### Held-out evaluation

| Strategy | Supported | P5 depth | Median depth | Median area | Median MAD (ppm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| median | 56/56 | 0.0 | 81.7 | 79.9 | 788.9 |
| biweight-0.3 | 56/56 | 6.3 | 56.9 | 54.4 | 782.6 |
| biweight-0.5 | 56/56 | 25.9 | 80.3 | 77.2 | 785.3 |
| biweight-1.0 | 56/56 | 50.9 | 91.9 | 91.5 | 806.6 |
| biweight-1.5 | 56/56 | 66.0 | 94.8 | 94.6 | 952.5 |
| biweight-2.0 | 56/56 | 75.4 | 95.9 | 95.8 | 1059.7 |
| iterative | 56/56 | 25.1 | 82.8 | 80.0 | 781.5 |
| asymmetric | 56/56 | 25.1 | 83.0 | 79.6 | 779.8 |
| mask | 56/56 | 25.1 | 83.1 | 77.9 | 780.4 |
| central | 40/56 | 29.2 | 99.9 | 99.8 | 811.8 |

## Default decision

The preliminary research goals are median depth retention of 95–105%, P5
of at least 85%, and median area retention of at least 95%. No configuration
met all three on both splits. The two-day biweight had the highest P5 but
also higher residual variability. The central guard could not fit the edge
cases. Iteration and blind protection gave modest median improvements at
12 hours with poor lower-tail recovery.

Keep median normalization and one-step biweight with an explicit window.
No universal width is established. Keep all new methods opt-in. Before
promoting one, examine amplification, unsupported events, bias and
out-of-event deficits by target, duration, cadence and depth on independent
data. Require deterministic output, unchanged row counts, isolated segments,
and passing architecture and coverage checks. Numerical regression snapshots
protect reproducibility independently of the research goals.
