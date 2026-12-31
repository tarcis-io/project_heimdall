# Phase 6 noise characterization

`NoiseCharacterizer` measures a relative-flux snapshot with a reference level
of one. Use the output of [detrending](detrending.md) to describe residuals.
Applying it directly after normalization includes any remaining slow variability.
No fitting, rescaling, clipping or transit search occurs during measurement.

```python
from heimdall.engine import Detrender, NoiseCharacterizer, NumericalCurve, normalize

curve = NumericalCurve(normalize(report).curve)
flattened = Detrender(window_days=2.0)(curve)
measure = NoiseCharacterizer(durations_hours=(1, 3, 6, 12))
summary = measure(flattened)
for duration in summary.durations:
    if duration.precision_ppm is not None:
        print(duration.hours, duration.precision_ppm, duration.robust_ppm)
```

Analyze independent width runs with `measure(scale.curve)` for each
`scale` in `detrend_scales(curve, stage).scales`. Retain each report with its
configuration. Compare depth retention as well as residual noise when judging
a filter. A filter can reduce both noise and the signal of interest.

## Rows and segments

The report records the normalization, detrending history and effective
noise configuration. `samples` counts usable rows. `excluded_indices` is
the union of explicitly masked events and unsupported detrending rows across
all stages. Set `exclude_nonconverged=True` to omit unconverged fits as well.
Blind protection only affects individual baseline fits. Its local exclusions
do not remove observations from the noise sample.

Each segment has half-open row bounds `[start, stop)`. Neither adjacent pairs
nor bins span product boundaries, normalization segments or additional
detrending splits. `max_gap_days` can introduce further splits. For a plain
curve with no prior segmentation, the default gap threshold is five median
cadence intervals. Use the product cadence where available and otherwise
the median spacing in each segment, before masking.

## Point statistics

All flux statistics use parts per million (ppm) of the reference level.
Unavailable estimates are `None`. A measured zero remains zero.

| Segment field | Definition |
| --- | --- |
| `rms_ppm` | Root mean square of (flux − 1) × 10⁶, including any offset |
| `scatter_ppm` | Sample standard deviation about the sample mean |
| `robust_ppm` | Median absolute deviation about the median divided by the standard normal 75th percentile |
| `difference_ppm` | Same robust scale on consecutive differences divided by √2 |
| `lag_one` | Pearson correlation of the left and right members of eligible pairs |
| `measurement_ppm` | RMS of supplied measurement uncertainties, if available |

Both rows of a pair must be usable and adjacent in the original segment
with spacing at most 1.5 cadences. At least two pairs are required. Constant
pair columns have undefined correlation. Differences provide a short-timescale
diagnostic and may underestimate slowly correlated variations.

## Duration statistics

The default widths are 0.5, 1, 2, 3, 6 and 12 hours. Non-overlapping
half-open bins start at the first timestamp of each segment, even when
that observation is excluded. The last observed timestamp plus one cadence
defines the end of support. Boundary comparisons allow 0.1 ms for timestamp
roundoff. Widths shorter than the cadence and partial trailing bins are omitted.

A bin needs at least `min_coverage` (default 0.8) of its duration represented
by the count of valid samples times the nominal cadence. This is an occupancy
estimate. Each segment requires `min_bins` (default five) accepted bins for
a precision estimate. Inspect segment `bins` and `samples` even if estimates
are unavailable. Pooled counts include only qualifying segments.

For each accepted bin with count n, compute its unweighted mean. The
duration fields summarize those means.

| Field | Definition |
| --- | --- |
| `precision_ppm` | Sample standard deviation of the bin means |
| `robust_ppm` | Normal-scaled MAD of the bin means |
| `white_ppm` | Sample standard deviation of the observations in accepted bins times √mean(1/n) |
| `measurement_ppm` | √mean(Σσ²/n²), propagating supplied errors as independent |
| `beta` | Measured precision divided by the white prediction, undefined for a zero prediction |
| `excess_ppm` | √max(0, precision² − white²) |

Pool each scale in quadrature with weights equal to accepted bins minus one,
then recompute beta and excess. This avoids treating offsets between segments
as within-segment variability. The pooled robust scale summarizes segment
MADs. It does not recompute one MAD over all the bin means.

The duration measure is an empirical time-averaging diagnostic. Mission
CDPP uses a separate processing method. Beta above one indicates more scatter
than expected under the independent-sample comparison. Detrending, gaps,
unmasked events and residual variability can all affect it. Small bin counts
give uncertain estimates. Excess is descriptive and cannot uniquely identify
a source of correlated noise. See [Cubillos et al. on time averaging](https://arxiv.org/abs/1610.01336)
and [Christiansen et al. on Kepler CDPP](https://arxiv.org/abs/1208.0595).

## Verification

`make test-regression` checks both SAP and PDCSAP on five offline archive
products against [independent measurements](../tests/fixtures/README.md#noise-characterization).
`make -s benchmark` and `make -s benchmark-evaluation` emit JSON lines with
the selected sample counts, configuration and pooled duration diagnostics
for the existing 12-hour biweight baseline. These runs retain unknown events.

## Phase 6.1 diagnostics

Time averaging version 1.1.0 retains the existing zero-offset values in
`durations`. The new `alignments` on each segment and on the full report
evaluate fractions 0, 0.25, 0.5 and 0.75 of each bin width. Supply
`offsets=(0.0,)` to evaluate the original alignment alone. Fractions must
be distinct in [0, 1) and start with zero. Leading and trailing partial
bins are discarded for each offset. The pooled report combines segments
within each offset before summarizing across offsets.

`AlignmentDiagnostics` contains each offset's complete `DurationNoise`,
the medians of supported ordinary and robust precision estimates, and
the ordinary precision range and population standard deviation. A single
supported offset has no dispersion estimate. These overlapping offsets
reuse the same data. Support is the minimum accepted bin count, conservatively
set to zero if any offset fails the configured minimum. Available estimates
remain visible when only some offsets have enough data.

| Support bins | Reliability |
| --- | --- |
| 0–4 | insufficient |
| 5–9 | very low |
| 10–19 | low |
| 20–49 | moderate |
| 50 or more | high |

These labels describe sample support only. They have no confidence-interval
interpretation. Warnings flag missing offsets, support below 20 and alignment
dispersion above 20% of median precision. These are review thresholds.
Segment `coverage` is the usable sample count times cadence divided by
elapsed time plus one cadence, capped at one. A singleton uses the usable
fraction of its one row.

With `local_bins=20`, a two-hour duration yields consecutive 40-hour blocks,
while six hours yields 120-hour blocks. Each starts on the segment clock.
Only occupied blocks are returned. Each `LocalNoiseEstimate` carries global
half-open row bounds, first and last timestamps, valid sample count, robust
point scatter and the same alignment statistics for that duration. Partial
tails remain visible and cannot borrow samples from the next block.
Use `block.alignment.estimates[0].hours` for the duration. Local calculations
are optional and respect all exclusions.

Use `lags_hours=(1, 3, 6)` to request a physical-time correlation profile per
segment. For each usable origin, find the nearest usable later observation
to the requested time. Ties favor the earlier observation. The default
`lag_tolerance=0.1` allows 10% of the lag plus timestamp roundoff. Inspect
the pair counts alongside Pearson correlations. Fewer than three pairs or
a constant column yields no coefficient. Pairs may share observations.
Use the sequence to inspect persistence across lags. No correlation model
is assumed. Both local blocks and additional lags are disabled by default.

See the [noise-aware comparison](noise-aware.md) for examples and validation.
