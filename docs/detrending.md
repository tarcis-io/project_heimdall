# Detrending normalized light curves

Use this optional stage after [normalization](ingestion.md#normalization-and-segmentation)
to suppress variations slower than a transit. A local fit cannot distinguish
stellar variability from instrumental drift or a long transit on the same
timescale. Choose a window wider than the dips of interest and short enough
to follow the baseline. Compare several widths on the same input.

```python
from heimdall.engine import Detrender, DetrendMethod, NumericalCurve, normalize

curve = NumericalCurve(normalize(report).curve)
stage = Detrender(window_days=0.5, method=DetrendMethod.BIWEIGHT)
flattened = stage(curve)
fit = flattened.detrending[-1]
```

For a configured detector, use `Pipeline(detector, stages=(stage,))` with
the original normalized request. To inspect a baseline without applying it,
use `stage.estimate(curve)`.

## Fit and edge behavior

Each window spans half the requested width on each side of the timestamp,
including both endpoints. Actual time determines membership even for uneven
sampling. Windows stop at segment and product boundaries. For a plain curve
without segment metadata, gaps over five median cadence intervals split the
fit. Set `max_gap_days` to replace this fallback or subdivide existing segments.
Edges use available data without padding or extrapolation.

- `MEDIAN` takes the median of the unmasked fluxes.
- `BIWEIGHT` (default) starts at the median and applies one Tukey biweight
  location step with tuning constant 6 and unscaled median absolute deviation
  (MAD), following the [Astropy location convention](https://docs.astropy.org/en/stable/api/astropy.stats.biweight_location.html).
  Zero MAD returns the median.

Each row has a baseline in `fit.trend` and a usable sample count in
`fit.support`. Below `min_samples` (default 5, minimum 3), the baseline is
one and the unchanged row appears in `fit.skipped_indices`. Check these rows
before interpreting residuals. Applying a nonpositive or nonfinite baseline
raises `InvalidInput`. Flux and any measurement uncertainty are divided by
the same baseline. This treats the fitted trend as fixed and excludes its
estimation uncertainty. Times, quality flags and normalization metadata stay
intact.

## Protecting known events

Pass inclusive intervals in the same time system as the input (BJD TDB for
archive products). Masked measurements remain in the output and are excluded
from every local fit. Their zero-based indices appear in `fit.masked_indices`.
For a refit, start again from the original normalized curve.

```python
from dataclasses import replace

protected = replace(stage, transit_windows=((start_bjd, end_bjd),))
refitted = protected(curve)
```

The [offline regressions](../tests/fixtures/README.md) compare paired injections
with and without masking. In these specific 12-hour fits, the unmasked median
recovered as little as 0.149% of flux for a 0.3% dip. Both filters preserved
the full injected change with the interval masked. This comparison assumes
known event times and does not measure detection performance.

Both archive benchmark targets use a 0.5-day biweight window and report
the configuration, trend range and count of unsupported rows.

## Blind detrending

The experimental estimators work without an ephemeris. Start each comparison
from the same normalized input. Results follow the requested width order.

```python
from heimdall.engine import AsymmetricWeighting, Detrender, IterativeBiweight

estimator = IterativeBiweight(protection=AsymmetricWeighting())
stage = Detrender(window_days=0.5, estimator=estimator)
outputs = stage.evaluate_windows(curve, (0.3, 0.5, 1.0, 1.5, 2.0))
fit = outputs[1].detrending[-1]
```

The iterative estimator initializes at the median, fixes the initial raw MAD
and recomputes Tukey weights around the updated location. Defaults are a tuning
constant of 6, five updates and an absolute change tolerance of 1e-6 in relative
flux. For zero MAD it returns the median. At the iteration limit it retains
the last estimate and reports whether it converged.

Optional protection runs on each update using residuals divided by 1.4826
times the initial MAD. It never receives injection times.

- `AsymmetricWeighting()` multiplies the weights of negative residuals beyond
  two robust standard deviations by 1 / (1 + excess²).
- `ProvisionalMask()` assigns zero weight to negative residuals beyond 2.5
  robust standard deviations.
- Both prioritize the deepest eligible dips. At most `max_fraction` (default
  20%) of each local sample may be affected. Protection cannot reduce the
  number of positive Tukey weights below `min_samples`. An already sparse
  robust fit receives no additional exclusions. Check effective support.
- Independently, `Detrender(0.5, protected_days=0.1)` omits the central 2.4
  hours around **every** fitted timestamp. The fit requires `min_per_side`
  rows on each side (default one) and sufficient total support. Insufficient
  windows pass through unchanged. This particularly affects segment edges.

### Diagnostics and extensions

`support` counts rows after explicit masks and the central guard, before
weighting. `effective_support` uses the squared sum of weights divided by
the sum of squared weights. For an ordinary median it counts input samples,
and for a zero-MAD biweight it counts samples tied at the median.
`iterations` is zero for skipped rows. Inspect `converged` on fitted rows.
`edge_indices` identifies clipped windows. `trend_range` includes unity
fallbacks. `excluded_by_fit` and `downweighted_by_fit` map output indices to
the original row indices affected by blind protection in the final update.
Explicit event masks remain in `masked_indices`.

To supply a `TrendEstimator`, expose an `AnalysisConfig` and implement
`fit(values, min_samples)` on one read-only flux window. Return a `WindowFit`
with a positive location, effective support and optional local indices.
The stage maps local indices back to the combined curve. To supply a
`TransitProtectionStrategy`, expose a config and implement `weights(residuals)`
returning aligned factors in [0, 1]. See the [contract tests](../tests/contracts/test_preprocessing.py).

Blind protection can bias the estimated baseline upward. Check the
[recovery comparison](recovery.md) before interpreting small residual dips.
