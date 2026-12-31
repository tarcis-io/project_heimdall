# Phase 7 · Blind periodic transit search

Use BLS on a normalized, detrended series with a baseline long enough to
sample repeated dips. The pipeline returns at most one candidate per search.
An empty candidate tuple means no eligible peak passed the configured
threshold. Neither outcome establishes whether a planet is present.

## Running a search

```python
from heimdall.core import BLSConfig
from heimdall.engine import (
    BLSDetector,
    Detrender,
    NoiseCharacterizer,
    NumericalCurve,
    Pipeline,
    evaluate_detrending,
    search_scales,
)

detector = BLSDetector(BLSConfig(min_period_days=0.7, max_period_days=15))
pipeline = Pipeline(detector, stages=(Detrender(2),), noise=NoiseCharacterizer())
# Supply detector.config as the requested config and a normalized input curve.
result = pipeline.run(request)
print(result.candidates, result.detection)

# Start each width from the same normalized input.
evaluation = evaluate_detrending(NumericalCurve(request.curve), (Detrender(1),))
for item, search in zip(
    evaluation.configurations, search_scales(evaluation, detector), strict=True
):
    print(item.scale.window_days, search.durations_hours, search.peaks[:1])
```

Each distinct width runs once per strategy. Only durations in its assigned
families are eligible. An empty duration intersection or insufficient baseline
raises `InvalidInput`. Keep the evaluation alongside the results for segment
boundaries, masks, trends and noise diagnostics. Results retain source
revisions, component configurations, effective grids, excluded indices,
weighting, baseline and time origin. Direct `detect(curve)` returns candidates
only and uses no external noise report.

## Search conventions

- Times are BJD TDB in days. Subtract the first usable time for fitting, then
  report the first fitted center on or after that origin. Gaps remain empty.
  Skip rows lacking detrending support and rows excluded by a supplied noise
  report, including explicit transit masks. Supply the report from the same
  snapshot. Configuration and count checks cannot prove data identity.
- The default grid is logarithmic in period. Linear period and uniform
  frequency grids are available via `GridSpacing`. The upper bound is at most
  baseline divided by the required event count minus one, i.e. B/(N−1).
  The lower bound accommodates the shortest trial at the allowed duty cycle.
  Automatic spacing targets roughly one third of the shortest duration in
  timing drift across the baseline. An explicit `grid_size` overrides this
  resolution. Both period and phase grids have a million-point safety limit.
- The default durations span 1–12 hours. Each trial admits boxes up to 20%
  of its period. The [Astropy BLS backend](https://docs.astropy.org/en/stable/api/astropy.timeseries.BoxLeastSquares.html)
  uses the fast binned algorithm, ten phase bins per shortest duration and
  the depth S/N objective. Bin rounding can shift fitted durations. Errors
  are the propagated flux uncertainties. When absent, use equal weights with
  a common Gaussian-scaled MAD, falling back to standard deviation at zero
  MAD. A constant curve returns zero power. Noise estimates do not rescale S/N.
- The periodogram preserves the trial order and uses zero for unusable fits.
  Rank positive local maxima, suppress neighbors drifting by less than one
  fitted duration, and require samples inside at least two distinct predicted
  events. A sampled event need not itself show a significant dip. Inspect
  up to ten peaks, with 2, 3 and 4 times the primary period and their
  reciprocals labeled within 0.5%. Only the leading eligible peak can pass
  the default S/N threshold of 8. This statistic assumes independent errors
  and has no correction for searching multiple periods or scales.

## Reproduction

Run from the repository root. Each command emits one JSON record per width.
The archive loader verifies the SHA-256 revisions in the manifests.

```sh
make -s detection > /tmp/development.jsonl
make -s detection-validation > /tmp/validation.jsonl
make -s detection-injections > /tmp/controls.jsonl
make -s detection-archive > /tmp/paired.jsonl
uv run --locked python -m benchmarks.detection_summary < /tmp/controls.jsonl
uv run --locked python -m benchmarks.detection --split validation --profile
```

The summary accepts any one run. Period and epoch counts are marginal.
Completeness requires both criteria on the accepted primary. The relative
period error must be at most 0.5% and its accumulated drift over the baseline
at most half the reference duration. Project the reference epoch to the cycle
nearest mid-observation and require the closest fitted center within half a
duration. Harmonics get separate counts. Out-of-range periods are excluded.
Only transit-free synthetic controls contribute to the false alarm fraction.

All comparisons below use 8,001 logarithmic periods from 0.7 to 15 days,
the same eleven durations at every width and blind biweight detrending on
full products. This fixed grid makes widths comparable and can be coarser
than automatic sampling. The detector receives no catalog or injection truth.

## Catalog results

All six in-range references passed at each of the five widths. Values below
use the two-day window. The [development manifest](../benchmarks/v1/products.json)
also contains Kepler-10 c outside the search interval. The unmatched
12.16889-day peak on 16 Cyg A requires investigation. Its high nominal S/N
alone cannot establish a transit.

| Reference | Split | Fitted days | Absolute epoch error (minutes) | Sampled events |
|---|---|---:|---:|---:|
| HAT-P-7 b | Development | 2.204899 | 4.40 | 39 |
| Kepler-10 b | Development | 0.837454 | 1.84 | 99 |
| Kepler-17 b | Development | 1.485446 | 0.56 | 56 |
| pi Men c | Development | 6.267451 | 0.65 | 5 |
| Kepler-6 b | Validation | 3.234170 | 0.50 | 27 |
| WASP-121 b | Validation | 1.274893 | 0.49 | 18 |

The [validation manifest](../benchmarks/v4/products.json) pins Kepler Q2 and
TESS sector 7 products from MAST. Reference period, midpoint, duration and
depth come from the NASA Exoplanet Archive composite parameters for
[Kepler-6 b](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-6%20b)
and [WASP-121 b](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-121%20b).
Both targets were held out from previous splits. They are now measured
examples. Reserve new targets for future independent evaluation.

## Injection results and limits

Circular, non-grazing geometry uses impact parameter 0.3, radius ratio equal
to the square root of fractional depth, and a/R★ derived from period and
stellar density with negligible planet mass. The [circular contact-time
equation](https://arxiv.org/abs/1001.2010) sets the box width. Average nine
subsamples per exposure. These approximations omit ingress shape and limb
darkening. Periods of 1.37, 5.21 and 10.33 days with densities of 1,400,
220 and 55 kg/m³ give durations near two, six and twelve hours. The separate
12-hour box every 1.5 days exceeds the duty limit and stays outside the totals.

Use the 16 Cyg A timestamps, gaps and quality flags with 200 ppm white noise,
with or without an additional 100 ppm exponentially correlated component
on a six-hour timescale. Two seeds give four paired controls per width.
Each control receives separate 100 and 1,000 ppm injections at each period.

| Width (days) | Recovered / 24 | 100 ppm / 12 | 1,000 ppm / 12 | False triggers / 4 controls |
|---:|---:|---:|---:|---:|
| 0.5 | 12 | 0 | 12 | 0 |
| 1 | 14 | 2 | 12 | 0 |
| 2 | 15 | 3 | 12 | 0 |
| 3 | 14 | 2 | 12 | 1 |
| 4 | 13 | 1 | 12 | 2 |

Every recovered 100 ppm injection was short. All false triggers occurred on
correlated controls. Four controls cannot calibrate a false alarm probability.

The paired archive run multiplied the original 16 Cyg A and pi Men fluxes
by the two longer profiles before normalization. It measures median in-event
loss relative to the uninjected detrended curve, divided by injected depth.
The densities describe hypothetical signals, independent of the actual
stars. At two days, the 100 ppm six-hour profiles retained 90% and 89%
respectively. The twelve-hour profiles retained 73% and 77%. Four days
raised twelve-hour retention to 82% and 80%. None of those shallow injections
won the blind search at any width. Both targets already had competing peaks.
All four 1,000 ppm injections were recovered at each width of one day or more.

Use two days as a comparison point. Preserve alternatives for long events
and inspect noise support. The results do not justify automatic scale
selection or reliable completeness claims for shallow long transits.

## Runtime and memory

One profiled Python 3.13 run measured all five widths together. Timings
exclude download, reading and normalization. Preparation includes detrending
and noise measurement. Tracing adds overhead. Peaks cover traced allocations
during preparation and search and may omit native allocations.

| Product | Used samples | Preparation (s) | BLS (s) | Peak traced MiB |
|---|---:|---:|---:|---:|
| Kepler-6 | 4,070 | 3.83 | 2.11 | 6.15 |
| WASP-121 | 16,339 | 17.20 | 3.53 | 17.85 |

Candidate-aware refitting, vetting, multi-planet iteration and other search
algorithms remain outside Phase 7.

See [Phase 7.1 ranking and calibration](ranking.md) for opt-in event
diagnostics, peak refinement, agreement across scales and the expanded
blind trials.
