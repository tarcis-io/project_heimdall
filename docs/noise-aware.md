# Phase 6.1 noise-aware detrending evaluation

Keep independent processing paths. The production evaluator requires only
observations and configuration. It never sees injection truth and does not
select a winning filter.

## Compare configurations

```python
from heimdall.engine import (
    Detrender,
    DetrendMethod,
    DurationFamily,
    NoiseCharacterizer,
    NumericalCurve,
    evaluate_detrending,
    normalize,
)

curve = NumericalCurve(normalize(report).curve)
comparison = evaluate_detrending(
    curve,
    strategies=(Detrender(1), Detrender(1, DetrendMethod.MEDIAN)),
    noise=NoiseCharacterizer(
        durations_hours=(2, 6, 12),
        lags_hours=(1, 3, 6),
        local_bins=20,
    ),
    families=(DurationFamily(1, 3, (0.5, 1)), DurationFamily(3, 12, (1, 2))),
)
for option in comparison.configurations:
    print(option.scale.window_days, option.scale.curve.detrending[-1].config)
    for d in option.noise.alignments:
        print(d.estimates[0].hours, d.precision_ppm, d.reliability, d.warnings)
```

The strategy supplies the method and its settings. Family widths replace the
template width. Each strategy runs once per distinct family width in input
order. Omitting families uses [seven widths](detrending.md#duration-families).
The result retains the original snapshot and noise report. Each entry includes
an immutable scale result with its own curve, family memberships and fitting
history, plus [noise and support diagnostics](noise.md#phase-61-diagnostics).

Skipped, unconverged, fallback and edge fractions refer to the last fit and
use the original row count as denominator. The excluded fraction includes
all masks and exclusions honored by noise measurement. Segment dispersion is
the population standard deviation of supported segment alignment medians in
ppm for each duration. It is unavailable with fewer than two such segments.

## Reproduce the experiment

```sh
make -s noise-recovery > /tmp/development.jsonl
make -s noise-recovery-validation > /tmp/validation.jsonl
```

The runner selects the longest quality-filtered PDCSAP segment per target.
It uses the five v1 development products and two [separately pinned v3
products](../benchmarks/v3/products.json). KIC 6922244 and TIC 410153553
were reserved for this validation. Treat them as observed data for future
tuning. Each JSON line contains either the configuration and profiling data,
the trials and eligibility decision, or the nondominated widths.

For each target, compare one-step biweight windows of 0.5, 1 and 2 days.
Inject 100 and 1,000 ppm boxes lasting 2, 6 and 12 hours. Center the middle
event on the middle cadence or half a cadence later. Repeat each as both a
single event and a three-event sequence spaced by 30% of the observed span.
These 24 profiles per target produce 360 development and 144 validation
comparisons. They are paired perturbations on seven targets, not 504
independent stars. Native flux is multiplied by the injected profile's
transmission before normalization. Measurement errors stay fixed in native
units. Both paths use the same preprocessing and unmasked detrending.

The recovered profile is one minus the filtered injection divided by the
filtered control. Depth is the median in-event deficit over the sequence.
Area is the ratio of sampled in-event sums. The artifact metric is the
largest absolute out-of-event change divided by injected depth. Any skipped
in-event row invalidates the trial. Divide recovered depth in ppm by the
matched full control segment's median ordinary and robust precision at that
duration. Zero or unavailable denominators yield absent ratios. Both
denominators already reflect time averaging, so do not multiply by beta
again. These ratios compare configurations. They are not detection
significances. The reported fractional reduction in ordinary precision
uses the normalized control as the reference.

## Eligibility and Pareto comparison

For each target and duration, evaluate the eight trials together. The
following are experimental screening thresholds, not statistical guarantees.

| Constraint | Requirement |
| --- | --- |
| Recovery support | Both ratios available for all trials |
| Median depth retention | 95–105% |
| Fifth percentile depth retention | At least 85% |
| Median area retention | At least 95% |
| Worst relative out-of-event artifact | At most 20% |
| Absolute control median bias | At most 50 ppm |
| Control support | At least 10 bins at every offset |
| Skipped or unconverged control rows | At most 5% |

Among eligible widths, maximize both median depth-to-noise ratios and
minimize worst artifact, absolute median bias and worst absolute depth
retention error. JSON objectives use this order and negate the two ratios
so lower is better throughout. A width is dominated only if another is at
least as good on every objective and strictly better on one. Ties remain.
An empty frontier means no width passed all constraints.

## Reference run

Median depth retention by duration includes all measured cases, even if
a configuration failed screening. Times are median untraced seconds per
1,000 samples for control detrending plus noise characterization. The maximum
peak traced allocation comes from separate calls on the actual segments,
excluding archive I/O and normalization. Timing and memory are host-specific.

| Split | Width (days) | 2 h | 6 h | 12 h | Seconds / 1k | Peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| development | 0.5 | 87.0% | 45.0% | 13.4% | 0.029 | 558 |
| development | 1 | 92.0% | 75.5% | 43.4% | 0.029 | 575 |
| development | 2 | 95.9% | 87.2% | 74.8% | 0.03 | 603 |
| validation | 0.5 | 83.3% | 50.5% | 22.3% | 0.027 | 559 |
| validation | 1 | 90.6% | 75.8% | 49.6% | 0.03 | 575 |
| validation | 2 | 94.7% | 87.1% | 76.8% | 0.037 | 603 |

For two-hour events, both the one- and two-day windows remained competitive
on 16 Cyg A, HAT-P-7, Kepler-10 and pi Men. No width passed on Kepler-17.
For the new Kepler product only the two-day width qualified, with 97.2%
median retained depth. Its one-day alternative failed the artifact screen.
No width qualified on the new TESS product. No tested width cleared every
screen for six- or twelve-hour events on either split. The TESS segments
also had limited long-duration support. Their twelve-hour estimates lacked
at least one offset.

## Inputs for Phase 7

Keep the normalized snapshot, independent curves, uncertainties, time and
quality columns, duration memberships, provenance, masks, segment boundaries
and noise reports together. Use the one- and two-day curves as comparison
inputs for short events. For longer events retain alternatives with explicit
warnings. The three- and four-day family widths were not evaluated here.
Do not interpret an empty frontier as absence of transits, silently drop
observations or treat a high ratio as a detection. The [Phase 7 experiments](detection.md) extend the comparison to full
products and measure recovery and false alarms without automating selection.
