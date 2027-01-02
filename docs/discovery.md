# Phase 15.2 · Grazing discovery and depth preservation

Use this optional search to inspect transit shapes that the existing
periodic box search might miss. The Phase 15.1 result is immutable.
Complementary detections are provisional review items. They grant no
removal or follow-up permission. Automatic release remains disabled.

## Using the engine

```python
import json
from pathlib import Path

from heimdall.core import CombinedCalibration, MorphologySearchConfig
from heimdall.engine import discover_transits, search_adaptive

# Start with normalized observations and their native exposure metadata.
source = search_adaptive(curve)
path = Path("benchmarks/v15_2/calibration.json")
null = CombinedCalibration(
    MorphologySearchConfig(), tuple(json.loads(path.read_text()))
)
result = discover_transits(source, null)
for group in result.groups:
    print(group.candidate.period_days, group.sources, group.reason, group.tail)
```

For unsegmented photometry supply the physical exposure in the Phase 15
configuration. An existing `SystemRecoveryResult` can be passed directly
to `discover_transits`. Omitting calibration preserves the original
selections and labels new proposals uncalibrated. `result.candidates`
returns the retained signals in baseline order followed by additions.
Inspect `result.searches` for individual grids, epochs and fitted peaks.

The pinned null distribution is an example for the benchmark settings.
Recalibrate for a different detector, input population, cadence, exposure,
search budget or preprocessing. The API verifies the morphology settings.
The caller is responsible for using comparable input populations and
upstream settings. The reported tails are empirical search diagnostics.
They cannot establish the probability that a given candidate is a planet.

## Independent search

1. Compute deficits relative to a local median trend with a half-day
   window, split at gaps exceeding five median cadences. Use the larger
   of the reported standard error and robust empirical scatter as the
   uncertainty scale. Center the weighted deficits.
2. Scan 2,400 logarithmically spaced periods over 0.7–15 days. Fold into
   approximately 64 bins per day of period and use two circular triangular
   kernels to locate maxima. This scan has no dependency on which BLS
   peaks survived extraction.
3. Explore up to ten distinct seeds. Refine the period within one grid
   step on either side, adapting the number of samples to observing span
   and minimum duration, capped at 17 trial periods. Test five epoch
   offsets around the midpoint of the observations for each duration.
   The default durations are 0.6, 1, 1.6, 2.5 and 4 hours.
4. Integrate box, triangular, trapezoidal and parabolic deficits
   analytically over exposures. The fifth template uses the overlap
   area of a uniform disk with a radius-ratio 0.1 occultor at unit impact
   parameter. Eight midpoint samples integrate the in-contact portion.
   This is a shape approximation with a free duration and amplitude.
5. Fit the amplitude by weighted projection after accounting for a
   constant offset. Divide the signal-to-noise ratio by a duration-bin
   scatter inflation factor bounded below by one. Record event counts,
   positive contributions and the largest event's share. Retain the
   best supported fit per seed with at least three sampled events.

The template, detector and fusion interfaces are `TransitTemplateStrategy`,
`ComplementaryDetector` and `CandidateFusionStrategy`. Custom templates
receive offsets, full duration and exposures in hours and return
dimensionless deficits. Epochs elsewhere are BJD TDB and periods are days.

## Fusion and calibration

Run on the original curve and the last accepted residual when distinct.
The combined maximum spans the duration SNR of the recorded Phase 15.1
assessments and the refined morphology scores. Repeated evidence on the
same photons contributes its maximum once. Coincident events within 1%
of equal periods merge into an existing retained entry. Phase-compatible
integer multiples of two, three and four are flagged for inspection.

For a score S, compute (1 + the count of null maxima at least S) divided
by (1 + the number of null trials). At 120 independent calibration trials
the smallest possible tail is 1/121. A threshold of 0.01 therefore
requires beating every calibration maximum. A complementary addition
also needs score at least seven, two thirds positive events, no single
event contributing over 55%, original-curve support after excluding
baseline peers and space within the configured signal budget.
A stronger merged score does not change prior eligibility.

This calibration applies to the refined search maxima on the specified
synthetic controls. The controls rarely trigger a residual search.
Sensitivity to real stellar variability and repeated subtraction needs
larger, population-matched calibration samples.

## Measuring signal transfer

`JointDepthCorrection.factors` fits a local continuum and simultaneous
exposure-integrated trapezoid columns for a supported primary and
overlapping peers. Only the primary column contributes to the divisor.
Rank-deficient or ill-conditioned fits, missing exposure information,
nonpositive depth and depths above 20% are rejected. The optional
`correct` method checks support, residual scatter, remaining depth,
inversion and minimum factor. It abstains when protected intervals
are configured. On acceptance it divides both flux and observational
standard errors by the same factor, retaining quality and source rows.
These errors are conditional on the fitted model.

The benchmark toggles the injected secondary by dividing out its
known multiplicative strip-integrator profile in the control. Reference
parameters appear only in the benchmark. For each comparison, use the
same retained cadence indices in all four measurements. Estimate depth D
as median flux at 0.8–1.6 durations from the expected center minus mean
flux within one quarter duration. Keep cycles with both kinds of data.

```text
before = D(injected observations) − D(control observations)
after  = D(injected residual) − D(control residual)
transfer = after / before
```

Report loss below 0.95, amplification above 1.05, absolute deviation
from unity, shift in control sidebands and lost central sample fraction.
The delete-one-cycle jackknife estimates variation conditional on the
available events. Require at least two events and positive denominators
for the full estimate and all jackknife replicates. Return explicit
unavailable states when these checks fail.

- **Fixed** reuses the original first accepted divisor or mask. A mask
  has unit transfer on the surviving samples by construction. It may
  still discard informative central samples.
- **Single** independently refits only the primary depth and continuum
  with and without the injection.
- **Joint** independently refits the primary and available overlapping
  peer depths with the same blind ephemerides in both fits. This is the
  removal-loss gate. The comparison studies fitted divisors before the
  optional production rollback checks. It does not rerun model selection
  or infer new ephemerides in the control.

The existing total-loss statistic compares measured residual depth against
an isolated noiseless injection. It includes baseline, noise and sampling
effects. The two loss statistics answer different questions.

## Reproduction

```sh
make phase152 PHASE152_WORKERS=4
make phase152-report PHASE152_DIR=benchmarks/v15_2
make check
```

The first command recomputes the experiment offline under
`benchmarks/cache/phase152`. The second validates the pinned ledger
and rebuilds its report. See the [baseline](../benchmarks/v15_2/baseline.sha256),
[plan](../benchmarks/v15_2/plan.json), [observations](../benchmarks/v15_2/products.json),
[null maxima](../benchmarks/v15_2/calibration.json),
[trial ledger](../benchmarks/v15_2/trials.jsonl) and
[readiness report](../benchmarks/v15_2/report.json).

The 608 runs include 120 new calibration controls and 120 disjoint
noise tests, 156 synthetic signal replays, 68 previously missed grazing
injections, 120 independent real-data injections, 20 unmodified hosts
and four multi-observation comparisons. Synthetic and noise replays use
the initial fixed indices of the Phase 15.1 populations. The shallow
subset is smaller than the earlier 400-trial experiment. Compare
algorithms on the same rows. Do not interpret its absolute rate as a
change relative to the earlier full population.

Matching uses the previous one-to-one period and wrapped epoch rule.
For each reference, inspect positive raw BLS maxima within 1% of its
period, maxima within half a duration in epoch, extracted peaks, group
representatives, rank budget and selection. Attribution records the
first missing stage across the preserved baseline passes. The final
selection can still match after timing refinement. A periodogram maximum
near the reference need not be physically related. The discovery gate
counts a match in the legacy selections, extracted BLS peaks or refined
shape proposals before the final promotion decision. The benchmark
reports shape-only discovery separately.

## Results and readiness

| Matched references | Phase 15.1 | Phase 15.2 |
| --- | ---: | ---: |
| Independent injections | 95/120 | 107/120 |
| Grazing injections | 37/60 | 47/60 |
| Central injections | 58/60 | 60/60 |
| Kepler injections | 49/60 | 54/60 |
| TESS injections | 46/60 | 53/60 |
| Previously missed grazing cases | 0/68 | 4/68 |
| Two sectors on two TESS stars | 5/5 | 5/5 |
| Two quarters on two Kepler stars | 7/8 | 7/8 |

Ten held-out stars per mission each contributed three central and three
grazing injections. In 2,000 paired bootstrap resamples of whole stars,
the descriptive 95% interval for overall recovery was 81.7–95.8%.
The interval for grazing recovery was 63.3–91.7%. Point estimates
cleared the gates but both intervals include values below target.
The combined search discovered 54/60 grazing signals. Shape proposals
alone matched 44/60.

The independent injections generated 66 additional review entries.
Twelve newly matched the injected signal. The other 54 need inspection
against native variability, existing transits and aliases. The 20
unmodified hosts also generated ten extra entries. The injection
benchmark cannot label all such entries as true or false.

Of the 68 prior misses, 41 lacked an epoch-aligned local maximum,
20 had no matching extracted peak, four were outside the ranking budget
and three failed support. The four recovered cases are a diagnostic
subset excluded from independent acceptance rates.

| Synthetic measure | Result | Target |
| --- | ---: | ---: |
| Complete doubles | 58/60 | ≥90% |
| Complete triples | 29/36 | ≥80% |
| Complete four-planet systems | 16/20 | ≥70% |
| Shallow singles | 35/40 | ≥93% |
| Shallow secondaries | 25/32 | ≥80% |
| Correlated-noise shallow secondaries | 75% | ≥70% |
| Selection purity including noise controls | 329/330 | ≥98% |
| Noise-only detection | 1/120 | ≤2% |
| Noise-only follow-up | 0/120 | ≤5% |

One noise maximum passed the empirical maximum screen. The detector
added no noise-only selection. The original one was retained. There
were no duplicate synthetic matches or unsupported accepted removals.

The original residual depth missed the isolated target by more than
5% in 25/96 synthetic comparisons. Fixed correction lost no more than
5% of the measured injection increment in any retained comparison,
although 34/96 lost central samples. Independently refitted single and
joint corrections each lost over 5% in 2/96 cases, with zero median
absolute transfer bias for the joint fit. For the independent stars
23 first removals could be compared, 21 were measurable and one joint
refit exceeded 5% loss. This small conditional sample provides limited
evidence about the value of simultaneous fitting.

**Keep automatic release disabled.** The three unmet gates are shallow
single recovery, shallow secondary recovery and total depth fidelity.
The complementary detector remains opt-in. Phase 16 remains deferred.
