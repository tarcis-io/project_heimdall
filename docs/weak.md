# Phase 15.3 · Weak transits and residual calibration

**Keep the search opt-in.** Nine of sixteen targets passed. A blind
replacement of the existing search lost 21 matched signals on the
136-case replay and gained seven. The Phase 15.2 pipeline, candidate
lists, thresholds and service decisions remain unchanged.

## Running the experiment

Use a normalized numerical curve from one exposure family. The example
reads a Kepler fixture and the frozen default calibration.

```python
import json
from pathlib import Path

from heimdall.core import WeakCalibration, WeakSearchConfig
from heimdall.engine import NumericalCurve, normalize, preprocess, search_weak
from heimdall.worker import read_fits

root = Path("benchmarks/v15_3")
product = json.loads((root / "products.json").read_text())[0]
raw = read_fits(Path(product["path"]))
curve = NumericalCurve(normalize(preprocess(raw)).curve)
null = json.loads((root / "calibration.json").read_text())
config = WeakSearchConfig()
cal = WeakCalibration(config, tuple(null["maxima"]), tuple(null["residual"]))
search = search_weak(curve, raw.exposure_seconds, config, cal)
for peak in search.review:
    print(peak.candidate, peak.fit.events, peak.tail)
```

Without a calibration, the search returns diagnostics and an empty
review list. A settings mismatch raises an error. Review is the highest
available decision. No weak candidate authorizes follow-up, a change to
the input photometry or a production removal.

## Search and support

1. Estimate the local median independently across gaps larger than five
   cadences. The window spans about 0.7 days, capped at 401 samples.
   Estimate scatter with the median absolute deviation. Clip deficits
   to three robust standard deviations **only** for the Phase 6 lag-one
   correlation calculation. At least 30 pairs are required. Shrink the
   correlation toward zero and cap it at 0.92. Sparse or degenerate
   estimates revert to independent errors.
2. Run a box search from one to ten days on 1,600 logarithmic periods
   with widths of 1.25, 2, 2.75 and 3.75 hours. Retain six separated
   seeds and refine each in period and phase. This bounded search is
   designed for short-period signals. Its grid differs from Phase 15.2.
3. Fit exposure-integrated trapezoids in local windows. Standardize by
   the larger of the formal and robust noise scales. Apply the AR(1)
   innovation operator to flux deficits, templates and nuisance columns,
   resetting at event boundaries and gaps. Project out local intercepts
   and overlapping templates. Require uncontaminated shoulders on both
   sides. Reject rank-deficient fits. The fitted depth divided by its
   scatter-inflated conditional error is the matched-filter score.
4. Require three distinct sampled events, two-thirds positive events,
   at most 55% of positive evidence from one event, positive evidence in
   both chronological halves, event depth scatter at most twice the depth
   and a score of at least three after dropping each event. This last
   diagnostic holds the fitted nuisance projection fixed.
5. Only supported peaks scoring at least ten may create a scratch model.
   Compare competing peaks by the reduction in weighted residual sum of
   squares on the same full cadence set. Roll back a non-improving model.
   Repeat for up to four rounds. After each selection, compare additive
   model correction and an expanded mask spanning 1.7 fitted durations.
   The model branch scores jointly on the original rows. The masked
   branch scores on the retained rows. Neither modifies the input.
6. Veto phase-coincident integer harmonics of prior models and alternating
   subsets of doubled periods. A near-resonant signal must supply distinct
   events. Other proposals in a strong round must recur after conditioning
   on its winner. Keep competing, provisional, alias and failed-support
   evidence for inspection.

The scalar AR(1) operator is a regularized approximation. It ignores
longer-lag covariance and changes in correlation within the observation.
A moving-average noise process need not be well represented by AR(1).
The diagonal control repeats the entire search with whitening disabled.
It has its own calibration.

A separate [whitening study](../benchmarks/v15_3/whitening.json) uses
64 evaluation controls and 296 test blocks per noise family. Within each
continuous stretch, adjacent 128-point blocks estimate and evaluate a
local AR filter or a regularized Welch spectral filter. The discovery
continuum and global AR coefficient use the entire curve. Median absolute
sample correlation on the correlated-noise controls was as follows.

| Filter | Lag one | Lag four |
| --- | ---: | ---: |
| Diagonal | 0.727 | 0.121 |
| Global AR | 0.123 | 0.432 |
| Local AR | 0.129 | 0.426 |
| Spectral | 0.108 | 0.155 |

The global filter reduced lag-one correlation but left substantial
lag-four structure. This is a plausible contributor to the observed
losses on correlated noise. Spectral filtering increased lag-one
correlation on the white controls from 0.062 to 0.111. Local AR and
spectral filters remain diagnostic only. The block study does not
establish their transit recovery rates.

## Calibration and independent populations

The [plan](../benchmarks/v15_3/plan.json) sets population sizes and
thresholds. The [baseline manifest](../benchmarks/v15_3/baseline.sha256)
pins the earlier trials, report, calibration and search implementation.
The 136 old cases are diagnostic only. Early development exposed doubled
periods and contamination at the edges of masks. The final run uses fresh
synthetic seeds and injection timings. The same 40 archive stars were
also inspected during development. They are independent of earlier
phase holdouts, not an untouched external survey validation sample.

Each calibration records the maximum over the entire enabled trajectory,
including both residual branches. The 2,000 noise-only searches estimate
the global tail. Another 500 searches with an injected strong primary
estimate the maximum over residual rounds, with zero for empty rounds.
Each empirical tail is the number of maxima at least as large as the
score, plus one, divided by the sample size plus one. Residual decisions
use the larger of both tails. A review requires support, score at least
five and tail at most 0.01. These are synthetic search-level screens.
Applying them to native stellar variability is experimental.

The independent synthetic evaluation uses 1,000 noise-only controls,
200 primary-only systems, 400 shallow singles, 400 shallow secondaries,
200 shallow tertiaries, 100 four-planet systems and 300 paired depth
experiments. Exposure-integrated injections use an independent strip
integrator. Trials span two cadence families, 24 and 30 days, white and
four-sample correlated noise, gaps, discontinuities, sinusoidal variability,
overlap and near resonance. One-to-one matching uses the Phase 15 period
and epoch tolerances. The report stratifies recovery by duration, nominal
event count, injected depth and a first-difference SNR proxy. These
strata overlap and do not isolate causal effects.

## Results

| Measure | Observed | Gate |
| --- | ---: | ---: |
| Shallow singles | 373/400 (93.25%) | ≥93% |
| Correlated shallow singles | 175/200 (87.5%) | ≥85% |
| Shallow secondaries | 305/400 (76.25%) | ≥80% |
| Correlated shallow secondaries | 123/200 (61.5%) | ≥75% |
| Complete doubles | 305/400 (76.25%) | ≥90% |
| Complete triples | 95/200 (47.5%) | ≥80% |
| Complete four-planet systems | 68/100 (68%) | ≥70% |
| Archive injections | 372/400 (93%) | ≥85% |
| Archive grazing injections | 147/160 (91.88%) | ≥70% |
| Synthetic review purity | 97.50% | ≥98% |
| Noise-only review | 12/1,000 (1.2%) | ≤2% |
| Noise-only follow-up | 0 (disabled) | ≤5% |
| Unsupported scratch models | 0 | 0 |
| Total loss over 5% | 82/300 (27.33%) | ≤10% |
| Blind removal loss over 5% | 15/300 (5%) | ≤5% |
| Median absolute blind transfer deviation | 0.33% | ≤2% |

The double and triple cohorts deliberately contain a shallow companion.
Their recovery rates cannot be compared directly with the earlier mixture.
On the identical replay, 35 shallow singles were recovered in each search,
with three gains and three losses. For the 32 prior shallow companions,
the experimental search recovered 19 versus 25 previously.

Whitening gained 37 shallow singles and lost 16 relative to diagonal
weighting. It recovered 305 secondaries versus 288, but correlated
secondaries fell from 153 to 123. Tertiary recovery fell from 124 to
96 of 200. Noise-only reviews rose from ten to twelve. The Wilson 95%
interval for the latter rate spans 0.69–2.09%. Three of 200 independent
primary-only systems had an unmatched review. No algorithm is selected
using the injected labels.

The [40 archive stars](../benchmarks/v15_3/products.json) contributed
ten injections each. Kepler recovered 198/200 and TESS 174/200. All 160
central injections and 65/80 shallow injections matched. The overall
95% host-bootstrap interval spans 87.25–97.5%. There were 173 unmatched
review entries, including 130 on TESS. Native signals and aliases may
contribute to that workload. The 40 unmodified controls produced 20
review entries. Separate repeated observations recovered 2/2 references
for TOI-125, 2/3 for TOI-270, 2/3 for Kepler-24 and 4/5 for Kepler-80.

## Paired depth attribution

Toggle the injected secondary on the identical noise realization. Repeat
median normalization, trend estimation, selection and primary modeling
blind on both curves. Reference times are confined to the scorer. Measure
mean central flux within a quarter duration against the median shoulder
at 0.8–1.6 durations. Compare the injected increment on matched cadences
at each stage. Report amplification, attenuation and unavailable cases.

- Raw and median-normalized increments had zero losses above 5%. Refitting
  the trend produced 26/300 such losses. Freezing the continuum produced
  none. These measurements concern the experimental median continuum.
- With the same additive primary correction on both curves, 2/300 lost
  over 5% of the pre-removal increment. Blind refits lost 15/300. The
  nonlinear shoulder ratio can change even with identical corrections.
- The expanded mask removed central samples in 172/300 cases. Three
  masked measurements were unavailable. Total loss compares the residual
  estimate against the isolated physical profile and includes noise,
  sampling, continuum and overlapping signals.
- The joint fit uses the reference secondary timing for conditional depth
  diagnostics and the blind primary as a nuisance template. Its 512-draw
  event bootstrap covered 248/300 central depths (82.67%) at nominal 95%.
  Treat these intervals as uncalibrated.
- The blind search matched 231 secondaries in the transfer cohort. Six
  physical fits reached the iteration limit. Of the 225 fitted profiles,
  34 underestimated central depth and 131 overestimated it by more than
  5%. The 75 unavailable physical measurements remain outside this rate.

## Reproduction

```sh
make phase153 PHASE153_WORKERS=4
make phase153-report PHASE153_DIR=benchmarks/v15_3
make check
```

The first command writes a fresh experiment to `benchmarks/cache/phase153`.
The second rebuilds [calibration](../benchmarks/v15_3/calibration.json)
and the [readiness report](../benchmarks/v15_3/report.json) from the
[trial ledger](../benchmarks/v15_3/trials.jsonl) and the separately
calibrated [diagonal comparison](../benchmarks/v15_3/diagonal.json).
Routine tests replay selected real and paired cases offline and verify
all product hashes. Automatic release stays disabled. Phase 16 is deferred.
