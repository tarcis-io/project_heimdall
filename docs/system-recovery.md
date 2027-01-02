# Phase 15.1 · Adaptive system recovery

The search can retain a weak, repeated dip as a candidate for inspection
without using it to correct photometry. Existing [Phase 15](multisignal.md)
selections, ordering, follow-up decisions and residuals remain available.

## API

```python
from heimdall.core import AdaptiveSearchConfig
from heimdall.engine import recover_system, search_adaptive

# Reuse an existing Phase 15 MultiSignalResult.
result = recover_system(baseline)
for signal in result.signals:
    print(signal.candidate.period_days, signal.original.events)
    print(signal.detected, signal.removal_eligible, signal.follow_up)
    print(signal.legacy_rejections, signal.recovery_rejections)

# Or start with a normalized NumericalCurve with exposure metadata.
settings = AdaptiveSearchConfig(beam_width=3, extra_searches=2)
result = search_adaptive(curve, settings=settings)
```

Use the same exposure and physical assumptions as the single-pass search.
For unsegmented photometry pass a `MultiSignalConfig` with an explicit
physical exposure as the second argument to `search_adaptive`. Both entry
points accept a `SignalSupportStrategy` and `MultiSignalStrategies`.
Pass the original search methods again for a custom continuation.

## How to interpret a result

- `baseline` retains the complete input search. Its selections are the
  prefix of `signals`. New proposals retain their blind period and epoch.
- `assessments` records the original path, including rejected groups.
  `legacy_rejections` separates rank, route, score, consistency, positive
  cycles and measurement availability. `recovery_rejections` describes
  failures of the secondary evidence screen. Both lists can have entries
  because these are separate ways to support a detection.
- `independent` records the event association screen. The final merge
  checks independence again against every signal already retained.
- `removal_eligible` requires Phase 15 support and independence. The
  remover and residual safeguards can still veto a proposed correction.
  `follow_up` preserves the existing eligibility assessment. Neither
  detection nor a large contrast is sufficient to promote a candidate.
- `branches` contains distinct residual proposals, parent link, target,
  actual mask width setting, checks, candidates and beam retention. Branch
  zero denotes the baseline. Repeated snapshots consume no search budget.
- `original` on each final signal is a fresh consistency check with the
  other selected windows excluded. Unsupported original selections
  remain visible. Inspect this field before interpreting depth or timing.

## Shallow evidence

The default refinement limit remains three. When the search ends without
a supported independent signal, the recovery pass can inspect stored
blind groups through rank five. Expanding the stored groups requires no
new fit. Additional searches refine through the expanded rank. No
observational input is modified.

The default recovery screen rejects tagged aliases and requires agreement
across three distinct detrending scales, duration-matched SNR of at least
5.5, local peak SDE of at least 4 and minimum leave-one-event-out SNR of
at least 6. Positive event support must reach 75%, effective event count
must reach 2.5 and no event may contribute more than 55%. These diagnostics
share the same photons. They are screens, never independent likelihoods.

To remeasure a proposed transit, exclude samples within two thirds of
each peer's duration on either side of the peer midpoint. Compare the
mean central flux with median shoulders at 1.5–3.5 half-durations.
Require two shoulder samples per event. Weight events equally.
Outside the central region, bin flux on the transit duration and use
adjacent bin differences to estimate scatter. The median absolute
difference is scaled by 1.4826 and the square root of 0.75 to approximate
the scatter of a central bin minus a baseline averaged from two bins.
This retains within-bin correlations and skips nonadjacent pairs.

Require at least three events, eight adjacent differences, two thirds
positive events, contrast of at least four and contrast of at least
2.4 after dropping the deepest event. The contrast uses square-root
event-count scaling. It is an empirical ranking diagnostic with no
posterior interpretation. Missing baseline support returns an unsupported
record with zero measurements. The check is conditional on event windows
and does not fit all planets simultaneously.

## Bounded alternatives

The default path can continue a budget-limited search up to five total
signals with two extra searches. Width one follows the strongest eligible
continuation. Wider beams also revisit the first accepted removal.
Width three considers configured, mask and box treatments. Candidates
for continuation are ordered by cumulative duration SNR and branches
share a hard budget. Diagnostic proposals are retained even if a residual
fails a guard. Passing candidates compete by original-curve contrast
after removing the deepest event, then by duration SNR, iteration and rank.

For a timed signal with residual RMS, adjust mask width to 1.1 durations
plus two empirical timing RMS values on each side, capped at the
configured mask width. This can retain more samples near overlaps.
The exposure-aware mask, box integration, uncertainty scaling, protected
windows and rollback checks are inherited from Phase 15. RMS is not a
calibrated timing interval. The original residual is never overwritten.

## Reproducing the comparison

```sh
make phase151 PHASE151_WORKERS=4
make phase151-report PHASE151_DIR=benchmarks/v15_1
make check
```

The first command writes the full offline experiment into
`benchmarks/cache/phase151`. The second verifies the ordered pinned
ledger and rebuilds the report. The [baseline digests](../benchmarks/v15_1/baseline.sha256)
cover the old search, prior plan, trials and report. The
[new plan](../benchmarks/v15_1/plan.json) fixes seeds, counts and gates.
The report checks original host identities, selected counts and
one-to-one matches against the saved Phase 15 results. Experiment
targets and injected timing references are available only to benchmark
code.

| Population | Replayed | Fresh |
| --- | ---: | ---: |
| Singles | 400 including 100 shallow | 400 shallow |
| Double systems | 300 | 200 |
| Triple systems | 200 | 200 |
| Four-planet systems | 0 | 100 |
| Noise controls | 500 | 500 |
| Real injections | 400 | 400 |
| Unmodified multi-planet systems | 10 | 10 |
| Additional quarter comparisons | 0 | 2 |
| Single-planet controls | 0 | 2 |
| Eclipsing binary controls | 10 | 0 |

The 1,820 replay and 1,814 fresh runs use width one. An additional
24 runs revisit the first 24 doubles with width three. Every comparison
starts with the same prepared first review for both algorithms.
The alternate search count excludes that shared pass. Cost is recorded
in complete search calls and calls per recovered reference. It omits
the cost of original-curve reassessment, so it cannot predict wall time.

Fresh doubles and triples use new, disjoint indices in the original
simulation design. Fresh shallow singles, four-planet systems and noise
controls span 24 days with 10- or 30-minute sampling, optional gaps,
sinusoidal variability and white or correlated noise. The independent
strip integrator multiplies the component transits. The correlated cases
use a four-sample moving sum with coefficients 0.5, preserving marginal
variance. Four-planet systems alternate near-resonant and overlapping
pairs. Their reference multiplicity exceeds the baseline pass budget.

[Additional MAST observations](../tests/fixtures/README.md#phase-151-independent-and-multi-quarter-observations)
supply 40 new injections on each of ten independent stars. Half of each
star's injections are grazing. The sample contains eight Kepler and two
TESS hosts. All ten also have unmodified archive runs. The two
multi-quarter comparisons reuse earlier systems and test the effect of
additional data separately from the independent sample.

### Interpretation

Use the original one-to-one period and epoch tolerances. Complete recovery
requires every reference to match. Partial recovery counts trials with
some but not all references. Slot indices are zero based and follow the
injection order. When more than one group matches a missed reference,
attribute it to the best independent detection, then favor original
support and higher duration SNR. Rejection reasons can overlap. An
unmatched real candidate can correspond to a native transit. Only
fully labeled fresh synthetic populations, including noise controls,
enter the purity and duplicate gates.

The gates use **fresh cohorts**. The secondary gates use shallow second
signals in fresh pairs and triples. The attenuation gate evaluates
the original first accepted removal on retained cadences. Alternate
masking measurements are reported separately and cannot improve this
gate retroactively. In the beam comparison, outcomes are conditional on
the proposal passing the residual guards. Results from different modes
may cover different subsets. Descriptive Wilson intervals do not account
for shared hosts or multiple signals on one curve. A zero follow-up
rate in a finite sample does not establish zero false-alarm probability.

## Recovery results

The [paired ledger](../benchmarks/v15_1/trials.jsonl) and
[readiness report](../benchmarks/v15_1/report.json) separate old examples
from independent trials. Each count below requires the reference period
and epoch. For multiple systems it requires every injected signal,
except in the rows explicitly measuring secondaries.

| Population | Phase 15 | Phase 15.1 | Target |
| --- | ---: | ---: | ---: |
| Fresh shallow singles | 274/400 | 380/400 | 93% |
| Fresh doubles | 160/200 | 192/200 | 90% |
| Fresh triples | 109/200 | 166/200 | 80% |
| Fresh four-planet systems | 0/100 | 70/100 | Exploratory |
| Fresh shallow secondaries under correlated noise | 10/66 | 52/66 | 70% |
| Replayed shallow singles | 56/100 | 87/100 | Reference |
| Replayed doubles | 238/300 | 286/300 | Reference |
| Replayed triples | 108/200 | 157/200 | Reference |
| Replayed shallow secondaries under correlated noise | 16/83 | 66/83 | Reference |

The fresh shallow secondary rate was 111/133 across noise types.
Complete recovery reached 176/200 under correlated noise and 182/200
under white noise in fresh pairs and triples. Near-resonant systems
reached 65/80 and deliberately overlapping systems reached 69/80.
The four-planet comparison includes a change in allowed search depth.
The original three-pass budget precluded complete recovery there.

Of 1,716 selected signals across the fresh synthetic and noise samples,
1,697 matched injections. No duplicate matches were recorded. Four of
500 fresh noise-only searches returned a candidate, as did four of 500
replayed controls. None reached follow-up. The extra review burden
matters even when the follow-up gate passes.

The original first removal attenuated the secondary by over 5% in
75 of 399 measurable fresh cases (18.8%). This misses the 10% limit.
A recovered period and epoch do not guarantee an accurate residual
depth. Keep the original-curve evidence and conditional error model
visible to reviewers.

### Archive results and limits

| Reference set | Phase 15 | Phase 15.1 |
| --- | ---: | ---: |
| Held-out injections | 293/400 | 332/400 |
| Held-out grazing | 93/200 | 132/200 |
| Held-out central | 200/200 | 200/200 |
| Held-out Kepler | 234/320 | 272/320 |
| Held-out TESS | 59/80 | 60/80 |
| Replayed injections | 327/400 | 333/400 |
| Original catalog systems, signals | 7/39 | 13/39 |
| New catalog systems, signals | 13/25 | 17/25 |
| Two quarters, signals | 3/8 | 7/8 |

All 39 net new holdout matches were grazing injections. Overall recovery
of 83% and grazing recovery of 66% fell below the 85% and 70% targets.
Only 219/400 injections qualified for follow-up. The search also added
264 selections unmatched to the injected signal. These stars contain
other transits. The injection experiment cannot determine how many of
those additions are astrophysical. Compare the unmodified observations
before interpreting the review load. The TESS subset has only two hosts.

Four of ten fresh catalog systems and one of two multi-quarter systems
were completely recovered. None of the ten original single-quarter
systems was complete. Both single-planet controls retained the known
signal. These small samples are too limited for population
estimates.

The optional beam and default recovery each completed 23 of 24 paired
doubles. Wider exploration cost 48 additional residual searches with
no additional complete systems in that sample. The alternate box lost
over 5% of depth in 2/24 cases and the alternate mask in 4/24.
Nine of the alternate masks lost central samples. Keep width one as the
default. All original selections were preserved and the audit found no
duplicate truth matches in the fresh synthetic set or accepted removals
without the required cycle and measurement support.

**Readiness** remains limited to human inspection. Real injection
recovery, grazing recovery and attenuation remain below the intended
standard. Automatic release is disabled. Phase 16 is deferred.
