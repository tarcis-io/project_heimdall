# Phase 14.2 · Follow-up eligibility and timing recovery

A candidate's position, eligibility for human follow-up and ability to
predict a future transit answer different questions. The new entry points
preserve the [original review](review.md), including failed fits, cautions,
scores and alternatives. No procedure confirms a planet or sends work to
an external system.

## API

```python
from heimdall.core import EligibilityConfig, RecoveryConfig, TimingReference
from heimdall.engine import (
    FollowUpPolicy,
    assess_follow_up,
    recover_timing,
    review_candidates,
    timing_alignment,
)

# Use the same normalized, pre-detrending snapshot throughout.
review = review_candidates(profiles, adaptive=extra)
checks = assess_follow_up(review, FollowUpPolicy(EligibilityConfig()))
for check in checks.candidates:
    print(check.source.original.evidence.rank, check.state, check.selected)
    print(check.measurements, check.blockers, check.cautions)

# Optional, for an individual reviewed candidate.
row = review.candidates[0]
trial = recover_timing(curve, row, RecoveryConfig())
for fit in (trial.primary, *trial.harmonics):
    print(fit.ratio, fit.state, fit.candidate, fit.diagnostics)

# Validation only, when independent truth and covered cycles are known.
ref = TimingReference(period_days, epoch_bjd_tdb, duration_hours)
blind = row.original.evidence.group.members[0].peak.candidate
print(timing_alignment(blind, ref, covered_cycles))
if trial.primary.candidate is not None:
    print(timing_alignment(trial.primary.candidate, ref, covered_cycles))
```

The caller must supply the original curve associated with the review.
Timing rejects a detrended snapshot. The strategy protocols allow a
different eligibility policy or local timing estimator. Retain stable
method names, the original evidence and the reason for every exclusion.

## Follow-up rules

The engine records availability and support for all four pathways. It
selects the first supported one. A selected path identifies evidence,
**not permission to follow up**. Read the final state and blockers.

| Path in preference order | Evidence required |
| --- | --- |
| Center-sampled mean | Finite positive primary depth and a physical prediction |
| Exposure overlap | Positive overlap estimate, at least four distinct usable positive events covering at least 40% of the central interval each, at least 3.5 effective events and repeated event support |
| Integrated model | Converged fit, multiple integration samples, four fitted events, residual RMS no larger than the comparison box RMS and repeated event support |
| Event depths | At least four distinct events with a positive depth at least three times its formal error and support in at least two thirds of the vetted events |

`EligibilityConfig` controls the fallback count, minimum exposure coverage
and event error multiple. The four-event minimum can be increased. The
effective count threshold is half an event below the configured count.
These are heuristic support screens. Formal errors, bootstrap intervals
and physical parameter uncertainties remain uncalibrated. The integrated
model path compares residuals on the fitted samples. It does not infer
an observed depth from the radius ratio.

Keep the review score and its original minimum. Preserve abstention,
sparse and alias restrictions. At least three positive cycles are
required, increasing to four for grazing geometry or blind parameter
fallback, subject to the original policy minimum. A missing center
measurement is a caution. A measured nonpositive primary deficit,
nonpositive overlap measurement, insufficient repeatability or a major
vetting concern still blocks promotion. An optional fit cannot erase
an odd-even, secondary, inverted or competing-period warning.

Box means change with their sample windows. A box-depth discrepancy
across a width change larger than 25% remains visible as a caution.
Other major conflicts remain blockers. This rule recognizes a change
of measurement definition without undoing the existing score discount.
Different exposure and aggregation definitions stay separate. Repeated
warnings are deduplicated and no downstream evidence adds score.

## Local timing experiment

`LocalTimingFit` starts at the original blind epoch and width. It
independently evaluates the reported period, half the period and twice
the period. It never chooses a harmonic from truth or changes the
source period. Period hypotheses with overlapping six-width windows,
missing errors or excessive cycle counts abstain.

1. Form a local window extending three box widths on each side of the
   predicted event. Exclude segment crossings. Require two samples per
   shoulder beyond 1.6 widths and two near the center within 1.5 widths.
2. Interpolate a continuum between shoulder medians. Integrate a
   triangular deficit over each exposure, using the fit override or
   native segment exposure. Profile the amplitude over 81 offsets
   spanning one width on either side. Boundary optima and template
   signal-to-noise below four are excluded.
3. Fit accepted centers jointly in period and epoch using the existing
   [robust regression](ephemeris.md). Require at least four events and
   at least half the predicted cycles by default. Store the weighted
   pivot, covariance in seconds squared, per-event residuals, exclusion
   reasons and formal errors. The error scale is the larger of one
   grid step and the width divided by the fitted signal-to-noise.
4. Withhold a candidate when the period shift exceeds 1%, cycle-zero
   epoch motion exceeds one width or residual RMS exceeds 0.3 widths.
   Unstable fits retain diagnostics. A supported result keeps the
   original depth and exposes an **uncalibrated** timing alternative.
   It is a local template approximation with no automatic adoption.

## Alignment and benchmark definitions

`timing_alignment` uses BJD TDB, periods in days, durations in hours and
a strictly increasing tuple of covered integer cycles. The original
epoch error wraps at the true period. The midpoint uses the reference
cycle nearest the middle of the covered span. Fix the cycle assignment
there, then propagate the signed period error across all covered
cycles. Report signed period error in seconds and signed epoch error,
accumulated drift, RMS, maximum absolute offset and future displacement
in units of true duration. The default horizon is ten cycles past the
last covered event. Half/double-period hypotheses within 1% are flagged.
Their residuals cannot be interpreted as a one-to-one transit sequence.

The [plan](../benchmarks/v14_2/plan.json) and
[Phase 14.1 checksums](../benchmarks/v14_2/baseline.sha256) fix the
baseline. Run `make phase142` with the checked-in observation products.
Set `PHASE142_WORKERS` to control the process count. Results go to
`benchmarks/cache/phase142`. Use `make phase142-report` to validate the
ordered ledger and rebuild the summary. Routine tests replay a small
fixture subset and verify the pinned report.

- Replay the 100 prior injections on 16 Cyg A and π Mensae separately.
  The new 400 real-data injections use ten Kepler and ten TESS stars,
  with ten resolved and ten grazing cases per star. Neither replay
  target occurs in the new injection set. Several new injection hosts
  were previously used for archive checks. The split is specific to
  this injection experiment. The 20 unmodified hosts are controls,
  not certified noise-only observations.
- The [product manifest](../benchmarks/v14_2/products.json) records
  targets, canonical MAST URLs and digests. Ten additional observations
  serve as binary controls, including five entries from the
  [Kepler Eclipsing Binary Catalog](https://keplerebs.villanova.edu/?page=20).
  An eclipsing binary can contain a genuine periodic photometric signal.
- Fresh synthetic curves include 100 resolved, 100 shallow, 200 grazing,
  100 two-event and 500 null trials. Half the grazing curves use
  30-minute sampling. The generator varies cadence, gaps and correlated
  noise as in Phase 14.1. A 5,000-index offset separates synthetic
  repeats from their former classes. Resolved synthetic cases share
  period and epoch random draws with the old injection replay, so the
  two cohorts should not be pooled as independent replications.
- Inject after normalization. Exposure-averaged strip integration
  generates truth. The blind search receives no ephemeris, and truth
  enters scoring only after eligibility and timing. Inspect up to three
  ranked groups. Report original top-one, top-three and reciprocal
  rank using 1% period agreement and wrapped epoch error strictly below
  half a true duration. The independent eligibility step keeps Phase
  14.1 ranks, so both share the same ranking metrics.
- The optional timing comparison keeps those ranks and uses only the
  primary hypothesis when it converges, retaining the original
  ephemeris otherwise. A covered cycle has a sample center within the
  true transit. Midpoint and RMS gates use all dense trials, counting
  missing leaders and harmonics as misses. The regression ceiling
  applies to losses of original first-place matches across dense and
  independent real-data trials.
- Follow-up completeness requires an original truth match anywhere in
  the follow-up set. Unmatched follow-up counts searches with any
  other followed period. These can include real pre-existing signals.
  Binary safety and null alarms are assessed per search. Rates carry
  descriptive 95% Wilson intervals. Repeated injections share stellar
  noise and cannot provide independent star-level confidence bounds.

## Phase 14.2 results

The [1,530-search ledger](../benchmarks/v14_2/trials.jsonl) and
[readiness report](../benchmarks/v14_2/report.json) retain all 27,859
groups. The original review abstained on 23,987, including groups
outside the inspection budget. Fifteen of seventeen gates passed.
**Use for human inspection only.** Both original first-place misses
and unmatched follow-up matter when evaluating this policy.

| Cohort | Searches | Blind first | Phase 14 first | Phase 14.1 and 14.2 first | Optional timing first | Prior follow-up | New follow-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Resolved | 100 | 100 | 100 | 100 | 100 | 68 | 68 |
| Shallow | 100 | 95 | 95 | 92 | 92 | 52 | 52 |
| Grazing | 200 | 199 | 159 | 199 | 200 | 20 | 165 |
| Dense total | 400 | 394 | 354 | 391 | 392 | 140 | 285 |
| Long-cadence grazing subset | 100 | 99 | 59 | 99 | 100 | 7 | 97 |
| Correlated dense subset | 200 | 194 | 174 | 192 | 193 | 41 | 105 |
| Sparse | 100 | 99 | 0 | 99 | 99 | 0 | 0 |
| Prior injection replay | 100 | 87 | 87 | 87 | 94 | 41 | 55 |
| Independent hosts | 400 | 134 | 135 | 138 | 140 | 146 | 154 |

The dense population is half grazing. Use the paired baseline of
140/400 on the same cases when interpreting the gain to 285/400.
All 100 sparse matches reached the separate sparse review route.
The dense follow-up set included 92 overlap selections and 196 center
selections, counting individual candidates. The model and event-only
fallbacks were exercised in unit tests. They did not supply additional
dense follow-ups in this population.

The optional primary timing experiment increased first-place replay
recovery by seven, preserving the original acceptance tolerance.
For dense leaders the median absolute future error fell from about
0.25 to 0.078 durations. The number meeting the observed RMS threshold
decreased from 392 to 391. There were no losses of previously correct
first-place matches on the combined dense and independent-host searches.
Timing residuals on the wrong period can be many cycles long. Do not
interpret them as the timing precision of a recovered orbit.

### Remaining limitations

- **Shallow first-place recovery** reached 92/100 against a target of
  93/100. Four additional correct signals occurred within the first
  three. Eligibility does not undo ranking losses.
- **Independent-host first-place recovery** was 138/400 against a
  target of 90%. Only 193/400 reached the top three. 184 searches had
  no matching group and 23 had a match outside the three-group budget.
  The two-star replay and the broader host sample test different
  populations. Their percentages are not interchangeable.
- No simulated null (0/500) or binary control (0/10) reached ordinary
  follow-up. The 95% upper Wilson bounds are 0.76% and 27.8%
  respectively. Eight of 20 unmodified hosts did reach follow-up.
  A known planet on a host can be a legitimate target in its own right.

An exploratory [control comparison](../benchmarks/v14_2/overlap.json)
found an unmatched follow-up in 154 independent-host searches.
In 150 of these, at least one unmatched period and epoch also appeared
among the original star's top three blind groups. Similarly, 255 of
266 incorrect blind leaders coincided with a group from the unmodified
star. The comparison allows 1% in period and half the larger box width
in wrapped epoch. Coincidence does not establish the signal's origin.
This diagnostic was added after inspecting the results and is excluded
from the acceptance gates. Run `make phase142-overlap` after
`make phase142` to reproduce it.

[Phase 15](multisignal.md) adds opt-in iterative search on residual photometry.
