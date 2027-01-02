# Phase 14 · Candidate review and prioritization

Use this stage to decide which evidence to inspect first **within a single
search**. No output confirms a planet, rejects a signal or estimates a
false-alarm probability. Keep the original search and its thresholds for
detection decisions.

## Usage

```python
from heimdall.core import PriorityPolicy
from heimdall.engine import adaptive_profile, prioritize_candidates

# profiles comes from profile_candidates on the original normalized curve.
extra = tuple(adaptive_profile(curve, p) for p in profiles.candidates)
review = prioritize_candidates(profiles, PriorityPolicy(), adaptive=extra)
for row in review.candidates:
    print(row.evidence.rank, row.queue, row.score, row.contributions)
    for note in row.notes:
        print(note.family, note.state, note.reason)
```

A `CandidateHandoff`, `RefinementResult` or `VettingResult` can be passed
directly for a partial review. Pass `CandidateProfiles` to include physical
assessments, optional inference, characterization and optional ephemerides.
Omit `adaptive` or supply one slot per profile, using `None` for skipped
measurements. Keep objects from the same in-memory pipeline run. The
engine checks identity and ordered links, including the preferred box used
for physical modeling. Missing results are allowed. Mismatched parents,
duplicate associations and inconsistent batch sizes raise `InvalidInput`.

The result retains the source batch, policy and version. Each row links to
its original association by one-based search rank, including groups outside
the handoff budget. Results preserve upstream fit warnings, posterior
attempts, event exclusions, algorithm settings and uncertainty intervals
through those references. An empty search returns an empty tuple.

## Interpreting evidence

| Measurement | Comparison rule |
| --- | --- |
| Blind and refined box depths | Fractional deficits converted to ppm. Prefer the combined refinement error when present. The final attempt is diagnostic even if the preferred box falls back to the blind peak. |
| Physical fit | Preserve the orbital period, BJD TDB epoch, contact duration, radius ratio and impact parameter. Compare fitted grazing geometry with the resolution diagnosis. Radius ratio squared is never substituted for measured depth. |
| Bayesian inference | Record disabled, failed or experimental status. Preserve available grazing mass as a sampling diagnostic. It adds no score. |
| Timing | Predict cycle zero from the linear ephemeris, including epoch-period covariance. Screen for instability, ambiguous alignment and diverging centers at the requested cycles. |
| Reference and refined folds | Compare event means for the central half-duration with their event standard errors. The original fold remains primary. |
| Adaptive depth | Compare to the reference only for center sampling and arithmetic event means. Exposure overlap and robust weighting change the target. Compare adaptive refolding within its own method. Student intervals and the standard error apply only to arithmetic means. |

The [Phase 13.1 benchmark](../benchmarks/v13_1/report.json) is pinned
by [checksums](../benchmarks/v14/baseline.sha256). Its nominal 95% event
and block bootstrap intervals covered 325 and 281 of 384 evaluation
cases respectively. Overlap weighting changes which exposures contribute
in real light curves. Keep those measurements separate. No empirical
error correction, interval certification or extra detection credit is
introduced here.

Default consistency screens flag period changes over 1%, distinguishing
half and double periods, epochs displaced by more than half a duration
modulo the reference period, and duration changes over 50%. Box width
and contact duration have different meanings, so this last comparison
only raises a review concern. For compatible depths the tolerance is the
largest of 100 ppm, 30% of the reference depth and three times the
larger available error. Individual center shifts must exceed both half
a duration and three times the larger available timing error. These
are configurable inspection thresholds. Shared samples and uncalibrated
errors preclude an independent significance interpretation.

## Ordering and abstention

1. Abstain without a score if the blind score is absent, nonfinite or
   nonpositive, fewer than three blind events or distinct vetted cycles
   are available, vetting lacks a usable diagnostic, or refinement is
   unsupported or indeterminate. Missing evidence is recorded separately
   from a measured concern.
2. Cap the original association score at 20. Deduct three points once
   for any number of concerns or conflicts, including harmonic flags.
   The same photons inform multiple stages. Repeated diagnostics cannot
   accumulate penalties or boost the signal. Contributions sum to the
   displayed score. Sort scored rows descending, then abstentions,
   preserving blind order for ties.
3. Follow-up requires at least eight points, reliable refinement, a
   physical prediction, a finite positive primary deficit and no concerns or
   conflicts. Other scored candidates go to review. Both queues require
   human inspection. Uncertainty alone supplies no positive evidence.
   These defaults were exercised with the duration-based blind ranking.
   Reassess the thresholds if changing the ranking statistic.

## Reproducible audit

Run `make phase14` with the checked-in FITS fixtures. The command writes
to `benchmarks/cache/phase14`. Use `make phase14-report` to rebuild the
summary from that ledger. The pinned [plan](../benchmarks/v14/plan.json),
[trials](../benchmarks/v14/trials.jsonl) and [report](../benchmarks/v14/report.json)
are separate from generated output.

The audit reuses prior simulation designs and archive products. Synthetic
searches use a 2,001-point blind grid and the archive uses the catalog
search. Inspect up to two groups per search, one for the existing blind
archive injection and control pipeline. The simulation generator's
seed box and conditional fit are excluded from ranking. Match truth
after ordering within 1% in period and half a true duration in wrapped
epoch. The scored first-place metric counts abstentions as misses.

| Population | Blind first matches | Scored first matches |
| --- | ---: | ---: |
| Resolved | 8/8 | 8/8 |
| Shallow | 8/8 | 8/8 |
| Grazing | 8/8 | 6/8 |
| Correlated noise subset of the above | 12/12 | 11/12 |
| Sparse | 4/4 | 0/4 |
| Injections into Kepler and TESS products | 6/6 | 6/6 |

All 70 searches retained every group. Of 1,579 groups, 108 received
review scores and 1,471 abstained, including those outside the diagnostic
budget. Four searches placed a harmonic first. Both eclipsing-binary
products had vetting flags and neither reached follow-up. AI Phe's
leading period is not a recovery of its binary orbit. The two unmodified
archive controls are separate from simulated nulls.

The four plan thresholds passed, including at least 75% scored first-place
recovery on dense simulations. **Automatic use remains disabled.** Twenty
of 24 noise-only searches produced scored candidates. Zero reached
follow-up, but so did zero injected planets. This sample cannot establish
a useful false-alarm rate. The ordering lost two dense grazing matches and
all four sparse matches relative to blind rank. Preserve blind rank in
manual review and treat this as a diagnostic audit with reused fixtures.
See [Phase 14.1](review.md) for the paired review policy.
