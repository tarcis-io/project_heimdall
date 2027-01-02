# Phase 14.1 · Reliability-aware candidate review

Use this opt-in policy to order **human inspection within one search**.
A strong periodic signal can warrant inspection even when its geometry
or depth is poorly measured. Follow-up is a request to investigate.
It conveys no calibrated probability, classification or confirmation.

## Using the policies

```python
from heimdall.core import PriorityPolicy
from heimdall.engine import (
    ConservativePriorityPolicy,
    LegacyPriorityPolicy,
    review_candidates,
    review_priorities,
)

# profiles and extra come from the same normalized observation.
result = review_candidates(profiles, PriorityPolicy(), adaptive=extra)
for item in result.candidates:
    print(item.original.evidence.rank, item.decision.route, item.decision.score)
    print(item.decision.reason, item.decision.contributions)
    print(item.evidence.parameters, item.evidence.alternatives)
    for flag in item.evidence.flags:
        print(flag.dimension, flag.severity, flag.reason)

legacy = review_priorities(result.baseline, LegacyPriorityPolicy())
strict = review_priorities(result.baseline, ConservativePriorityPolicy())
```

The same partial batches and optional adaptive slots accepted by
[Phase 14](priority.md) are supported. A handoff alone lacks vetted
events and therefore produces abstentions. A caller with a prior
`CandidatePriorities` result can reuse it directly with `review_priorities`.
The original `prioritize_candidates` API and version 14.0 behavior remain
unchanged. The new entry points default to `ReliabilityAwarePolicy`.

Each result retains the baseline, the strategy and an ordered tuple.
Each row keeps the original assessment, including the blind group,
all measurements and stage-specific failure history. Use
`item.evidence.parameters` to see the preferred refined or fallback
blind parameters. Ranks in `alternatives` refer to the original search.

To add a strategy, implement `ReviewStrategy` with a stable `name` and
`decide(row, evidence, policy)` returning a `ReviewDecision`. Use a
frozen strategy with deterministic behavior. Custom implementations
own their scoring and eligibility rules. Keep scores finite, ensure
contributions sum to the score and return an empty tuple and no score
when abstaining. The engine sorts scores descending with blind rank as
the tie breaker and retains abstentions at the end.

## Evidence and routing

| Dimension | Rule |
| --- | --- |
| Signal | Use the association's blind score once, capped at 20. Missing, nonfinite or nonpositive strength blocks scoring. |
| Support | Count distinct vetted cycles. Require two events and usable vetting. Dense scoring requires at least three blind and vetted cycles, or the higher configured minimum. |
| Consistency | Require positive dips in at least two thirds of vetted cycles, with at least two positives. For two cycles, compare depths within the larger of 30% of the larger depth and three times the larger formal error. |
| Coverage | Keep predicted windows and covered non-dips separate. Missing bilateral support leaves coverage unknown. |
| Refinement | Keep the original peak whenever refinement cannot supply reliable preferred parameters. Repeated detections can still receive a review score. |
| Geometry | Flag possible or fitted grazing geometry. Preserve the underlying impact and radius constraints without converting them to detection confidence. |
| Vetting | Odd-even depth, secondary, inverted and competing-period review findings are major. Other vetting warnings are cautions. |
| Timing, depth and profile | Preserve Phase 14 compatibility screens. Conflicts are major. Concerns are cautions. Experimental or missing measurements carry no additional signal credit. |

The default policy subtracts a single three-point discount for major
issues or competing harmonics in dense cases. Repeated flags cannot
accumulate discounts. Information and caution flags carry no point
penalty. Configure the cap, discount, minimum score, minimum event count
and comparison tolerances through `PriorityPolicy`. The eight-point
threshold is specific to the tested duration-based ranking.

- **Sparse review** requires exactly two blind and two vetted cycles,
  consistent dips, no covered non-dips in the primary period test and
  a blind score of at least eight. Missing coverage, disagreement or
  weak strength leads to abstention. The dedicated `SparseEventPolicy`
  can also be used alone. Competing periods and major flags remain
  visible. Neither event establishes the number of unobserved cycles.
- **Alias review** applies to dense candidates tagged as harmonics or
  having an earlier vetted half/double-period alternative. Compare
  periods within 1% and epochs modulo the shorter period within the
  larger box width. Report both ranks. A lower-ranked alternative can
  still be inspected even when the primary has limited refinement.
- **Scientific review** retains scored candidates with major concerns,
  weak scores or incomplete physical support. Refined and blind scores
  never become separate votes.
- **Follow-up** requires sufficient score, a physical prediction, a
  finite positive primary deficit and no major concerns or subordinate
  harmonic flag. Blind-parameter fallback and grazing cases require at
  least four positive cycles or the higher configured minimum. The
  conservative strategy additionally sends remaining cautions to review.
- **Abstention** preserves unsupported rows and explains the missing
  evidence. Candidates outside the diagnostic budget have no vetted
  cycles and contribute to the overall abstention fraction.

## Validation design

Run `make phase141` for the full offline audit. Set `PHASE141_WORKERS`
to control parallelism. Results go to `benchmarks/cache/phase141`.
Use `make phase141-report` to verify the Phase 14 checksums and regenerate
the summary from the ordered ledger. The pinned [plan](../benchmarks/v14_1/plan.json),
[ledger](../benchmarks/v14_1/trials.jsonl) and
[report](../benchmarks/v14_1/report.json) are separate from the cache.

The development cohort replays the original 70 searches and adds
TIC 309658221 and EBLM J0247–51. A first development pass exposed a
remaining blanket veto on fallback parameters. The final rule requires
four repeatable positive events in fallback or grazing cases. The
800 evaluation searches use separate seeds. No held-out labels enter
the policy. These tests evaluate the policy on a bounded range of
signals and do not establish population-wide completeness.

- Each synthetic signal class contains 100 trials. Periods range from
  2.5 to 3.5 days. Dense series span 18 days and sparse series span
  two periods. Cadences are 10 and 30 minutes with 90% exposure.
  Subsets include a gap and four-sample correlated noise.
- There are 300 noise-only searches. The null follow-up rate counts
  searches with any follow-up, even at lower rank.
- Another 100 injections use the normalized Kepler 16 Cyg A and TESS
  π Mensae light curves. Half have grazing geometry. The stars are
  reused across injections and development. This tests new injections
  on real noise, with limited independence across trials.
- New searches inspect up to three groups. Original development runs
  retain their Phase 14 budgets. Blind, legacy and updated ranks use
  the same search in each comparison.
- Match within 1% in period and half a true duration in wrapped epoch.
  Top-one, top-three and mean reciprocal rank count unscored matches
  as misses for scored methods. Follow-up and sparse recovery count a
  matching candidate anywhere in the respective queue. Assess losses
  of correct blind leaders separately, including harmonic replacements.
  An alias loss needs a recorded major risk or abstention explanation.
- Report descriptive 95% Wilson intervals for proportions. Gates use
  point estimates. The small, reused binary cohort and shared stars
  constrain interpretation. Automatic release stays disabled.

## Phase 14.1 results

The 72 development and 800 evaluation searches retained 16,934 groups.
The new policy scored 2,067 and abstained on 14,867 (87.8%), including
groups outside the diagnostic budget. On the original 24 dense cases,
first-place recovery increased from 22 to 24 and 10 reached follow-up.
All four original sparse signals went to sparse review. All four
development binaries stayed out of follow-up, with AI Phe abstaining
at blind rank one. Neither unmodified control reached follow-up.

### Evaluation on new seeds

All counts below refer to matches against injected truth. The correlated
row is a subset of the dense simulations. MRR is the mean reciprocal
rank with zero for a miss.

| Cohort | Searches | Blind first | Legacy first | New first | New top three | New MRR | New follow-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Resolved | 100 | 100 | 100 | 100 | 100 | 1.000 | 64 |
| Shallow | 100 | 95 | 96 | 93 | 98 | 0.955 | 46 |
| Grazing | 100 | 100 | 83 | 100 | 100 | 1.000 | 7 |
| Dense total | 300 | 295 | 279 | 293 | 298 | 0.985 | 117 |
| Correlated dense | 150 | 146 | 137 | 145 | 148 | 0.977 | 37 |
| Sparse | 100 | 99 | 0 | 99 | 100 | 0.995 | 0 |
| Real-data injections | 100 | 87 | 87 | 87 | 87 | 0.870 | 41 |

Three correct shallow blind leaders were displaced after vetting
concerns. None of their replacements was marked as a half/double alias.
The updated policy improved overall first-place recovery relative to
Phase 14 but still trailed blind order by two dense matches. Keep the
blind rank visible when inspecting a candidate.

All 100 sparse injections had a matching hypothesis in sparse review.
In 48 searches the queue also contained an unmatched hypothesis.
Two dips leave genuine period ambiguity. Inspect the competing periods
before scheduling any new observation.

### Readiness

**Ten of twelve gates passed. Keep manual review.** Two limitations
prevent broader use.

1. Correct dense follow-up increased from 8/300 to 117/300 (39.0%,
   95% Wilson interval 33.6–44.6%), below the 50% target. The largest
   gap was grazing recovery at the follow-up stage. Only seven of
   100 correctly ranked grazing signals reached that queue.
2. The real-data first-place rate was 87/100 (95% interval 79.0–92.2%),
   below 90%. All 50 π Mensae injections and 37 of 50 on 16 Cyg A
   matched. All 13 misses were grazing injections on 16 Cyg A with
   no blind group satisfying the period and epoch match. They were
   already absent under this joint criterion before prioritization.

A separate diagnostic replay of these 13 misses found one blind group
per search within 1% in period. Its wrapped epoch offset was about
0.52–0.87 true durations, outside the 0.5-duration limit. The blind
leader was near twice the true period in six cases. These observations
locate the failed criterion without identifying a physical cause. Keep
the original joint acceptance test unchanged.

Reproduce the diagnostic from the repository root with the following
Python fragment. Each printed offset is in units of the injected
duration. The last column gives the leading period ratio.

```python
import json
from math import remainder

from benchmarks.review_trials import PIN, population

for case in map(json.loads, (PIN / "trials.jsonl").read_text().splitlines()):
    if case["kind"] != "injection" or case["matches"]:
        continue
    _, _, profiles, truth = population("injection", case["index"])
    period, epoch, hours = truth
    search = profiles.source.source.vetting.refinement.handoff.search
    boxes = [group.members[0].peak.candidate for group in search.groups]
    offsets = [
        abs(remainder(box.epoch_bjd_tdb - epoch, period)) * 24 / hours
        for box in boxes
        if abs(box.period_days / period - 1) <= 0.01
    ]
    print(case["index"], offsets, boxes[0].period_days / period)
```

Of 300 simulated nulls, 280 received at least one review score and
none reached follow-up (95% upper Wilson bound 1.26%). Two shallow
searches and five real-data injection searches sent at least one
unmatched period to follow-up. Unmatched periods in real data can
include pre-existing variability. The counts are available by comparing
the ledger's `follow` and `matches` rank lists. A low null rate alone
cannot establish purity in the presence of competing signals.

The four binary examples belong to development and give weak evidence
for generalization. Keep the original products and thresholds available
for future independent comparisons. See [Phase 14.2](eligibility.md) for independent eligibility checks.
