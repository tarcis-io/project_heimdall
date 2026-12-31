# Phase 7.2 · Detection limits and candidate handoff

This phase records where blind searches lose injected signals, evaluates
search maxima on independent noise-only controls and preserves alternatives
for later inspection. The [Phase 7 detector](detection.md) and [Phase 7.1
ranking defaults](ranking.md) remain unchanged. The experiment uses a
larger peak budget and opt-in duration scoring.

## Handoff contract

Start with an existing detrending evaluation. Keep that evaluation so later
work can access the original normalized curve, masks, segment boundaries
and noise reports. Scale indices refer to its ordered configurations.

```python
from heimdall.core import (
    BLSConfig,
    CandidateBudget,
    CandidateHandoff,
    RankingConfig,
    Statistic,
)
from heimdall.engine import BLSDetector, rank_scales

detector = BLSDetector(BLSConfig(max_peaks=20))
ranking = RankingConfig(Statistic.DURATION, event_weight=0.25, consensus_bonus=0.20)
search = rank_scales(evaluation, detector, ranking)
handoff = CandidateHandoff(search, CandidateBudget(retained=15, selected=5))
for group in handoff.selected:
    representative = group.members[0]
    print(representative.peak.candidate, group.harmonic_of_primary)
```

This usage example has its own grid. It does not inherit any benchmark
threshold. Per-scale peak retention occurs before association. The handoff
retains the first 15 scored groups by default and selects up to five in
rank order. Each group keeps its full membership, scores, original and fitted
peaks, event evidence and harmonic label relative to the leading group.
Harmonics may occupy several slots. Unscored alternatives and all input
searches remain accessible via `handoff.search`.

Selection is independent of statistical acceptance. The existing pipeline
continues to return at most one BLS candidate per search. A diagnostic
hypothesis is a proposed period, BJD TDB center, duration and fractional
depth. It carries no confirmation or authorization to remove an event.
No candidate masking, baseline reconstruction, refitting or subtraction
takes place in this phase.

## Reproduction

Run the full offline experiment separately from CI. The first command
generates two JSONL files under `benchmarks/cache/readiness` and summarizes
them. Rerunning the summary reuses the expensive trials. Use a separate
directory for each experiment to preserve previous results.

```sh
make readiness READINESS_WORKERS=4
make readiness-summary ALPHA=0.01
make -s handoff-archive > /tmp/handoff.jsonl
```

The last command verifies MAST checksums and may download products.
For a quick execution check only, run a small experiment with a resolvable
probability level.

```sh
make readiness READINESS_DIR=/tmp/heimdall-smoke CALIBRATION_COUNT=4 VALIDATION_COUNT=2 INJECTION_COUNT=2 ALPHA=0.2
```

`make calibration` and `make detection-losses` generate the two inputs
separately. `PEAK_COUNT` controls per-scale extraction for both commands.
`RETAINED_GROUPS` and `SELECTED_GROUPS` set diagnostic budgets in the
injection run. A change to the search procedure requires fresh calibration.
The reported probability applies only to the single maximum over all
scales. It cannot be assigned to each selected group.

## Observability and loss attribution

The benchmark multiplies valid raw flux by an exposure-integrated periodic
box before preprocessing. An uninjected copy supplies the paired baseline.
Only the benchmark generates or reads truth. The engine returns a fitted
epoch for every trial period. Ignore epochs with zero power.

1. Count in-transit samples before and after quality filtering, and again
   after removing unsupported rows at each width. Count distinct observed
   cycles. For each cycle sum the fractional exposure inside the box, multiply
   by cadence and divide by transit duration. Cap at one before summing
   across cycles. This effective count measures sampling and differs from
   the positive-signal concentration measure in the event diagnostics.
2. Record recovered box area after normalization and after each detrending
   pass. Divide summed fractional flux loss against the paired curve by
   summed injected loss over the same supported in-transit samples.
   Missing coverage yields an unavailable estimate. Ratios can exceed one
   or be negative.
3. Estimate white-noise observability from the uncertainty-weighted norm
   of the injected profile after subtracting its weighted mean. Estimate
   duration-dependent observability from injected depth in ppm times the
   square root of effective events divided by the nearest aligned precision
   in the uninjected control. Use the two-day width for predeclared summary
   bins. These proxies describe expected difficulty, not detection scores.
4. Record nearest-grid power, best power satisfying both timing criteria,
   rank among all positive local maxima before suppression and rank among
   retained peaks at each width. The [original period and epoch tolerances](detection.md#reproduction)
   apply throughout. The search only records the winning box per period.
5. Track matching members, representatives, rank, retention and selection
   separately. Label the first failed check in the following table. The
   label identifies where evidence disappears, without attributing a
   physical cause to attenuation, noise or sampling.

| Outcome | Meaning |
|---|---|
| sampling | Too few sampled cycles at every width |
| periodogram | No winning box matched period and epoch |
| local_maximum | Matching grid point never formed a local maximum |
| peak_extraction | No matching peak survived eligibility, suppression and the per-scale budget |
| association | A matching member was lost when choosing representatives |
| unscored | A matching representative lacked the requested statistic |
| group_budget | Rank exceeded retained groups |
| selection_budget | Retained but outside the selected subset |
| ranking | Selected but outranked by another group |
| threshold | Correct primary failed empirical acceptance |
| recovered | Correct primary passed empirical acceptance |

## Calibration population

The experiment uses all retained timestamps from 16 Cyg A and pi Men.
Every search uses 3,001 logarithmic periods from 1 to 14 days, ten box
widths from 1 to 12 hours, two- and four-day biweight detrending, 20
peaks per scale and duration scoring with event weight 0.25 and consensus
bonus 0.20. Local peak refinement is disabled. The earlier pilot used
different noise and grid budgets, so its recovery rates are separate.

Each mission has 500 calibration and 250 held-out searches. Draw white
scatter from 100, 200 and 500 ppm and exponential correlated scatter from
50, 100 and 200 ppm with timescales of 1, 3, 6, 12 or 24 hours.
Half of each split uses these series directly. The other half resamples
contiguous blocks of synthetic flux with replacement. Blocks span about
12 hours, shortened to at most half the run on short segments. Flagged
or invalid cadences and gaps larger than 1.5 cadences split runs.
Timestamps, quality flags and uncertainties stay fixed. These block
controls test dependence in simulated flux on real sampling. They do
not reproduce every astrophysical or instrumental false positive.

Each mission's 120 paired trials cover 50, 100, 200, 500 and 1,000 ppm,
six period and density pairs, randomized orbital phases and impact
parameters. Seed ranges are disjoint across split and mission.
Completeness includes every injection. Report Wilson 95% intervals for
each marginal stratum and retain the per-injection classifications. The
intervals condition on the fitted threshold. Small strata are exploratory.

The versioned `CalibrationProfile` stores the mission, generator identifier,
canonical procedure, seeds and complete control maxima. The procedure
includes the source revision, normalization, detrending, noise settings,
detector and ranking configuration. Use `CalibrationProfile.from_json` to
load a profile. Pass the independently derived procedure, mission, generator
and test seed to `probability`. Never copy profile metadata onto a different
experiment. For score S, the empirical probability is (1 + number of
calibration maxima ≥ S) / 501. At 1% the score must strictly exceed the
fifth-largest calibration maximum. The smallest attainable value is 1/501.

## Independent archive check

Use the [v6 manifest](../benchmarks/v6/products.json) for the two targets
excluded from all previous splits. The Kepler Q2 and TESS sector 2 files
are pinned by SHA-256. The period, epoch, duration and depth are NASA
Exoplanet Archive composite parameters for
[Kepler-7 b](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-7%20b)
and [WASP-5 b](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-5%20b).
These targets are now part of the measured sample.

The [archive results](../benchmarks/v6/catalog.csv) use the Phase 7
8,001-period grid from 0.7 to 15 days and all five widths, with up to 20
peaks per scale. Catalog timing enters only after ranking. All ten
in-range references ranked first, including Kepler-7 b at 4.885936 days
and WASP-5 b at 1.628496 days. Kepler-10 c lies outside the grid.
16 Cyg A has no reference in the manifest. Its strongest group moved to
14.988512 days, with the previous 12.168890-day signal ranked third.
Treat both as unmatched triggers. This archive comparison measures ranks
and cannot validate false alarm probabilities from the two-width experiment.

## Phase 7.2 measurements

All 240 injections have a classified outcome. Search-level cutoffs and
held-out rates below use a nominal 1% probability. The rates apply to
these sampled noise mixtures. Both upper confidence limits exceed 1%.

| Sampling | Strict cutoff | Held-out triggers | Wilson 95% interval | Correct primary accepted | Correct representative selected in top five |
|---|---:|---:|---:|---:|---:|
| Kepler | 6.55474 | 2/250 (0.8%) | 0.22–2.87% | 53/120 | 65/120 |
| TESS | 9.42876 | 1/250 (0.4%) | 0.07–2.23% | 35/120 | 61/120 |

All three triggers came from direct correlated controls. None occurred
in the block-resampled subset. This sample cannot establish a difference
between generators. Apply the full precision values from the profiles.

| First failed check | Kepler | TESS |
|---|---:|---:|
| Sampling | 0 | 0 |
| Periodogram | 33 | 23 |
| Local maximum | 8 | 10 |
| Peak extraction | 11 | 17 |
| Association | 0 | 1 |
| Unscored | 0 | 0 |
| Retention budget | 2 | 1 |
| Selection budget | 1 | 7 |
| Ranking within selection | 7 | 7 |
| Threshold | 5 | 19 |

The most favorable tested conditions were repeated, strong signals.
For duration-based expected significance of at least 15, Kepler recovered
34/37 and TESS 30/45. Neither mission recovered any injection below 5.
At 1,000 ppm, Kepler recovered 24/24 and TESS 14/24. Just 1/45 TESS
injections with two to four sampled events passed. Event count, depth,
period and duration vary together, so these are descriptive strata.

**Shallow long events remain a limitation.** At 50–100 ppm and 4–8 hours,
Kepler recovered 1/10 and TESS 0/12. At 8 hours or longer the counts
were 1/12 and 0/10. The top five contained six of those 22 Kepler signals
and none of the 22 TESS signals. The handoff preserves some opportunities
lost to ranking or thresholds. Later refinement cannot examine signals
absent from the selected set. These small samples do not justify promises
of reliable shallow long-duration detection.

### Runtime and saved outputs

On Python 3.13 the median elapsed times per trial under concurrent load
were 0.90 s per Kepler control and 4.20 s per TESS control. Paired trials
took 1.40 s and 7.58 s respectively. These measurements include simulation
and processing, exclude JSON writing and reflect contention from other
running checks. The run used eight control workers and three injection
workers. They are descriptive timings, not performance guarantees.

| Sampling | Versioned profile | Intervals and counts | Per-injection outcomes |
|---|---|---|---|
| Kepler | [Profile](../benchmarks/v6/Kepler.profile.json) | [Report](../benchmarks/v6/Kepler.report.json) | [JSONL](../benchmarks/v6/Kepler.outcomes.jsonl) |
| TESS | [Profile](../benchmarks/v6/TESS.profile.json) | [Report](../benchmarks/v6/TESS.report.json) | [JSONL](../benchmarks/v6/TESS.outcomes.jsonl) |

Full per-width diagnostics live in the generated `injections.jsonl` file
under the readiness directory. Join outcomes by mission and seed. Reuse
the same inputs to compare summary thresholds, reserving fresh controls
for any later validation after tuning.

The optional [Phase 8 stage](refinement.md) consumes this handoff and the
original normalized snapshot. Its local scores are outside the calibration
population described here.
