# Phase 7.1 · Ranking and calibration

Keep the [Phase 7 search](detection.md) as the default. The duration-aware
score is a promising experiment for shallow transits. Its held-out TESS
false alarm rate changed substantially with threshold. The available controls
cannot establish a 1% operational false alarm rate.

## Inspect a search

Start from a normalized light curve. Keep evaluation and ranking together
for access to the per-segment noise estimates and detrending diagnostics.

```python
from heimdall.core import RankingConfig, Statistic
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    NumericalCurve,
    evaluate_detrending,
    rank_scales,
)

evaluation = evaluate_detrending(
    NumericalCurve(request.curve),
    (Detrender(2.0),),
    families=(DurationFamily(1, 12, (2.0, 4.0)),),
)
ranking = rank_scales(
    evaluation,
    BLSDetector(),
    RankingConfig(Statistic.DURATION, refine=2, event_weight=0.25, consensus_bonus=0.2),
)
for group in ranking.groups[:5]:
    best = group.members[0]
    print(group.score, best.peak.candidate, best.evidence.effective_events)
```

Each group contains diagnostic alternatives, including peaks below the
original BLS threshold. The highest scoring member represents its group.
Use `ranking.searches` for the original periodograms, provenance and
thresholded candidates. The default `RankingConfig()` ranks by raw S/N
without refinement or additional weights. The pipeline's candidate contract
is unchanged. No automatic promotion, masking or second planet search occurs.

## What the scores measure

- **Raw** uses the original BLS depth S/N. Optional refinement tries up to
  five periods between adjacent grid neighbors, five phase offsets up to
  20% of the duration and widths at 80%, 100% and 120% of the fitted width.
  Center shifts are anchored near mid-observation. Eligible trials must
  improve exact weighted box S/N over the unrefined box. Keep both fits.
  An improved fit uses the new exact score. The original grid index and
  periodogram statistics always refer to the unrefined search.
- **Beta** divides peak S/N by the larger of one and the nearest duration's
  zero-offset noise inflation factor. **Duration** divides depth in ppm by
  the median aligned precision in ppm and multiplies by the square root of
  summed event coverage. Coverage approximates sampled time using the median
  cadence and caps each event at one. Check the selected noise duration
  and alignment reliability, especially for mixed cadences. Missing scores
  sort last and are excluded from selection.
- **Event** recomputes S/N from the weighted fluxes inside and outside the
  fitted boxes. Per-cycle depths share the same out-of-event baseline.
  Each event records its uncertainty, S/N and the combined S/N without
  that event. Support counts positive depths. For positive contributions
  (depth times summed inverse variance, clipped at zero), dominance is
  the largest share and effective count is the reciprocal of the sum of
  squared shares. Both are zero without positive support. These are
  descriptive measurements, not independent hypothesis tests.
- **SDE** standardizes an original peak by the full periodogram mean and
  population standard deviation. **Local** uses the neighboring median and
  1.4826 times MAD, excluding the central bin, within 100 bins on each
  side by default. Zero scatter yields an unavailable statistic. The
  conventional SDE is diagnostic. Only the local variant enters the pilot.
- **Association** requires drift over the observed baseline within the
  shorter duration, center agreement modulo the representative period
  within half that duration and a duration ratio at most two by default.
  Each group accepts at most one peak per input scale. Harmonics of the
  leading group are labeled separately. Agreement across scales does
  not constitute independent evidence.

The optional consistency penalty subtracts a fraction of the absolute
statistic proportional to one minus support times effective event fraction.
The optional bonus increases positive scores by a fraction proportional to
1 − 1/N for N agreeing scales. The pilot used penalty weight 0.25 and bonus
weight 0.20 for beta and duration only. The comparison measures combined
strategies and cannot isolate the effect of either weight.

## Reproduce the experiments

```sh
make -s ranking RANKING_WORKERS=4 > /tmp/ranking.jsonl
uv run --locked python -m benchmarks.ranking_summary --alpha 0.01 < /tmp/ranking.jsonl
uv run --locked python -m benchmarks.ranking_summary --alpha 0.05 < /tmp/ranking.jsonl
make -s ranking-archive > /tmp/ranking-archive.jsonl
```

The first command uses offline fixture timestamps and errors generated for
each trial. Use fewer workers on memory-constrained machines. The archive
command may fetch checksum-pinned MAST products. Keep one search procedure
per summary. Duplicate seeds, mixed configurations and unattainable
probability levels are rejected.

The [pilot counts and cutoffs](../benchmarks/v5/pilot.csv) use 600 trials.
For each mission, 120 independent noise-only searches calibrate the maximum
of each ranking method across the entire period, duration and width search.
Another 60 independent noise-only series measure held-out false alarms.
The remaining 120 series each receive one circular box injection. Every
method sees the same series. The seeds for each split are disjoint.

- Use 16 Cyg A and pi Men sampling, including gaps and quality flags.
  White noise spans 50–500 ppm. An exponential component of 0–200 ppm
  uses correlation times of 1, 3, 6, 12 or 24 hours.
- Use 50, 100, 200, 500 and 1,000 ppm injections with randomized phases,
  impact parameters and periods around six anchors from 1.37 to 10.33 days.
  Density sets approximate duration. Exposure integration follows Phase 7.
  The grid includes challenging cases shorter than the minimum box or with
  few sampled events. They remain in the denominator.
- Search two- and four-day widths, 3,001 log periods from 1 to 14 days,
  ten durations from 1 to 12 hours and up to ten peaks per width.
  This experiment uses no refinement. Its raw baseline is the strongest
  eligible BLS peak across both widths, recalibrated at the same target
  level as the experimental scores. The original fixed S/N 8 rule remains
  separate.

For an observed maximum S, `EmpiricalNull.probability(S)` returns
(1 + number of control maxima ≥ S) / (1 + number of controls).
Ties count against acceptance. This is a per-light-curve estimate under
the simulated noise mixture. Calibrate again after changing the noise
population, grid, scale set, scoring, refinement or selection procedure.
Picking the best method after inspecting a target requires calibrating
that selection too. No individual score is a calibrated probability.

## Results

Each recovery column counts correct primary periods and epochs out of 120
injections. The false alarm columns count held-out triggers out of 60.
The percentages in the headers are nominal calibration levels.

| Sampling | Score | Top 1 before threshold | Top 10 | Recovered at 1% | False at 1% | Recovered at 5% | False at 5% |
|---|---|---:|---:|---:|---:|---:|---:|
| Kepler | Raw | 74 | 77 | 23 | 0 | 34 | 4 |
| Kepler | Beta | 71 | 77 | 39 | 1 | 58 | 5 |
| Kepler | Duration | 71 | 77 | 67 | 0 | 67 | 3 |
| Kepler | Local | 58 | 78 | 53 | 0 | 55 | 2 |
| Kepler | Event | 74 | 77 | 23 | 0 | 34 | 4 |
| TESS | Raw | 79 | 86 | 17 | 0 | 19 | 0 |
| TESS | Beta | 76 | 87 | 34 | 0 | 50 | 1 |
| TESS | Duration | 72 | 87 | 43 | 0 | 64 | 8 |
| TESS | Local | 44 | 86 | 27 | 0 | 36 | 5 |
| TESS | Event | 79 | 86 | 17 | 0 | 19 | 0 |

The duration score gained sensitivity through calibration even though its
unthresholded top rank matched fewer injections than raw BLS. At nominal
1%, its Kepler misses consisted of four below threshold, seven below first
place and 42 absent from group representatives. TESS had 29, 15 and 33
respectively. The summary also records marginal period and epoch matches,
harmonics, and top-five counts. Trial records retain signed depth and
duration errors for primary matches.

For 50–100 ppm signals lasting 4–8 hours and at least 8 hours, duration
scoring at nominal 1% recovered 3/15 and 2/8 on Kepler sampling, and
1/12 and 0/9 on TESS sampling. Raw BLS recovered zero in these subsets.
Duration scoring recovered 20/24 and 17/24 at 1,000 ppm. This expanded
experiment does not meet a 95% strong-signal target. Conditions include
high correlated noise, short events and sparse sampling.

With only 120 calibration controls, the smallest attainable probability
is 1/121. Zero triggers in 60 controls still has a Wilson 95% upper bound
near 6%. At nominal 5%, seven of eight TESS duration-score false alarms
occurred on correlated controls. The intervals in the summary condition
on the chosen threshold and omit calibration uncertainty. These estimates
describe the tested mixtures and do not establish survey-wide completeness.

## Catalog and paired real flux

The archive run uses the original Phase 7 grid and five widths with local
refinement of the first two peaks per width. It reports ranks independently
of the synthetic thresholds. All six earlier in-range catalog signals and
both new targets ranked first for raw, beta, event and duration scores.
Local SDE alone ranked only two of eight first. The [new manifest](../benchmarks/v5/products.json)
pins Kepler-5 Q2 and WASP-4 sector 2. Reference values come from the NASA
Exoplanet Archive composite parameters for [Kepler-5 b](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-5%20b)
and [WASP-4 b](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-4%20b).
Both are now measured examples.

The six-hour 100 ppm injection on pi Men ranked seventh under raw and
duration scoring. The twelve-hour injection and both shallow 16 Cyg A
injections were absent from those group representatives. A separate
two-width regression shows that one event contributed about 91% of the
positive weighted signal at the unmatched 16 Cyg A peak, versus 22% for
the largest of five pi Men c events. This warrants scrutiny without
automatically rejecting either peak.

Phase 8 remains outside this work. No candidate-aware detrending,
astrophysical vetting or iterative planet subtraction runs here.
