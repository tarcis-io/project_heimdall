# Phase 9 · Candidate vetting and interval experiments

## Using the diagnostics

Start with the original normalized curve and the [Phase 8.1 result](refinement-quality.md).
Keep the exact input snapshot. The timing and source checks inherited from
refinement cannot prove equality of every input flux.

```python
from heimdall.core import Finding, VettingConfig
from heimdall.engine import vet_candidates

report = vet_candidates(original, result, VettingConfig())
assert report.refinement is result
for item in report.candidates:
    print(item.source.preferred.candidate, item.diagnostics.secondary)
    for finding in item.diagnostics.evidence:
        if finding.state != Finding.MEASURED:
            print(finding.name, finding.state, finding.detail)
```

The default pipeline visits every refined group in order using the preferred
parameters, including blind fallbacks. Use `inspect_candidate(curve, candidate,
hours)` to inspect a specified ephemeris. Optional `checks=(check,)` functions
each receive the same immutable `Diagnostics` and return one uniquely named
`VettingEvidence`. Duplicate names raise `InvalidInput`.

A finding can be measured, flagged for review or inconclusive. The detail
describes the criterion. Absence of evidence never establishes a planet.
No score, rank, threshold, fit or catalog decision is changed. Keep the
detection significance, fit reliability, interval calibration and vetting
records separate. All thresholds below are diagnostic heuristics.

## Measurements and limits

- Predict at most 2,048 windows per period by default. Apply Phase 8's
  original segment and gap boundaries, 1.5-duration mask, 50% coverage
  and three points per side. Keep rejected cycles and reasons. A missing
  period test means insufficient bilateral support or a window budget
  limit. Excluded windows do not count as observed non-dips.
- Interpolate between local sideband medians. Measure mean in-box deficit
  in ppm. Scale the larger of sideband scatter and median measurement
  error by the square root of the sum of inverse sample counts. Positive
  deficits within the predicted box give a centroid and a width equal
  to the square root of twelve times their weighted time variance.
  Widths are truncated by the chosen window and can collapse to zero.
- Compare odd and even cycle numbers, preserving gaps. Separately compare
  the first and second halves of supported events. Each group needs two
  events. Combine standard errors in quadrature, using the larger of
  propagated and observed errors of each mean. Flag depth differences
  at three estimated errors, median parity width differences above 25%
  of the duration, and early/late timing shifts above 20%. These disjoint
  event comparisons remain conditional on the common fitted ephemeris.
- Scan phases 1/40 through 39/40 at half and full duration. Mask the
  primary. For each phase and width compare the central mean with the
  average of the two flank means. Each band needs two samples in the
  same cycle and segment. Require two events and agreement on sign
  relative to both flanks. Select the largest positive and negative
  contrasts divided by their errors separately. Errors use event scatter
  with a propagated measurement floor. A review flag starts at three
  errors. The scan can miss narrow features between grid points. A dip
  in a reference band can produce a nearby apparent brightening. The
  inverted scan is a local control and is correlated with the secondary scan.
- Compare P/3, P/2, P, 2P and 3P at fixed epoch and duration. Report
  median depth relative to the two side medians, scatter and counts
  of predicted, measurable and nonpositive windows. Flag a fully positive
  alternative with median depth above 1.5 times the nonnegative primary
  estimate. Epoch-dependent aliases can evade this test.
- Bin the folded local deficits in 30 equal bins over 1.5 durations.
  Require two samples per bin and a positive central median. Report
  first 10–90% crossing widths, fraction of in-box bins at least 90%
  as deep as the center, mean absolute mirrored difference relative to
  central depth, and duration divided by period. Review flat fractions
  below 0.2 or asymmetry above 0.5. No physical transit model is fitted.
- Inspect rejected windows, retained quality bits, dominance of one
  sample above 80% of the positive deficit and changes in sideband
  medians larger than both the absolute depth and three event errors.
  Already removed samples provide no quality-bit evidence here.

## Conditional uncertainty experiment

Run `make depth-intervals VETTING_WORKERS=4`. The [interval report](../benchmarks/v9/intervals.json)
includes every seed, split and noise family. The two-width blind search
uses 120 training and 120 validation trials per mission with Phase 7.2
simulation indices 600–719 and 1200–1319. These are disjoint noise and
injection draws on the same two sampling templates. A row contributes
a residual only when its blind primary matches truth and the primary
refinement has a final fit. These intervals describe the fitted depth
even if the preferred parameter source is the blind peak.

For each mission, divide the signed depth error by its Phase 8.1 combined
error. `calibrate_depth(domain, residuals)` takes the absolute standardized
residual at one-based rank ceil((n+1)q) for q of 68%, 90% and 95%.
At least 30 training pairs are required. Use `profile.widths(domain,
combined_ppm)` to obtain symmetric half-widths in ppm. An incompatible
domain or insufficient training set returns no widths. The caller must
identify the correct domain. No empirical profile applies automatically
to real observations, other search settings or fallback estimates.

| Measurement | Kepler | TESS |
| --- | ---: | ---: |
| Training pairs | 56 | 61 |
| Validation pairs | 62 | 62 |
| Within one combined error | 34 | 29 |
| Within experimental 68% interval | 51 | 41 |
| Within experimental 90% interval | 60 | 51 |
| Within experimental 95% interval | 60 | 59 |
| Median signed depth bias, ppm | −5.90 | −2.14 |
| Median 68% half-width, ppm | 41.26 | 24.81 |

The observed coverage varies across missions and reliability subsets.
Keep the factors experimental. Reusing these validation results for
tuning would require a fresh validation cohort.

Every fourth validation index with an eligible fit also receives 32
moving-block bootstrap draws. Subtract the fitted box from reconstructed
flux, center residuals within continuous stretches of each fitted window,
and sample contiguous blocks with replacement. A block spans approximately
one fitted duration, capped at half the stretch. Split at gaps over 1.5
median cadences. Reapply the fitted model and local trend at original
times. Leave other rows fixed and repeat primary reconstruction and
optimization from the blind peak. At least 80% of draws must succeed.
The bootstrap standard deviation covered 11/16 Kepler and 7/14 TESS
truths at one error width. Two of 960 draws failed. The small sample,
fixed blind selection and limited local windows preclude a general
coverage guarantee.

## Vetting regressions and reproduction

Run `make vetting VETTING_WORKERS=4` for the [diagnostic report](../benchmarks/v9/vetting.json).
Use `make phase9` for both offline experiments. The default output folder
is `benchmarks/cache/vetting/`. Run `make check` for offline tests,
architecture rules, formatting, lint, static typing and branch coverage.

The synthetic control population pairs 20 seeds per mission across
the orbital-period, half-period and noise runs. Kepler starts at 5200000
and TESS at 5100000. Even indices use correlated noise and odd indices
use block resampling. Fixed binary tests inject a 2% primary and 0.5%
secondary at half phase, with widths four and three hours respectively.
Only the noise trials use blind peak selection. A contrast threshold of
three estimated errors is exploratory. Scanning many phases and widths
increases the chance of a large contrast.

| Review flag | Kepler | TESS |
| --- | ---: | ---: |
| Secondary at supplied binary period | 20/20 | 20/20 |
| Odd-even depth contrast at half period | 20/20 | 20/20 |
| Secondary on blind noise peaks | 3/20 | 12/20 |
| Brightening on blind noise peaks | 3/20 | 9/20 |

The binary trials measure conditional diagnostic behavior for strong
eclipses. They do not measure blind binary recovery. The inverted scan
also flags all 40 orbital-period binary controls, so its flag provides
no independent confirmation. Noise counts describe this test population
and cannot calibrate a search false alarm probability.

The offline archive run verifies hashes and performs five-width blind
searches on KIC 10661783, HAT-P-7, pi Men, WASP-121 and WASP-5. The
[Kepler binary manifest](../benchmarks/v9/products.json) records the MAST
source and catalog reference. KIC 10661783 yields 67 supported events,
a period near 1.23121 days and a phase-0.5 contrast near 78,191 ppm.
HAT-P-7 also triggers a secondary flag, with a much smaller contrast
near 54 ppm. Both candidates keep their original search decisions.

Run `make vetting-retention VETTING_WORKERS=4` separately to replay
[the previous cohorts](../benchmarks/v9/retention.json). The additional
catalog observations may require MAST access. The check compares every
candidate by identity and tests timing at the original and preferred
parameters against the prior supported and fallback counts. It excludes
all reserved evaluation observations. Phase 10 is outside this stage.

[Phase 9.1](vetting-calibration.md) retains the measured contrasts and
adds a primary support requirement to the secondary interpretation.
The tables above describe the original Phase 9 benchmark. Use the newer
report for experimental maximum-statistic probabilities.
