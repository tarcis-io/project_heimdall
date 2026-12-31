# Phase 9.1 · Statistical vetting diagnostics

## Reading a result

After [Phase 9](vetting.md), each candidate has an immutable secondary
assessment. The original handoff and preferred parameters are unchanged.

```python
from heimdall.core import ErrorModel, ScanKind

data = report.candidates[0].diagnostics.scan
free = data.scan(ScanKind.FREE)
print(data.primary_events, free.attempted, free.eligible)
best = free.best(ErrorModel.REGULARIZED)
if best:
    print(best.signal.phase, best.signal.depth_ppm, best.support)
    print(best.effective_events, best.dominance, best.max_omission_change_ppm)
    for event in best.events:
        print(event.cycle, event.depth_ppm, event.omitted_depth_ppm)
```

For a supplied hypothesis, call `secondary_scan(curve, candidate, hours,
VettingConfig())` on the normalized snapshot. Never assign a blind-search
probability to a supplied ephemeris. Raw event-based review flags remain
available separately from significance. No statistic here changes an
acceptance decision or assigns an astrophysical class.

### Support and event sensitivity

The primary and secondary each require at least two usable cycles by
default. With insufficient primary support the secondary measurement
remains visible but its interpretation is inconclusive. The secondary
scan requires at least two samples in each of three bands in the same
cycle and segment. An attempted trial clears the primary overlap guard.
An eligible trial additionally has enough supported groups. Signed
hypotheses also require agreement relative to both reference bands.
Empty hypotheses are missing measurements. Support categories are
descriptive and do not imply significance.

| Cycles | Support |
| --- | --- |
| 0–1 | Insufficient |
| 2 | Very limited |
| 3 | Limited |
| 4–5 | Moderate |
| 6 or more | Extended |

Depth is the mean of the two sideband means minus the central mean, in
ppm. Measurement precision uses the trial's median photometric error
scaled by the three band counts. A zero measurement term means the
input supplied no errors. A separate band error propagates sample
variances of the three means assuming independent measurements. With
four or more events the chronological halves get separate mean depths.
Both checks are conditional on the selected timing and do not contribute
additional trials. Absolute event depths normalized to unit sum
give the contribution fractions. Dominance is the largest fraction.
Effective event count is the reciprocal sum of squared fractions.
Each omission recomputes the mean at fixed timing and width. It measures
sensitivity to individual events, conditional on peak selection.

### Noise estimators

The three models compete over identical phase hypotheses. Selection
maximizes absolute mean contrast divided by the chosen standard error.

- **Event** retains the Phase 9 standard error of event depths with a
  propagated measurement floor.
- **Duration** takes the larger of that error and the robust Phase 6
  time-bin scatter times sqrt(1.5 / N). The noise estimate masks the
  primary within 0.75 widths, respects segmentation and five-cadence
  gaps, and uses the tested width and the Phase 6 alignment offsets.
  The factor 1.5 approximates equal independent bands. If unavailable,
  this estimator retains the event error and exposes a missing floor.
- **Regularized** averages the event variance with N−1 degrees of freedom
  and a prior variance with four degrees of freedom. The prior standard
  error is the larger of the measurement and duration terms. A measurement
  floor remains after pooling. Four is an experimental choice. None of
  these formulas proves independence between events or sidebands.

`signal.error_ppm` always holds the original event error. The other
estimates are explicit on the same hypothesis. Compare like estimators
when interpreting results.

### Phase trials and controls

All scans use half and full primary duration. The default even grid has
40 divisions. Width-dependent primary exclusion and missing data can
reduce the eligible trial count.

| Scan | Definition |
| --- | --- |
| Targeted | Positive dips at 0.475, 0.5 and 0.525 (center grid point and its neighbors) |
| Unrestricted | Positive dips across the eligible grid |
| Inverted | Brightenings on the unrestricted grid |
| Wide primary | Brightenings after expanding the primary exclusion radius from 0.75 to 1.25 durations |
| Secondary excluded | Brightenings after masking 0.75 of the strongest event-model dip width on each side of its center |
| Quadrature | Brightenings with matched widths at the grid points nearest 0.25 and 0.75 |
| Joint | Maximum over both signs on the original grid |

The secondary-excluded experiment repeats selection and masking inside
each control. When no positive dip exists, it reuses the ordinary mask.
The joint statistic accounts for testing both signs on the original grid.
The variants are correlated. Selecting the best across different scans,
models or candidate ranks would require a new calibration procedure.

## Reproducing the experiment

Run `make phase91 PHASE91_WORKERS=4` for all studies. These CPU-intensive
experiments are separate from `make check`. Intermediate JSONL files and
final JSON artifacts are written under `benchmarks/cache/phase91/`.
Archive replay can fetch additional checksum-pinned products. To rebuild
the summaries from existing intermediates use `make phase91-report`.
The [TESS support regression](../benchmarks/v9_1/archive.json) uses the
[three additional products](../benchmarks/v9_1/products.json) offline.

| Command | Output |
| --- | --- |
| `make phase91-null` | Blind population and signed phase maxima |
| `make phase91-signals` | Paired binaries, half-period aliases and planets |
| `make phase91-bootstrap` | Block resampling sensitivity and timing |
| `make phase91-archive` | New TESS measurements, prior controls and timing replay |
| `make phase91-report` | Calibration profiles, validation rates and regression checks |

### Null population

For each mission use 1,000 independent training controls and 500 held-out
controls. Kepler seeds start at 6100000 and TESS seeds at 7100000.
Validation adds 10000. Even indices use correlated noise, odd indices
use block resampling. The two-width blind search, duration-aware ranking
and Phase 8.1 preferred-parameter fallback precede each scan. The first
ranked group is the only calibrated group. Trial records retain its
preferred timing. Recreate the normalized snapshot from its deterministic
seed for the second pass. The sampling templates are 16 Cyg A and pi Men.

Each mission, scan and error model has its own [empirical maximum distribution](../benchmarks/v9_1/profiles.json).
One control contributes one maximum. No selected candidate, insufficient
primary support or no eligible signed contrast contributes zero. Such
observations return inconclusive at evaluation. Ties count against the
hypothesis. The probability is (1 + number of null maxima at least as
large) / (1 + number of controls). Fewer than 99 controls yield
insufficient calibration. These probabilities remain experimental.

```python
import json
from pathlib import Path
from benchmarks.secondary_report import domain, load_profile
from heimdall.engine import significance

profiles = json.loads(Path("benchmarks/v9_1/profiles.json").read_text())
profile = load_profile(profiles["TESS"]["unrestricted/regularized"])
spec = domain("TESS", ScanKind.FREE, ErrorModel.REGULARIZED)
value = significance(data, spec, profile)
print(value.state, value.probability)
```

Only use this example with a matching first-ranked synthetic trial.
The engine checks domain equality, grid settings and available observation
metadata, including the template identifier and sector. The caller must
supply the actual search procedure, selection policy and simulation
population. The metadata alone cannot establish that fluxes were generated
under that population. No profile is automatically applied to real data.
A review flag, an empirical tail probability and a probability of being a
planet answer different questions.

Report all-trial rates at 1%, 5% and 10%, plus conditional rates among
measurable trials. The operating points refer to the full population.
Subgroups by noise and selected event count diagnose heterogeneity.
They do not have separately trained thresholds. All binomial intervals
are two-sided 95% Wilson intervals conditional on the trained profile.
They omit training uncertainty and simultaneous-comparison corrections.

### Independent depth intervals

Each mission uses 500 new training and 500 new validation injections
from the [existing simulation design](../benchmarks/detection_losses.py),
starting at indices 6000 and 12000. Only supported refinements whose blind
timing matched the injected target enter interval estimation. The full
trial counts and eligible counts are separate. For each mission the
absolute residual divided by the combined error determines the same
finite-sample quantiles as [Phase 9](vetting.md). The domain is specific
to the iterative fitted depth, including when the original peak is preferred.
Report median signed bias, interval half-widths and coverage by noise
family, reliability and final event support. Support bin 6 includes
higher counts. The template and the simulated variability model limit
generalization to other targets.

### Bootstrap sensitivity

The resampling study revisits all 62 eligible Phase 9 validation pairs
per mission, outside the new calibration and validation draws. It repeats
the primary fit and requires the original depth error to reproduce.
Within each continuous fitted window, the moving-block bootstrap compares
half a fitted duration, one duration, and a correlation-dependent length.
For the last policy the median Phase 6 lag-one correlation of reconstructed
segments is clipped to [0, 0.99]. The rounded (1 + rho) / (1 − rho)
is capped at two durations. Every policy caps blocks at half the available
stretch with a one-sample minimum.

The 128 and 256 draw summaries use prefixes of the same seeded 512 draws.
The three policies share random seeds to ease comparison. The experiment
records failed draws, standard error coverage, 2.5–97.5 percentile coverage,
interval width and paired changes relative to 512 draws. A usable run
needs 80% successful fits. Timing covers all 512 draws and depends on
machine load. Repeated draws and block policies are correlated.

### Diagnostic challenges

For each mission use 200 noise seeds (Kepler 8100000, TESS 8200000 and
subsequent integers). Each realization is shared by a binary, its
half-period alias and a planet control. The experiments vary periods
from 1.8 to 11.4 days, primary durations from two to eight hours, secondary
width ratios from 0.5 to 1, secondary phases from 0.35 to 0.62, dilution,
triangular or flat-bottom profiles, and removal of one primary every
seventh trial. A primary missing outside the observed span has no effect.
The shallow stratum has injected secondary depth at most 1,000 ppm,
including planet controls with no secondary.

These experiments test supplied ephemerides. The report counts raw
three-error contrasts and whether the best regularized unrestricted
phase is within half the injected secondary width. Phase agreement is
disabled for the deliberate aliases and for zero-depth secondaries.
They cannot establish detection completeness or validate the blind
probabilities. The separate original binary benchmark still tests
odd-even and strong-secondary flags.

The [real-data report](../benchmarks/v9_1/archive.json) exercises three
distinct support cases. TIC 309658221 has three supported primaries and
two half-phase events. AI Phe has only one usable primary, leaving the
relationship inconclusive even though an off-primary feature is measurable.
EBLM J0247–51 has six supported primaries and four half-phase events with
a measured contrast near 1,064 ppm. Input choices and literature references
are in the [fixture notes](../tests/fixtures/README.md) and manifest.

### Acceptance policy

Regression gates check trial counts, held-out split integrity, archive
support, retention of prior timing and preservation of the handoff.
The report lists nominal rates outside the corresponding Wilson intervals.
Such deviations are scientific findings to investigate. They are retained
in the artifact and never promote an experimental profile, reject a
candidate or trigger further fitting. Phase 10 remains separate.

## Recorded results

All [regression checks](../benchmarks/v9_1/report.json) passed. The
[retention replay](../benchmarks/v9_1/retention.json) preserved 109
supported timing matches, all 112 original matches including fallback,
and all ten catalog matches. The [strong-binary controls](../benchmarks/v9_1/vetting.json)
retained 40/40 secondary flags and 40/40 half-period odd-even flags.

Each entry below counts exceedances among 500 held-out null trials.
The first column is the original three-error rule applied to the event
model before checking primary support. The remaining columns use the
regularized model with scan-specific empirical probabilities. These
describe separate criteria. The table cannot isolate the causal effect
of changing one component.

| Mission and scan | Raw event contrast ≥3 | p ≤ 1% | p ≤ 5% | p ≤ 10% |
| --- | ---: | ---: | ---: | ---: |
| Kepler unrestricted | 70 | 4 | 24 | 49 |
| Kepler targeted | 10 | 8 | 22 | 61 |
| TESS unrestricted | 263 | 1 | 15 | 55 |
| TESS targeted | 41 | 4 | 26 | 52 |

The unrestricted 5% rate was 4.8% for Kepler (Wilson limits 3.25–7.04%)
and 3.0% for TESS (1.83–4.89%). The latter was conservative in this
population. TESS had 71 insufficient primaries, leaving 15 exceedances
among 429 measurable comparisons. For the unrestricted event model
alone the empirical 5% counts were 23 and 21. Raw three-error counts
for the duration model were 10 and 23, and for the regularized model
18 and 42. Inspect all model and support strata before choosing an
operating point. The reported deviations include the joint and control
scans. No variant was selected for production using these validation draws.

| Fitted-depth calibration | Kepler | TESS |
| --- | ---: | ---: |
| Eligible training injections | 257/500 | 249/500 |
| Eligible validation injections | 247/500 | 232/500 |
| 68% interval coverage | 154/247 | 161/232 |
| 90% interval coverage | 219/247 | 210/232 |
| 95% interval coverage | 234/247 | 224/232 |

The three nominal depth levels fall inside their respective Wilson
intervals for each pooled mission sample. This does not guarantee
conditional coverage or transfer to real stellar populations. The
bootstrap percentile intervals undercovered substantially. At 512
draws the nominal 95% intervals covered only 47–48 of 62 Kepler cases
and 37–39 of 62 TESS cases across policies. Of 190,464 draws, 42 failed.
All candidate-policy combinations met the minimum usable fraction.
