# Phase 15 · Iterative transit search

Use `search_system` to look for additional event trains when a dominant
signal may obscure others. This is an opt-in experiment for human review.
The existing single-pass pipeline and follow-up policy are unchanged.

## Usage

```python
from heimdall.core import MultiSignalConfig, RemovalMode, SignalRemovalConfig
from heimdall.engine import search_system

# curve is a normalized NumericalCurve before detrending.
config = MultiSignalConfig(
    max_iterations=3,
    candidates_per_pass=3,
    removal=SignalRemovalConfig(mode=RemovalMode.HYBRID),
)
result = search_system(curve, config)
for step in result.iterations:
    print(step.number, step.associations, step.stop)
    if step.signal:
        print(step.signal.candidate, step.signal.assessment.state)
    if step.removal:
        print(step.removal.mode, step.removal.diagnostics.noise_ratio)
print(result.stop)
```

An unsegmented input needs `config.physical.exposure_seconds`. Segmented
data use the native exposures unless a fixed exposure overrides them.
The default physical assumptions are quadratic limb coefficients (0.3,
0.2) and zero dilution. Supply target-specific settings where available.
Each residual has the same units as the normalized input.

## What each pass does

1. Recompute detrending on windows of 0.5, 1, 2, 3 and 4 days. Run the
   duration-weighted multiscale box search, refinement, vetting, physical
   fitting, characterization, ephemeris refinement, profiles, scientific
   review and [eligibility assessment](eligibility.md). The default
   search uses 2,001 periods from 0.7 to 15 days. The full review retains
   groups outside the refinement budget.
2. Consider at most three blind ranks by default. Require a review or
   follow-up route, score of at least eight, consistent evidence, at
   least three positive cycles and a supported measurement. Selection
   follows review order. A signal can warrant masking while still needing
   human review. Its follow-up state and cautions remain separate.
3. Compare blind event trains with every previous selection on the
   **original** timestamps. Only cycles with in-window samples count.
   Pair windows one to one when their centers differ by at most the sum
   of their half-durations. Divide the shared count by the smaller
   observed count. Two or more shared events and at least 60% overlap
   identify duplicates within 1% of equal periods or aliases within 1%
   of ratios 2, 3, 4, 3/2 or their reciprocals. Other strong overlaps
   are ambiguous. Similar or harmonic periods with a shared event and
   at least 30% overlap are also ambiguous. Only independent options
   advance. Near-resonant periods can survive when their epochs differ.
4. Save the timing recovery experiment for the selected option. Use its
   primary candidate when available and otherwise the blind peak.
   The original group and harmonic alternatives remain inspectable.
   One signal can be selected per pass. The last permitted pass stops
   before another removal.

`MultiSignalStrategies` accepts independent search, selection,
association, removal and stopping implementations. A selector must
return one of the supplied objects. To run optional Bayesian inference,
supply `MultiSignalStrategies(search=ResidualSearch(inference=callback))`.
The callback receives the current numerical curve and transit assessment
and returns a compatible strategy result or `None`. Default runs skip
posterior sampling and bootstrap experiments. Custom strategies are
trusted scientific code. Record their settings alongside the result,
which stores strategy class names and the search configuration.

## Residuals and rollback

| Mode | Operation |
| --- | --- |
| Mask | Exclude exposures intersecting a window 1.5 times the blind duration. |
| Box | Divide by one minus fractional depth times the fraction of each exposure inside the box. |
| Physical | Divide by the fitted annular model integrated over each exposure. Reject unreliable fits. |
| Hybrid | Use the physical model when reliable and mask otherwise. |

Physical correction requires a prediction, a solution without warnings,
multiple exposure samples, RMS no higher than the box fit and no major
or blocking flag. Corrections divide flux and observational standard
errors by the same positive factor. These are conditional errors and
omit uncertainty in the fitted model. Exposure intervals touching a
protected BJD interval remain unchanged. Supply protected intervals only
when independently justified. The blind benchmarks use none.

`input_indices`, `indices` and `affected` refer to the original normalized
array. Factors align with affected indices. Masked rows are excluded
and carry unit factors. Native source rows, observation reports and
quality flags stay aligned even if an entire segment disappears.

The remover rejects missing support, nonpositive depth, empty changes
and factors outside [0.8, 1]. It compares mean in-window flux with median
flux in shoulders between 1.5 and 3 half-durations. Diagnostics retain
both noise reports. The noise guard uses the ratio of median absolute
successive differences. The fixed-window power proxy is the squared
ratio of residual to initial depth. It is undefined for masking, where
the improvement field is one by convention. A mask can still erase
overlapping information.

The default safeguards require at least 50 samples, at least 70% of
original samples, a scatter ratio no higher than 1.25, at least 25%
reduction in absolute depth and no inversion exceeding half the original
depth. The loop also stops on failed removal, exhausted options, repeated
signals or the iteration limit (default three, maximum ten). A rejected
proposal remains on its iteration for diagnosis. Only a proposal on a
step with `stop is None` advances the curve. `result.residual` is always
the last accepted snapshot. It may still contain the last selection.

## Reproduction and scoring

```sh
make phase15 PHASE15_WORKERS=4
make phase15-report PHASE15_DIR=benchmarks/v15
make phase15-cost
```

The first command writes new trials under `benchmarks/cache/phase15`.
The second rebuilds the pinned report. The third measures local CPU
seconds after data preparation for one pass and up to three passes.
These measurements depend on hardware and stay outside the gates.

The [plan](../benchmarks/v15/plan.json) fixes seeds, counts, matching
tolerances and thresholds. The [baseline](../benchmarks/v15/baseline.sha256)
pins Phase 14.2. The runner reuses the prepared first review to isolate
the effects of additional passes. The report independently checks
initial group counts and match presence against earlier trials where
available. The cost experiment reruns the initial search directly.
No catalog or injection ephemeris enters selection or removal.

The 500 synthetic multiple systems span 24 days with 10- or 30-minute
cadences, optional gaps, stellar variability and white or correlated
noise. Secondary transits include shallow, grazing and resolved shapes.
Some periods are close to 2:1 and some events deliberately overlap.
An independent strip integrator generates multiplicative injections.
The first 24 doubles also run with each explicit removal mode.

Match each detection to at most one reference and vice versa. Require
period error at most 1% and wrapped epoch error below half a reference
duration. Maximize the number of matches, then minimize summed normalized
errors. Score the initial blind groups, all blind groups across passes
and the timed selections separately. A complete system requires every
reference. Only fully labeled synthetic signals enter selection purity.
The real-data injections label one added signal per run. An unmatched
real signal can be astrophysical. Repeated injections on the same stars
and multiple signals per system limit interpretation of the descriptive
95% Wilson intervals.

When the first selection matches the primary and removal succeeds,
measure the secondary depth on retained central samples relative to
local sidebands. Compare with the isolated injected secondary on those
same samples. Report signed attenuation, its positive part and lost
central support separately. Noise and additional planets can deepen a
measured transit. A zero median loss does not establish unbiased recovery.

## Results and readiness

The [ledger](../benchmarks/v15/trials.jsonl) contains 1,820 hybrid runs
and 72 additional comparisons. The [report](../benchmarks/v15/report.json)
reproduces the following counts. The first three result columns count
individual reference signals. The final column counts trials in which
all references passed selection.

| Sample | Initial groups | All passes, blind groups | Timed selections | Complete trials |
| --- | ---: | ---: | ---: | ---: |
| Single | 399/400 | 399/400 | 356/400 | 356/400 |
| Double | 311/600 | 600/600 | 538/600 | 238/300 |
| Triple | 206/600 | 583/600 | 487/600 | 108/200 |
| Kepler injections | 111/200 | 164/200 | 174/200 | 174/200 |
| TESS injections | 105/200 | 196/200 | 153/200 | 153/200 |
| Unmodified Kepler systems | 19/39 | 21/39 | 7/39 | 0/10 |

Epoch refinement can move a blind peak across the scoring boundary.
This explains how timed selections can exceed the blind count. Across
the 400 real injections, 191 matches occurred after the initial pass.
Of the 327 selected injections, 121 lacked a matching initial blind
group. Ten initial matches did not survive selection. Only 245 selected
injections qualified for human follow-up. Recovery ranged from 10 to
20 of 20 per star. The grazing subset reached 128/200 and the central
subset reached 199/200. The overall 81.75% and grazing 64% clear the
75% and 60% point targets. The grazing sample remains small enough for
its interval to extend below target.

The separate catalog benchmark uses [ten Kepler Q2 products](../tests/fixtures/README.md#phase-15-multi-planet-observations).
Seven hosts have more references than the three-pass budget allows.
Only three hosts yielded any selection. A single quarter, limited
refinement budget and low signal strength constrain this test. It
does not establish catalog completeness. One of ten binary controls
reached follow-up. None of 500 synthetic nulls produced a selection.
These controls cannot calibrate survey-wide false-alarm probabilities.

The input and prepared first review were preserved across all arms.
There were no unsupported accepted removals under the recorded support
check, no duplicate truth matches and three unmatched selections among
1,384 selections on labeled synthetic systems. Complete double recovery
(79.3% against 90%), complete triple recovery (54% against 80%) and
single shallow recovery (56% against 93%) missed their gates.
For secondaries, selection recovered 83/167 shallow, 145/167 grazing and
153/166 resolved injections. Complete recovery fell to 143/250 under
correlated noise compared with 203/250 under white noise.

Across 494 measurable transfers the median positive loss was zero,
but 82 lost more than 5% depth and 191 lost central samples. In 24 paired
doubles, hybrid and mask each recovered 19 complete systems, box recovered
15 and physical alone recovered three. Physical removal stopped as unsafe
in 22 cases. This small comparison gives little evidence for preferring
physical correction as a general default.

The [local cost sample](../benchmarks/v15/cost.json) reproduced the
prepared review independently for all seven examples. Three-pass runs
used roughly 3.3–3.8 times the single-pass CPU time on this machine.

**Keep automatic release disabled.** Retain ambiguous groups, shallow
signals, binary flags and failed removals for human inspection. The
iteration budget, selection threshold and conditional uncertainty model
limit interpretation. [Phase 15.1](system-recovery.md) adds opt-in recovery and original-curve checks.
