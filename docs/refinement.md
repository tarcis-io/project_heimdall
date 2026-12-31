# Phase 8 · Candidate refinement and transit reconstruction

The input is the [Phase 7.2 handoff](readiness.md) and the exact original
normalized snapshot used to start the search. The output contains a
bounded, independent experiment for each selected group. The original
rank, threshold decision, candidate measurements and alternative peaks
remain available. A refined box has no calibrated false alarm probability.

## Run and inspect

```python
from heimdall.core import CandidateHandoff, RefinementConfig
from heimdall.engine import (
    BoxRefiner,
    RefinementContext,
    reconstructed_curve,
    refine_candidates,
)

# Use evaluation and search from the same blind run.
context = RefinementContext(evaluation.original, CandidateHandoff(search))
result = refine_candidates(context, BoxRefiner(RefinementConfig(max_candidates=5)))
for candidate in result.candidates:
    path = candidate.primary
    print(candidate.initial.candidate, path.status, candidate.changes)
    if path.final is not None:
        print(path.final.candidate, path.final.noise)
        curve = reconstructed_curve(context.original, path)
        print(len(curve.detrending[-1].skipped_indices))
```

Check the status even when a fitted box is present. A path at the iteration
limit retains its last fit for inspection. A failed last iteration returns
no final box. Prior iterations remain in `path.steps`. Each step records its
input ephemeris, duration, per-cycle baseline coefficients, support and
coverage, fit and maximum relative parameter change. The input curve is
read-only. Context checks reject prior detrending, incompatible normalization,
source revisions, sample count and time endpoints. These checks cannot
prove equality of every measurement. Keep the original snapshot with
the result and use that same snapshot for replay.

The result references the complete handoff and records the refiner identity,
NumPy version and settings. Its candidate groups retain the search scale,
blind noise diagnostics, periodograms, masks via excluded indices, sources
and preprocessing configurations. The first member is the initial peak.
`changes` reports signed changes to period in seconds, epoch at the original
cycle and duration in minutes, depth in ppm and formal S/N. The phase 7.2
duration-aware ranking statistic has different units of interpretation
from the two formal box scores.

## Reconstruction procedure

1. Select up to five scored groups in the original order. The configured
   ceiling is ten. Never use a different candidate's fit or residuals.
   The default paths are the Cartesian product of linear and constant
   baselines with mask width factors 1.5, 1.0 and 2.0. The first combination
   is primary regardless of the measured depth. The other paths quantify
   sensitivity. No path automatically replaces another.
2. Predict centers across the observed span in BJD TDB. Preserve empty
   cycles. Limit each side to 2.5 durations or half a period, whichever
   is shorter. Clip to the normalization segment and gaps exceeding five
   median cadences or the supplied absolute limit. Reject windows whose
   centers fall in gaps, lack 50% estimated coverage, or lack three
   outside-mask samples on either side. Require two supported cycles.
   Coverage approximates sampled time from cadence and sample count.
3. Exclude the central mask when estimating the baseline. Fit the line
   through the median time and flux on either side, or the pooled median
   for a constant baseline. Divide original flux and uncertainties by
   this trend. Nonpositive or nonfinite baselines are unusable. This
   candidate-aware local fit replaces blind detrending within each window.
   It never divides the blind residuals a second time.
4. Search up to 27 weighted boxes per iteration. At the first iteration,
   vary total timing drift by ±20% of the current duration, shift the
   central event by ±10% and vary duration by ±20%. Include the unchanged
   trial in each dimension. Halve the relative increments at each step.
   The largest positive depth S/N wins, with the input parameters preferred
   on exact ties. The out-of-event reference excludes both the candidate
   mask and the tested box. Observed cycles must still meet the event
   minimum. No periodogram search is repeated.
5. Restart each iteration from the original curve at the updated timing.
   Stop when maximum center displacement in duration units, fractional
   duration change and fractional depth change are all within 3%.
   Defaults allow three iterations and 2,048 predicted windows per path.
   Inspect `FitStatus` for convergence, an iteration or window limit,
   insufficient support, invalid baselines, numerical failure or no
   supported positive dip. Invalid configurations raise `InvalidInput`.

The mask sensitivity is the depth range among available fits with the
primary baseline. The baseline sensitivity fixes the primary mask. Both
require at least two fits. Inspect convergence separately. Replay applies
the saved intercept and slope at each sample and propagates errors. Rows
outside supported windows keep their input values and are listed as skipped.
The replay mask identifies the samples excluded from fitting the baseline,
which may differ from the last fitted transit interval.

## Local noise and interpretation

Formal depth errors use the sum of the inverse total weights inside and
outside the fitted box as variance. With no uncertainties, equal weights
use the unmasked local standard deviation, falling back to the whole local
series for a constant sideband. Reported S/N assumes fixed baselines and
independent errors. It omits uncertainty in baseline fitting, correlation,
and parameter selection. The two scatter estimates use the supported
in-box and sideband fluxes. Individual event depths share a pooled reference.

For duration-scale precision, bin residual flux separately for every cycle
and side, inward from the outer edge. Retain bins with at least 80% nominal
cadence support and report sample scatter of the means in ppm only with
at least five bins. These diagnostics describe the locally fitted data.
Fitting the baseline itself can reduce their scatter. In particular, one
defect can drive a positive depth when several other cycles merely have
coverage. Inspect individual event depths and the full sensitivity paths.

## Reproduce the benchmarks

```sh
make -s refinement REFINEMENT_WORKERS=4 > /tmp/refinement.jsonl
uv run --locked python -m benchmarks.refinement_summary < /tmp/refinement.jsonl
make -s refinement-archive > /tmp/refinement-archive.jsonl
```

The synthetic experiment repeats the 240 paired injection seeds and
observational sampling from Phase 7.2 and adds 120 independent transit-free
noise series with both direct correlated and block-resampled noise. It
uses the frozen two-width detector and ranking settings. The archive command
uses the five-width catalog configuration and can fetch checksum-pinned
products. Both refine up to five selected groups, including subthreshold
peaks. Truth enters scoring only after the blind fits. Separate deliberately
incorrect hypotheses use the injection ephemeris to construct stress cases.

## Paired results

These are timing matches under the existing period and epoch tolerances.
No post-refinement significance threshold is applied. All 120 injections
per mission stay in the timing denominator. Parameter comparisons require
an initially correct primary timing match and an available primary fit.

| Measurement | Kepler before → after | TESS before → after |
|---|---:|---:|
| Correct first hypothesis | 58 → 60 | 54 → 52 |
| Correct hypothesis anywhere in the selected five | 65 → 67 | 61 → 56 |
| Paired primary fits | 58 | 51 |
| Median absolute depth error, ppm | 47.53 → 33.11 | 50.05 → 18.49 |
| Median absolute duration error, minutes | 14.19 → 10.94 | 13.90 → 2.72 |
| Median absolute relative period error | 0.000188 → 0.000106 | 0.000303 → 0.000110 |
| Median epoch error, minutes | 4.34 → 4.02 | 4.01 → 1.38 |

Depth improved in 34 of 58 Kepler and 42 of 51 TESS pairs. All paired
fits retained their timing match. Seventeen TESS primary fits lacked
support, including three initially correct signals. Refinement therefore
cannot replace the original detection when local support is missing.
Iteration limits were reached by 43 Kepler and 55 TESS injection primaries.
The paired results include available fits at the limit.

**Signal reinforcement is a measured risk.** Among 60 noise-only series
per mission, primary depth increased in 39 Kepler and 34 TESS cases.
Formal S/N increased in 22 and 13 respectively. Six TESS series lacked a
supported primary fit. These frequencies are conditional on blind peak
selection and do not measure a calibrated false alarm rate.

Shifting the injected epoch by 0.3 periods produced positive fitted dips
in 81/120 Kepler and 66/120 TESS trials. Increasing the period by 7.3%
produced 104/120 and 87/120. Doubling the period produced 113/120 and
87/120. The harmonic deliberately includes a subset of real injected
events, and a wrong period may still overlap transits. No control is used
to promote a hypothesis. See the [simulation summary](../benchmarks/v7/refinement.json).

All ten in-range [catalog references](../benchmarks/v7/catalog.csv) kept
their first-ranked timing match. Eight converged. Kepler-10 b and pi Men c
reached the iteration limit. The unmatched 16 Cyg A group deepened by about
93 ppm. The catalog exercise reuses known observations and does not establish
independent survey completeness.

## Resource limits

The following historical Phase 8 measurements predate event validation.
On Python 3.13 the median refinement time for five hypotheses in injection
trials was 0.115 s on Kepler sampling and 0.132 s on TESS sampling. The
eleven archive runs with allocation tracing took 0.31–1.57 s per product,
with a maximum of 1.78 MiB in traced allocations. Tracing adds overhead
and can omit native allocations. These metrics exclude ingestion, blind
detection, control generation, JSON serialization and optional replay.

This stage does not change catalog acceptance, apply the Phase 7.2 calibration
to the new fits, vet candidates, model limb darkening or subtract signals.
Phase 9 remains outside this implementation.

See [Phase 8.1 reliability](refinement-quality.md) for staged comparisons,
event validation, approximate errors and the preferred parameter source.
