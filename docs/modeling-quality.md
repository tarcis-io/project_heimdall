# Phase 10.1 · Physical parameter reliability

Use the original normalized light curve and the complete vetting result.
The assessment is optional. The Phase 10 API remains available for
comparisons. Both stages leave detections, preferred boxes and vetting
evidence unchanged.

```python
from dataclasses import replace
from heimdall.core import (
    AssessmentConfig,
    FitExperiment,
    PhysicalFitConfig,
    QuadraticLimbDarkening,
)
from heimdall.engine import assess_candidates

# Illustrative photometric assumptions. Choose the star and passband inputs.
config = PhysicalFitConfig(QuadraticLimbDarkening(0.3, 0.2), dilution=0.0)
settings = AssessmentConfig(
    profile_steps=5,
    bootstrap_draws=128,
    block_size=5,
    seed=101,
    experiments=(FitExperiment("dilution", replace(config, dilution=0.1)),),
)
result = assess_candidates(original, vetted, config, settings)
assert result.vetting is vetted
for candidate in result.assessments:
    print(candidate.fit.status, candidate.geometry)
    for parameter in candidate.parameters:
        print(parameter.name, parameter.state, parameter.calibration)
```

For one preferred box call
`assess_transit(original, box, duration_hours, config, settings)`.
Both entry points accept a replacement `TransitModel`. A failed fit
retains its box and five insufficient-data records. Missing measurements
must never be interpreted as zero. Inspect each parameter's state and
each interval's `informative` flag before use.

## Fit and geometry

The [Phase 10 model](modeling.md) remains circular, with limb darkening
and dilution fixed per fit. The first three starts use its duration and
centered timing coordinates. When all fail, the best normalized impact
lies outside 0.1–0.8, or competitive starts disagree, a coarse grid screens
central and near-limb geometries, three radii and three durations. Two
additional solves use log radius, squared normalized impact and log
duration. Their Jacobians are transformed back before comparison.
`modes` retains starts within four chi-square units of the best result.
Multiple entries can represent the same minimum.

Ingress and egress have equal duration under this model. The diagnostic
counts sample centers during ingress and egress and complete exposures
inside full transit. For a grazing fit, the time from first contact to
mid-transit is the ingress proxy. The geometry record includes event count,
maximum exposure relative to ingress, Jacobian singular values and
parameter correlations where available.

* **Fitted grazing** means b + k ≥ 1 at the minimum.
* **Possibly grazing** means a competing solution crosses that threshold,
  or the local 1.96-standard-error upper bound on b + k reaches it.
* **Unresolved** indicates missing covariance, absent full-transit support
  or one unsampled contact interval.
* **Partially resolved** indicates exposures longer than ingress or fewer
  ingress or egress samples than supported events.
* **Fully resolved** describes sampling under the fitted geometry. It
  does not establish a planetary origin.

Parameter states distinguish insufficient data, separate solutions,
degenerate curvature, active boundaries, uninformative errors, weak
constraints and well-constrained measurements. The last state is still
uncalibrated. Poor geometry directly weakens radius, impact and axis.
Timing can remain useful. Correlated residuals, poor fits, sparse events,
integration warnings, unstable profiles and sensitivity shifts larger
than the local error also lower confidence.

## Intervals and sensitivity

The default scan replaces the earlier two-point radius check. It fixes
each physical parameter by equality constraint while SLSQP reoptimizes
the other coordinates and the fit analytically profiles local continua.
Epoch offsets stay relative until reported. The scan starts at 0.65 local
errors on each side and adapts the next spacing to the change in chi-square.
The scan budget is per side per parameter. A better point triggers one
round of unconstrained recovery within the original bounds and rescanning.

Profile regions linearly interpolate observed crossings at nominal
68%, 90% and 95% one-parameter thresholds. Failed trials break a region.
An open endpoint is `None`. Separated regions remain distinct. Limited
scans can miss modes and crossings. `profile_steps=0` disables scanning.

The other methods use local linearization around the selected fit.

| Method | Meaning |
| --- | --- |
| covariance | Phase 10 profiled covariance with residual variance floor |
| hac | Bartlett-weighted, lag-dependent sandwich variance inside each event |
| moving_block | Circular moving blocks of centered standardized residuals, sampled separately within each event |
| event | Whole-event score resampling, available from five events |
| envelope | Largest marginal standard error among available local methods |

The two bootstraps project resampled residuals through the fitted Jacobian.
They estimate local standard errors without full nonlinear refits. They
cannot explore remote minima. Non-profile intervals use normal quantiles.
The envelope is a deliberately conservative comparison rule. No Phase
9.1 depth factors or learned population corrections are applied.

An informative interval must be connected, finite, ordered, inside the
parameter search domain and narrower than half its span. The report
excludes open and excessively wide intervals from conditional coverage
and records availability over **all** trials. Raw diagnostic endpoints
are retained, including invalid Gaussian extrapolations. They must never
be used as physical bounds. A radius error larger than half the estimate
also prevents a well-constrained radius designation.

Use named fixed-input experiments for alternate stellar intensity,
dilution, exposure and baseline assumptions. An optional
`axis_constraint=(mean, sigma)` adds an independent Gaussian constraint
on a/R★ only to that experiment. It is the caller's responsibility to
derive this from independent stellar information under appropriate orbital
assumptions. The nominal fit stays unconstrained. Each successful solution
and the largest absolute shift per parameter are retained. Failed
experiments return no orbit.

## Reproducing the evidence

Run `make phase101 PHASE101_WORKERS=4` for the offline experiments.
Outputs go to `benchmarks/cache/phase101`. Individual targets are
`phase101-population`, `phase101-replay`, `phase101-archive` and
`phase101-report`. The versioned [report](../benchmarks/v10_1/report.json)
separates integrity checks from experimental scientific targets.
For a fresh upstream replay run
`make vetting-retention VETTING_DIR=benchmarks/cache/phase101` and compare
with the [prior cohort](../benchmarks/v9_1/retention.json). That separate
target can fetch additional MAST products. The report reads the pinned
prior checks. It does not rerun the upstream study.

* The [paired replay](../benchmarks/v10_1/replay.jsonl) uses the same
  96 Phase 10 curves and boxes. The first 24 trials include all five
  profiles. The original 92 successful fits increased to 96. Non-grazing
  median absolute relative radius error remained 1.66%. All 32 true
  grazing cases were flagged as fitted or possible. Their median error
  was 54.03%. Only 10 had informative 68% envelope radius intervals,
  and only one of those contained the truth.
* The [expanded population](../benchmarks/v10_1/population.jsonl) uses
  seven replicates of 320 cells. Seeds 10100000–10100959 are development
  and 10100960–10102239 are validation. The independent strip integrator
  injects radii 0.005–0.2, five impact regimes, 2/3/5/10 events, cadences
  of about 59/120/600/1765 seconds, periods 1.5–26 days, widths 1–12
  hours capped at one eighth period, varied intensity and dilution,
  white or moving-average noise, gaps and occasional outliers. Local
  windows use perturbed truth-derived boxes. This measures conditional
  recovery. The budget uses three integration nodes, 45 evaluations per
  start, 32 bootstrap draws and no profile scan.
* The [archive experiment](../benchmarks/v10_1/archive.json) reuses six
  Phase 10 boxes, then exercises a blind grazing search, a catalog-seeded
  cadence pair and the sparse AI Phe binary. It varies two limb laws,
  25% dilution, two baselines and exposure length. These perturbations
  are sensitivity tests, not target-specific stellar measurements.
  The pi Men scan found a lower minimum and retained ambiguous geometry.
  The [Kepler-447 study](https://arxiv.org/abs/1502.03267) reports an
  eccentric grazing orbit. Our circular fit flagged grazing and returned
  b ≈ 1.066. [TrES-2](https://exoplanetarchive.ipac.caltech.edu/overview/KIC%2011446443)
  gave k ≈ 0.125 at both cadences, with resolved geometry only at short
  cadence. The short product covers one month of the long quarter, so
  this comparison changes both sampling and observing span.
* Six blind injections on 16 Cyg A and pi Men alter raw flux before
  preprocessing, detection, refinement, vetting and fitting. All six
  recovered the injected period within 0.01 days. The two grazing
  injections include 55% dilution. Two unmodified observations serve as
  controls. The pi Men control contains a known signal.

## Validation outcomes

Of 1,280 validation cases, 1,181 converged, 71 exhausted the evaluation
budget and 28 lacked support. Median errors below use converged fits.
Resolved controls are defined from truth before fitting, requiring
k ≥ 0.08, at least five events, non-grazing geometry and at least two
cadences per ingress.

| Group | Converged | Relative radius error | Absolute impact error | Relative axis error |
| --- | ---: | ---: | ---: | ---: |
| Resolved controls | 140/140 | 0.1% | 0.009 | 0.3% |
| Non-grazing | 726/768 | 1.7% | 0.079 | 5.2% |
| Grazing | 455/512 | 34.8% | 0.090 | 22.3% |

Grazing, possible or unresolved flags identified 452/512 grazing cases,
including all failures in the denominator. The same flags occurred on
24/140 resolved controls. Both missed their targets. The 68% envelope
coverage target passed in aggregate, with available fractions ranging
from 42% to 71%. The 90% and 95% targets failed. Only 85 of 1,280 radius
estimates were classified well constrained. None of the well-constrained
measurements had an invalid 68% envelope interval. Wilson intervals in
the report describe counting uncertainty within this grid, not survey
population guarantees.

Use these diagnostics for review. No automatic disposition, posterior
sampling, eccentric fit or Phase 11 logic is included.
