# Phase 11.2 geometry-aware inference

Use this opt-in experiment on the original normalized snapshot and one
Phase 10.1 assessment. It fits the same circular annular transit model as
Phase 11.1. It makes no candidate ranking or confirmation decisions.

## Running a candidate

```python
from pathlib import Path

from heimdall.core import (
    InferenceConfig,
    PopulationConfig,
    SamplerConfig,
    UmbrellaConfig,
)
from heimdall.engine import infer_umbrella

budget = SamplerConfig(chains=4, warmup=1200, draws=4096, seed=42)
settings = UmbrellaConfig(
    model=PopulationConfig(InferenceConfig(budget)),
    centers=(0.2, 1.1, 5.0),
    bandwidth=1.1,
    stages=(12288, 32768),
)
result = infer_umbrella(
    curve, assessment, settings, checkpoint_dir=Path("benchmarks/cache/windows")
)
print(result.outcome, result.reason, result.budgets)
if result.grazing_mass is not None:
    print(result.grazing_mass, result.estimates[2])
```

The embedded population settings supply the physical priors, likelihood,
continuum, optimization and diagnostic controls. The window engine has its
own chart, warmup adaptation, independent chains, schedule and refits. It
does not use the population walker count or proposal coordinates. Configure
a single temperature. Use `UmbrellaConfig.refits` for independent
alternative prior specifications with the same sampler and noise law.
The original Metropolis and differential evolution APIs remain available.

## Geometry and prior preservation

The contact coordinate γ = (1 − b) / k places second contact at 1 and
external contact at −1. The window biases use smooth Gaussian scores in
asinh(γ), normalized across centers for every sample. The default six
centers cover extreme grazing through low impact. They label overlapping
regions, with no hard truncation of the physical prior. Narrow windows may
leave effectively disconnected support for an ordinary full transit.
The benchmark uses three wider windows for all geometries.

All charts use log radius k. Period, epoch and optional nuisance parameters
retain their physical units. The sampler adds log absolute Jacobians
before accepting proposals.

| Chart | Impact coordinate | Axis coordinate | Absolute Jacobian |
| --- | --- | --- | --- |
| GAMMA | γ | log θ | k² D |
| CHORD | h | log θ | k h D / b |
| DENSITY | γ | log(a³/P²) | k² a / 3 |

Here a denotes scaled axis, h = √((1+k)² − b²), θ = π T14 / P and
D = h² θ / (a sin² θ tan θ). The chord chart is singular at exactly
central geometry. Use GAMMA for that boundary. The density chart uses
a quantity proportional to stellar density for a circular orbit. It
introduces no external density measurement. The optional independent
Gaussian constraint remains part of the original physical target.

The approach builds on [Gilbert's grazing transit work](https://arxiv.org/abs/2201.08350).
The smooth bias functions and numerical implementation here are project
choices. Tests check the determinants by differentiating the inverse
charts numerically on both sides of contact.

## Reconstruction and uncertainty

Within each window and repetition, a local random walk starts from the
regional and prior proposals. The sampler adapts covariance every 64
warmup iterations and freezes it before collecting draws. The default
diagnostic requirements are split rank and folded R-hat at most 1.01,
bulk and tail ESS at least 400 and relative MCSE at most 0.05 for every
physical and derived parameter in every window.

Let ψᵢ sum to one over windows, π denote the physical posterior and
Zᵢ = Eπ[ψᵢ]. Window i samples π ψᵢ / Zᵢ. The conditional means
Fᵢⱼ = Eᵢ[ψⱼ] satisfy Z F = Z. Solve this system with sum(Z) = 1
separately in each independent repetition. Each window gets its own
estimated Zᵢ divided by its number of draws. Combine repetitions with
equal total weight. This recovers posterior expectations without assigning
equal probabilities to geometric regimes.

A thresholded directed overlap graph must connect every window in both
directions in every repetition. The diagnostic table retains the mean
overlap matrix and the average normalizers. The default threshold is
0.001. The across-repetition standard deviations of the normalizers
and reconstructed grazing mass must each be at most 0.05. These describe
repeatability and are not uncertainty intervals. The Kish weight ESS
measures weight concentration. Serial dependence is assessed separately
by the chain diagnostics. A weakly explored region can still be missed
by all repetitions.

If either gate fails, the result retains diagnostics and omits posterior
intervals and grazing mass. A `None` mass means unknown. A successful
reconstruction yields weighted quantiles, correlations, conditional
replications and one draw per independent reconstruction for calibration.

## Decisions and continuation

- Insufficient data, numerical failure, poor exploration and unreliable
  normalization have separate outcomes.
- Multiple prominent peaks in a smoothed 48-bin radius histogram trigger
  a multimodality warning. This screen can miss modes in other dimensions.
- Otherwise the minimum contraction of the 95% width relative to prior
  draws across radius, impact and axis controls the label. Below 10%
  gives a prior-dominated warning, below 50% signals degeneracy and
  greater contraction gives a provisional identifiable result.
  These heuristics cannot establish physical uniqueness.
- Refits compare maximum median shifts in approximate posterior standard
  deviations, 95% width ratios, mean quantile distances scaled by the
  reference width and changes in grazing mass. Stability requires every
  comparison, shift below 0.5, mass change below 0.1 and width ratio
  between 0.67 and 1.5. Unavailable comparisons leave stability unknown.
- No Phase 11.2 interval is eligible for release. The reliability label
  and the separate prior stability and predictive checks must be read
  together.

Stage sizes are cumulative. Failed exploration or normalization can
trigger another stage. Stop after success, budget exhaustion or inadequate
growth of the smallest bulk or tail ESS (default factor 1.1). The upper
limit is 65,536 draws per window chain. Every completed stage can be
saved as an atomic NPZ file containing the physical trajectory, proposal
matrix, acceptance count and generator state. Loading disables pickle and
checks bounds, dimensions and the key. The filename incorporates model
inputs, configuration, initialization, NumPy version, window, chain and
stage. Resume with the same configuration and a trusted directory.
An interrupted chain restarts from its last completed stage. Changing
the schedule creates a new configuration. Checkpoints can consume
substantial space because each stage includes its prefix.

## Reproduction

`make phase112` writes to `benchmarks/cache/phase112`. Choose
`PHASE112_DIR` and `PHASE112_WORKERS` to change the location and parallelism.
The [frozen checksums](../benchmarks/v11_2/baseline.sha256) cover the
Phase 11.1 cohorts, report and retention replay. The [plan](../benchmarks/v11_2/plan.json)
records thresholds and permanent seeds.

| Make suffix | Experiment |
| --- | --- |
| screen | Original 776 cases including all six difficult seeds, observations and controls |
| boundary | 50 additional near-contact fixed-truth injections |
| long | 60 selected simulations including 50 paired reference cases |
| balanced | 80 additional full and grazing cases |
| resolved | 32 low-impact cases under matched and mismatched noise |
| matched | Three charts on ten identical inputs and budgets |
| archive | Kepler-447 and TOI-564 with continuation |
| injections | 100 raw-flux injections into 16 Cyg A and π Mensae |
| followup | Two observed grazing systems and four injections at 2,048 draws |
| reference | Independent nested sampler, installed only with the reference group |
| retention | Replay of the upstream vetting baseline |
| report | Recompute the report from existing stage files |

For example, `make phase112-matched` compares chart efficiency.
`make phase112-validation` after the standard run expands the longer
budget to all 750 original simulations and creates a separate
`full-report.json`. The pinned report uses the staged benchmark.

The 32-draw screen tests the software and cannot meet the ESS threshold.
Longer synthetic runs have two independent repetitions of three windows,
640 warmup iterations and 4,096 draws with continuation to 12,288.
Cost counts scheduled proposals in the main chains, excluding initialization
and alternative fits. The chart comparison uses 256 warmup and 1,024 draws.
The benchmark excludes development cases from the scientific gates using
the original split. Follow-up measurements replace the corresponding
screen results for coverage. Injection period matches use 0.5% tolerance
on the primary blind detection before inference. Repeated observations of
the same two stars do not establish mission-wide performance.

The optional dynesty benchmark uses static nested sampling with 100 live
points, independent seeds, uniform proposals on the rectangular SBC cases
and random-direction slice sampling on the broad fixed cases. It shares
the physical likelihood, so agreement tests the sampling algorithms only.
Exclude runs with 120,000 or more likelihood calls, weight ESS below 400
or estimated log-evidence error of at least 0.5. Report paired changes
in normalized quantiles, correlations and mass only for available results.

[Simulation-based calibration](https://arxiv.org/abs/1804.06788) uses
ranks of known truths relative to independent reconstructed draws.
Availability, contraction, width, bias, conditional coverage, informative
coverage and end-to-end coverage have separate denominators. Informative
intervals require greater than 50% contraction at 95%. Fixed truths assess
recovery at those geometries. The rate gates require 50 cases and a 95%
Wilson interval wholly within the target to pass. Disjoint intervals fail.
The remaining results are inconclusive. Error gates use median errors
for provisionally identifiable cases. Software invariants are checked
independently of scientific targets.

## Interpreting the paired checks

There were 45 usable reference runs among 50 attempts. Twenty had
a corresponding reconstructed umbrella posterior. For each pair,
divide the absolute median difference of each physical parameter by
its reference 95% width. The median of the largest difference per
pair was 0.0247. The maximum across all pairs was 0.0572. These
comparisons concern the successful subset. They provide little
information on how well the sampler measures grazing mass.

All seven permanent geometry replays failed exploration. The minimum
bulk ESS for cases 308 and 309 was about 3.2 and 3.0 respectively.
The two observed grazing systems and the four raw-injection follow-ups
also failed exploration. Their interval and mass fields remain unavailable.

Fourteen of 30 held-out prior-predictive cases given the longer budget
produced reconstructed distributions. The equal-tailed 95% intervals
contained 13 of 14 true radius ratios, 13 of 14 impacts, 12 of 14
periods and 11 of 14 scaled axes. Each estimate is conditional on
successful exploration. The small denominator and selection effects
preclude a calibration claim.

The chart comparison recorded median proposal counts per minimum bulk
ESS of about 2,244 for gamma, 1,744 for chord and 1,859 for density.
All 30 attempts failed exploration at this budget. These diagnostic
figures do not establish a preferred chart.

## Readiness decision

The [pinned validation report](../benchmarks/v11_2/report.json) records
172 longer synthetic trials. It includes 132 held-out fixed truths,
30 held-out prior-predictive cases and ten development cases.

| Held-out fixed truths | Reconstructed | Attempted |
| --- | ---: | ---: |
| Low impact (subset of full) | 9 | 55 |
| Full transit | 25 | 80 |
| Grazing transit | 0 | 52 |

The 100 raw-flux injections all recovered the period to within 0.5%.
The short screens cannot qualify for posterior release and none of the
four extended injection trials passed. No prior refit supported a stability
claim. The resolved, full and grazing convergence gates, resolved measurement
availability and end-to-end grazing recall failed. The other 49 gates
remain inconclusive. No automatic uncertainty release is supported.
