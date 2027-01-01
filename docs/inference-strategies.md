# Phase 11.3 inference strategies and scientific readiness

Use the original normalized snapshot and a Phase 10.1 assessment. The
optional engine entry point keeps the source object intact. A failed fit
cannot erase the input ephemeris, depth, vetting or deterministic
parameter assessments. No interval is eligible for automatic release.

## Fitting a candidate

```python
from pathlib import Path

from heimdall.core import (
    InferenceConfig,
    InferenceStrategy,
    PopulationConfig,
    SamplerConfig,
    StrategyConfig,
    UmbrellaConfig,
)
from heimdall.engine import infer_strategy

sampler = SamplerConfig(chains=4, warmup=1200, draws=8000, seed=42)
model = PopulationConfig(InferenceConfig(sampler))
settings = StrategyConfig(
    windows=UmbrellaConfig(model, centers=(0.2, 1.1, 5.0), bandwidth=1.1),
    fallback=InferenceStrategy.TEMPERED,
)
result = infer_strategy(
    curve, assessment, settings, checkpoint_dir=Path("benchmarks/cache/chains")
)
for attempt in result.attempts:
    print(attempt.strategy, attempt.reason, attempt.failures)
for parameter in result.parameters:
    print(parameter.name, parameter.state, parameter.estimate)
```

Automatic selection uses only the input assessment. The ordering below is
part of the experimental policy. It does not inspect simulation truth or
select the most favorable planet interpretation.

| First applicable observation | Primary strategy |
| --- | --- |
| Possible or fitted grazing geometry | Umbrella |
| Both geometric regimes represented by modes within Δχ² of 10 | Tempered |
| Fully resolved geometry | Metropolis |
| Other supported geometry | Differential evolution |
| Insufficient data when rebuilding the observation | Abstain before sampling |

Explicit selection bypasses routing. A distinct, configured fallback runs
only after a primary failure. Both attempts retain their evidence. There
is no default fallback. In particular, choosing nested sampling without
an adapter records `backend_unavailable`. The policy is a heuristic under
evaluation. Its relative benefits can depend on cadence, signal strength
and computational budget.

## What the samplers do

The Phase 11.1 physical density, optional independent constraints, continuum
integration and residual likelihood are shared. All MCMC methods start from
the same deterministic regional search and seeded prior proposals for a
given candidate. The unwindowed MCMC methods use log radius, normalized
impact and log contact angle. The umbrella method uses the requested
Phase 11.2 chart and partition. Every transformation includes its physical
Jacobian. Earlier sampler entry points retain their original behavior.

The new MCMC kernels standardize the initial local flux-derivative
proposal. Every 64 warmup draws they estimate covariance after discarding
the first fifth of the warmup history so far, shrink it toward the original
ridge-regularized shape and update the global step size. Adaptation ends
before retained draws. Optional block moves perturb the orbital parameters
or the nuisance parameters separately.

- Metropolis uses the frozen Gaussian proposal.
- Differential evolution mixes that proposal with ordered differences
  drawn from a frozen archive of warmup positions. Differential moves
  occur with probability 0.55 when at least two warmup samples exist.
  Each independent chain has its own archive.
- Tempered sampling adds one hot replica. Only the likelihood is tempered.
  Both replicas use the cold warmup archive. Exchange attempts occur each
  sweep. The retained sample is always cold. Each chain must record an
  exchange during collection.
- Umbrella sampling uses differential moves within each biased window by
  default. Set `differential_windows=False` to isolate the random walk.
  It requires both within-window convergence and the existing
  [stationary overlap checks](umbrella-inference.md).

Use a single sampling budget in this path. `UmbrellaConfig.stages` is
reserved for `infer_umbrella`. The optional checkpoint directory holds
completed MCMC chains, proposals' diagnostic histories and original timing.
A key covers the inputs, configuration, strategy, window, chain, algorithm
version and NumPy version. Files are atomically replaced. Loads disable
pickle and validate shape, identity and physical support. Use trusted
local directories. An interrupted chain reruns from its own seed.
Nested execution has no disk checkpoint in this path.

## Reading the diagnostics

Each attempt has a setup likelihood count and total wall time.
`windows` records a center, reconstructed weight where available,
independent chain profiles, and a diagnostic record per physical and
derived parameter. Profiles include actual sampling likelihood calls,
acceptance, chart rejection, box bounds, joint physical rejection,
Metropolis rejection, post-warmup swaps, proposal condition and warmup
history. The warmup history contains iteration, cold acceptance and
frozen-or-current scale. A rejection category is omitted when its count
is zero. Timing varies across machines and parallel loads.

Default convergence requires rank-normalized split and folded R-hat at
most 1.01, bulk and tail ESS at least 400, relative MCSE at most 0.05
and movement in every chain. The failure list can include multiple
causes. Boundary sticking is a warning on a failed marginal with more
than 10% of samples in the outer 1% of its bounds. Poor proposal scaling
flags a failed fit with acceptance below 5% or above 80%. Unwindowed
chains must agree in grazing occupancy within 0.15. An automatic
competing-mode run confined to one regime abstains.

Successful estimates include equal-tailed intervals, prior contraction,
correlations, standardized geometry eigenvalues, predictive checks and
one draw per independent reconstruction. A strongly correlated
parameter (absolute correlation above 0.995) or one with less than 50%
95% width contraction is labeled degenerate. Contraction below 10%
flags prior dominance. A radius multimodality warning applies to the
geometry block. These are provisional diagnostic labels.

Pass alternative prior configurations as `windows.refits`. After a
successful attempt, the same method refits each alternative. A median
shift of at least 0.5 approximate posterior standard deviations or a
95% width ratio outside (0.67, 1.5) flags a sensitive parameter. Missing
comparisons remain unknown. Original classifications remain accessible
through the final attempt. On failure, use the preserved source evidence.
The absence of a posterior grazing probability means unknown.

## Optional nested sampling

The `reference` uv dependency group provides dynesty. The benchmark
adapter can be supplied explicitly in a checkout.

```python
from dataclasses import replace

from benchmarks.strategy_nested import dynamic_backend

options = replace(settings, fallback=InferenceStrategy.NESTED)
result = infer_strategy(curve, assessment, options, nested=dynamic_backend)
```

The protocol returns physical coordinates, normalized quadrature weights
and a `NestedRun` from one independent seed. The engine requests two
runs, validates support and weight ESS, and combines successful repetitions
with equal total weight. It retains their original quadrature weights.
Each must stay below its call limit, achieve weight ESS of at least 400
(or a higher requested bulk ESS) and have log-evidence error below 0.5.
The maximum median difference must be below 10% of the average 95%
width, grazing mass difference below 0.05 and evidence difference below
three combined error estimates. These are repeatability checks. Both
methods share a physical likelihood and can share modeling errors.

The benchmark maps a uniform box into physical space. The integrand
includes any Gaussian factors once. Compare evidence only across identical
targets. The reference experiments pair static and dynamic sampling
on 50 cases at 100 live points, with additional 250-live-point comparisons
on two cases. Each configuration is repeated with two independent seeds.
The proposal is uniform for narrow simulation priors and random-direction
slice sampling for broad priors. Live points and likelihood limits are
experimental budgets. A dynamic run can stop after its initial batch.

## Reproducing the assessment

Use `make phase113` to write to `benchmarks/cache/phase113`. Override
`PHASE113_WORKERS` or `PHASE113_DIR` as needed. Do not use the pinned
results directory as a scratch directory. The [frozen hashes](../benchmarks/v11_3/baseline.sha256)
cover the Phase 11.2 artifacts. The [plan](../benchmarks/v11_3/plan.json)
records the comparison cases, split and thresholds.

| Make target suffix | Cohort |
| --- | --- |
| analytical | 24 correlated Gaussian, Student-t and mixture controls with known moments, each tested under three kernels |
| matched | Four methods on 80 identical inputs at 3,840 scheduled proposals per method and case |
| deep | Four methods on 13 selected cases at 26,880 proposals per method and case |
| validation | All 250 prior-predictive and 500 fixed-truth cases, 640 warmup and 5,000 retained draws per cold chain |
| real | Six difficult simulations, 20 original observations and controls, 100 new replays of the existing raw-flux injections |
| retention | Upstream replay and byte comparison |
| nested | Repeated independent static and dynamic inference |
| fallback | Two runs exercising the optional adapter and attempt history |
| report | Recompute the decision from existing trial files |

Matched runs divide the per-chain budget by the number of windows or
temperatures. They compare efficiency at fixed proposal cost. The
validation population instead fixes the retained length in each window.
The shorter real-data regressions use 192 warmup and 640 retained draws.
The injected period check uses the original primary blind detection,
within 0.5% of truth. Injections use repeated TESS and Kepler observations
of two stars. These tests are limited in stellar diversity.

The development split is the first five cases of each consecutive block
of 25. The report excludes these from held-out scientific gates. Indexed
simulations retain the same data and seeds as Phase 11.2. The paired
baseline comparison uses different sampling budgets. The 95% Wilson
intervals and minimum denominator of 50 follow the earlier calibration
convention. Conditional coverage considers available posteriors on
period-matched cases. Informative coverage adds a contraction threshold
of 50%. End-to-end coverage counts unavailable estimates as misses.

The JSONL diagnostics use this column order for each named parameter.

1. R-hat
2. Bulk ESS
3. Tail ESS
4. Autocorrelation time
5. MCSE
6. Relative MCSE
7. Boundary fraction
8. Passed flag
9. Failure categories

The main likelihood count includes regional endpoint scoring and chain
target evaluations. It excludes deterministic optimization residuals,
flux derivatives, posterior predictive simulation and alternative fits.
Refits have their own profiles. Compare elapsed timing with care.

## Results from the archived run

The [report](../benchmarks/v11_3/report.json) separates software checks
from scientific acceptance. All 72 analytical trials passed. Across the
24 targets, the maximum absolute errors were below 0.17 for standardized
means, 0.21 for variances and 0.09 for correlations.

| Sampler | Short comparison, 80 cases | Extended comparison, 13 cases |
| --- | ---: | ---: |
| Metropolis | 0 | 6 |
| Differential evolution | 0 | 7 |
| Tempered | 0 | 6 |
| Umbrella | 0 | 0 |

Counts indicate successful posterior reconstructions. The short run used
1,536 retained proposals per independent replicate, the extended run
12,288, divided between windows or temperatures. The extended sample
is deliberately small and includes difficult replays. These results
do not establish a universal winner.

At 100 live points, 46 of 50 static and 48 of 50 dynamic nested pairs
passed repeatability checks. Median likelihood calls per run were 12,674
and 18,575 respectively. Both samplers passed both 250-live-point
replays. The explicit dynamic fallback passed after primary failures on
cases 55 and 56. This measures numerical agreement on selected cases.
It cannot establish population interval calibration.

### Held-out results

The main experiment used two chains with 640 warmup and 5,000 retained
draws each, per window. The counts below include every held-out attempt.
The geometry rows are subsets of the fixed-truth sample.

| Population | Usable posteriors | Fraction |
| --- | ---: | ---: |
| Prior predictive | 27/200 | 13.5% |
| Fixed truth | 26/400 | 6.5% |
| Full transit | 24/200 | 12% |
| Grazing transit | 2/200 | 1% |
| Resolved | 2/80 | 2.5% |
| Near the contact boundary | 4/80 | 5% |

Of 200 grazing trials, 197 exceeded the Monte Carlo error threshold,
197 had low bulk ESS and 48 failed window normalization. Causes overlap.
Only three of 80 held-out sensitivity trials completed the alternative
prior comparisons. On 172 cases shared with Phase 11.2, availability
fell from 44 to 17. Sampling budgets differed, so this comparison cannot
isolate the effect of the new kernels or routing.

Nominal 95% intervals on the 26 successful fixed-truth trials contained
the true radius ratio 22 times, impact parameter 24 times and scaled
axis 24 times. All three samples are below the 50-case minimum and
condition on successful fits. Only one of two available grazing radius
intervals contained the truth. The five failed criteria cover resolved,
full and grazing convergence, end-to-end grazing recognition and
resolved parameter availability. The other 49 criteria are inconclusive.

The blind search recovered 100 of 100 injected periods within 0.5% on
16 Cyg A and pi Men. At the short real-data budget, none of the 100
injections, 20 archive and control cases or six difficult replays had
a usable posterior. Case 765 lacked support. The deterministic inputs
were preserved throughout.

**Decision.** Keep the new strategy interface opt-in. Retain the existing
deterministic outputs and withhold automatic posterior release. All 14
software checks passed. Work relying on calibrated posterior intervals
remains blocked. Phase 12 is outside this implementation.
