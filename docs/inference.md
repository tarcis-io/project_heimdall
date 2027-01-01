# Phase 11 · Conditional transit inference

Phase 11 estimates circular transit parameters for a previously selected
candidate. It preserves the input assessment, including failed optimizations.
It cannot assign a probability that the candidate is a planet. The
[validation results](../benchmarks/v11/report.json) support experimental use
only. In particular, a chain can converge on the wrong geometry.

## Choose an execution path

* **Fast** uses [Phase 10](modeling.md) and `fit_candidates`.
* **Standard** uses [Phase 10.1](modeling-quality.md) and `assess_candidates`.
* **Scientific** adds `infer_candidates` or `infer_transit` to an assessment.

```python
from heimdall.core import InferenceConfig, LikelihoodConfig, NoiseLaw, SamplerConfig
from heimdall.engine import infer_candidates

settings = InferenceConfig(
    sampler=SamplerConfig(chains=4, warmup=1200, draws=8000, seed=1100),
    likelihood=LikelihoodConfig(NoiseLaw.GAUSSIAN),
)
result = infer_candidates(original, assessments, settings)
assert result.source is assessments
for fit in result.results:
    print(fit.status, fit.geometry_status, fit.reason)
    if fit.posterior:
        for parameter in fit.posterior.summaries:
            print(parameter.name, parameter.diagnostics.rhat)
            for interval in parameter.intervals:
                if interval.eligible:
                    print(interval.level, interval.equal_tail)
```

Pass the **same original normalized curve** as in refinement. The aggregate
entry point checks the handoff metadata and timestamps. Flux identity is
the caller's responsibility. For one box use
`infer_transit(original, assessments.assessments[0], settings)`. Supply the
same forward model if you used a custom transit backend.

The results distinguish insufficient observation support, numerical failure,
unconverged chains and convergence. An iteration-limit fit gets at most one
deterministic retry when its original budget is below `recovery_evaluations`
(default 200). Set that budget to zero to skip recovery. The original and
retry remain separate. A valid prior-supported start can still be used if
optimization failed. An unresolved geometry distinguishes missing covariance
from inadequate contact sampling. The earlier deterministic assessment also
exposes `parameter.eligible(level, method)` for checking a particular interval.

## Probability model

The observation rows and 1.5-duration masks come from Phase 10. The sampler
conditions on the line through the two sideband medians for each event.
Use `unit_baseline=True` for already unit-continuum data. This is a
conditional likelihood. Baseline fitting uncertainty, candidate selection
and other objects' transits are outside the model. The posterior can differ
from the Phase 10 joint-baseline optimum.

| Law | Assumptions |
| --- | --- |
| `GAUSSIAN` | Independent errors with measured standard deviations |
| `JITTER` | Independent Gaussian errors with an additional common standard deviation added in quadrature |
| `STUDENT` | Independent Student-t errors using the reported errors as scales and fixed degrees of freedom |
| `AR1` | Gaussian standardized residuals with fixed positive lag correlation, decaying over missed cadences and resetting between events |

The likelihood includes the scale and innovation normalization terms.
Use Phase 6 diagnostics to design sensitivity runs. A correlation estimated
from the input flux should not be counted again as independent evidence.
The correlated validation simulations use a moving average, so AR(1) is
deliberately approximate.

### Priors

The sampling target is a density in period (days), epoch (BJD TDB),
radius ratio k, impact b and scaled axis a/R★. Default period and epoch
bounds come from the local timing budget. Drift at both ends of the
observed event span must stay within half the box duration. Duration
must fall between 0.3 and 2 times the input duration. Radius ratio ranges
from 0.0001 to 0.5 and b from zero to 1.5, subject to b < 1+k < a/R★.
The default upper axis bound follows from the shortest permitted duration
at the longest default period. The physical bounds jointly truncate the
prior. This is a local ephemeris analysis, not a search over aliases.

```python
from heimdall.core import InferenceConfig, LikelihoodConfig, NoiseLaw, PhysicalPrior

# Illustrative external information only. Replace with justified measurements.
sensitivity = InferenceConfig(
    likelihood=LikelihoodConfig(NoiseLaw.JITTER),
    priors=(
        PhysicalPrior("jitter", 0.0, 0.002),
        PhysicalPrior("u1", 0.1, 0.6, (0.3, 0.08)),
        PhysicalPrior("u2", 0.0, 0.4, (0.2, 0.08)),
        PhysicalPrior("dilution", 0.0, 0.5, (0.1, 0.05)),
    ),
    density=(1400.0, 150.0),
)
```

A named prior overrides physical bounds or frees an optional parameter.
Bounds alone specify a uniform density. The optional tuple gives Gaussian
mean and standard deviation within those bounds. Limb coefficients and
dilution stay fixed unless given priors. Enforce nonnegative monotone
intensity and dilution below unity. The default jitter upper bound is ten
times the median local error. `density` adds an independent Gaussian
measurement of stellar density in kg/m³ via the circular relation
ρ = 3π(a/R★)³ / (G P²), neglecting planet mass and converting P to seconds.
It multiplies the axis prior as a likelihood factor.

The reference pool draws 4,096 independent bounded proposals, conditions
on the joint domain, then resamples 512 with optional density weights.
Fewer than 16 physical proposals return a failed assessment. Strong external
constraints may require tighter justified proposal bounds. Information
gain is an approximate marginal KL divergence in nats using prior quantile
bins. The prior-shift diagnostic reweights sampled points to remove Gaussian
factors and expresses the median change in posterior standard deviations.
It cannot recover prior-excluded modes. Compare separate runs when the
prior matters.

## Sampling and diagnostics

The architecture allowlist is unchanged. The default `ContactMetropolis`
kernel runs independent random walks with NumPy and SciPy. An alternative
`Metropolis` samples directly in physical coordinates. Both implement
`PosteriorSampler`. Initial points come from retained deterministic modes,
a range of impact parameters and valid prior draws. Candidates within 20
log-posterior units of the best start are cycled across independent seeds.

The chord coordinate q = √(max(0.1, 1−b²)/(a²−b²)) follows the correlation
between impact and scaled axis a. The inverse transformation contributes
|da/dq| = max(0.1, 1−b²)/(a q³). Reported log scores and samples use the
physical coordinates. The finite-difference flux derivatives initialize
the proposal covariance. Warm-up alone tunes the scale and estimates the
covariance with a ridge. A run then retains a fixed number of unthinned
draws per chain. A mapping passed as `checkpoints=` caches complete chains
under a digest of settings, backend, assessment and local arrays. Reuse it
to resume interrupted work. Treat saved arrays as trusted, immutable data.

Diagnostics use rank-normalized split R-hat and its folded counterpart,
bulk and tail effective sample sizes, and a positive monotone sequence
estimate of autocorrelation time. See [Vehtari et al.](https://arxiv.org/abs/1903.08008).
Every sampled and derived parameter must pass the configured gates.
Defaults are R-hat ≤ 1.01, both effective sizes ≥ 400 and Monte Carlo
standard error ≤ 5% of sample standard deviation. Stuck chains fail.
Chains also disagree if their grazing fractions span more than 0.25 or
their parameter means differ by more than one pooled standard deviation.
These tests cannot prove all modes were visited.

## Reading a result

* `chains` has dimensions chain, retained draw and parameter. Use `names`
  for column order. Inclination (degrees), duration and ingress (hours)
  are derived for every draw. The grazing ingress proxy is half the duration.
* Maximum likelihood and maximum posterior are the best retained draws
  under each physical score. Per-chain and full/grazing conditional medians
  supplement pooled medians, correlations and shortest contiguous sample
  intervals. A shortest interval can span a gap between modes.
* Each nominal 68%, 90% and 95% summary includes equal-tail endpoints,
  shortest endpoints and separate one-sided lower and upper limits.
  Eligibility requires convergence, low boundary occupancy, enough measured
  information, stable prior reweighting and an interval narrower than half
  the sampled prior span. Eligibility is a review aid. All intervals remain
  uncalibrated. Nonconverged summaries are diagnostic only.
* The posterior grazing fraction counts draws with b+k ≥ 1. Compare with
  the prior fraction, chain fractions and geometry medians. Zero sampled
  grazing draws do not exclude a missed grazing mode.
* Predictive results contain original row indices, the mean model,
  pointwise 95% noisy replicate limits, residual RMS in ppm and the fraction
  of replications with RMS at least as large as observed. The default 32
  predictive draws give coarse estimates. Increase the budget for tail work.

## Reproduction

Run `make phase11 PHASE11_WORKERS=4` to write offline results to
`benchmarks/cache/phase11`. The individual targets are `phase11-trials`,
`phase11-sbc`, `phase11-archive`, `phase11-controls`, `phase11-grazing` and
`phase11-report`. The [pinned report](../benchmarks/v11/report.json)
separates integrity checks from scientific acceptance. Proposal counts
measure computational work independently of host speed. Runtime also
depends on cadence, exposure quadrature and supported sample count.

The [fixed-truth screens](../benchmarks/v11/trials.jsonl) include all
96 original injections, 24 Phase 10.1 cases and eight limb/dilution
mismatches. Four chains of 128 warm-up and 384 retained draws each tested
failure handling. None passed all diagnostics. This is not directly
comparable to the 92/96 and 96/96 optimizer convergence counts. Longer
runs use 2,000 warm-up and 12,000 retained draws per chain. Three of
eight additional original Kepler cases passed.

The [prior-predictive study](../benchmarks/v11/sbc.jsonl) independently
draws five parameters from bounded uniform priors inside the supported
domain, simulates Gaussian observations under the same fixed model,
and fits them with independent seeds. Ranks use one final draw from each
chain, producing five possible ranks per parameter. The histogram includes
all 24 simulations. Conditional coverage counts only eligible intervals.
Twenty-three passed convergence. The sample is too small to certify calibration.

The [archive screens](../benchmarks/v11/archive.jsonl) include the ten
Phase 10.1 observations and eight blind searches, six with injections.
AI Phe lacked support. The remaining short runs did not converge. Longer
runs on TrES-2 long cadence and Kepler-447 converged only for TrES-2.
The [resolved controls](../benchmarks/v11/controls.jsonl) all converged
(8/8) with median absolute relative radius error 0.073% and median absolute
impact error 0.0033. These are selected small cohorts.

Of [eight grazing controls](../benchmarks/v11/grazing.jsonl) plus difficult
seed 10101420, four converged. Two of those four reached the experimental
5% grazing-risk threshold. For seed 10101420, the sampled grazing fraction
was 1.77% and the 95% radius interval of 0.1920–0.1975 missed the true 0.2.
The fixed-truth 95% intervals contained 11/15 eligible radii and 10/13
eligible impacts. All three aggregate coverage gates failed. The report
includes interval availability, widths and Wilson intervals. These runs
provide no basis for automatic confirmation, rejection or calibrated
catalog uncertainties. Phase 12 is outside this implementation.
