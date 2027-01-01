# Phase 11.1 population inference

This optional experiment fits a single circular transit signal on the original
normalized time series. Phase 11 remains available through `infer_transit`
and `infer_candidates`. The population path preserves the supplied assessment,
including deterministic failures, and leaves upstream rankings unchanged.

## Interpreting a fit

```python
from heimdall.core import PopulationConfig
from heimdall.engine import robust_infer_transit

settings = PopulationConfig(temperatures=(1.0, 2.0, 4.0))
result = robust_infer_transit(curve, assessment, settings)
if result.mixing is not None and result.quality.exploration:
    print(result.mixing.grazing_mass)
```

Check `reason` for missing support or failed computation. The six fields in
`quality` have different meanings.

- `numerical` requires all physical and derived summaries to pass the
  existing split rank and folded R-hat, bulk and tail ESS and MCSE checks.
- `exploration` also requires population agreement and the mixing checks
  below. Only `mixing.grazing_mass` is the validated relative occupancy.
  The inherited `posterior.grazing_probability` is the raw sample fraction
  retained for diagnostics even when mixing fails.
- `identifiable` requires resolved Phase 10.1 geometry, information above
  0.1 nats and less than 10% boundary occupancy for radius ratio, impact
  and scaled axis. Check numerical and exploration evidence separately.
- `prior_stable` requires explicit refits. Supply `alternatives` with the
  same likelihood and sampling settings and changed physical priors or
  stellar density. Each shift is the largest absolute median displacement
  among those three parameters in reference posterior standard deviations.
  All must be below 0.5. Missing or poorly explored comparisons stay unknown.
- `predictive` checks replicated discrepancies against observed RMS,
  adjacent residual products, contact phases, both flanks, event means,
  contiguous segments and four-row bins. Missing phases have no score.
  At least 40 replicates are required for classification. The default
  32 draws provide diagnostics only. The central 95% rule is a heuristic.
- `calibrated` stays unknown. No population interval is eligible for
  scientific release, including intervals on well-mixed chains.

## Physical coordinates and exploration

All physical bounds and prior weights are evaluated in the Phase 11 units.
The sampler can use physical coordinates, log radius ratio with normalized
impact, or log contact half-angle in place of scaled axis. For the latter,
write R = 1 + k, C = R² − b² and θ = π T14 / P. The inverse is
a/R★ = √(b² + C / sin² θ). Its absolute derivative with respect to log θ
is C θ / ((a/R★) sin² θ tan θ). Multiply by k and the impact derivative
for the full change of variables. The normalized impact derivative is R.
The split contact coordinate uses widths 1 − k and 2k on opposite sides
of second contact. The ingress coordinate z = b / √C gives derivative
R / (1 + z²)^(3/2) and stays continuous for grazing events.

Five bounded least-squares searches cover central, intermediate, high,
near-contact and grazing geometry. Each Phase 10.1 mode also gets a search.
These searches use the deterministic flux objective for initialization.
The posterior evaluates their endpoints with the requested noise and priors.
Each attempt records optimizer status, physical endpoint, posterior support
and distance to earlier candidates in prior-width units. Prior draws supply
fallbacks. No fit cost sets a region probability.

Independent populations use ordered, distinct differential evolution donors
and a fixed local Gaussian proposal. The likelihood alone is tempered.
Adjacent replicas exchange states using their log likelihood difference.
The diagnostics use one tagged cold walker per independent population.
Swap rates and cold–hot–cold round trips include warmup. A tempered fit
requires a round trip in each population. Competing regions within ten
log posterior units or changes in occupancy require at least four transitions
per population, indicator ESS above the configured minimum, half-to-half
drift and population disagreement at most 0.15. Absent or inconclusive
regional evidence also triggers the mixing requirement.

A caller-owned `checkpoints` dictionary stores completed populations with a
digest covering inputs, settings and sampler version. `extra_draws` permits
one larger retry after failed exploration. It replays the deterministic
prefix at the higher budget and uses only the resulting longer chains.
It does not append two correlated estimates or persist partial sweeps.

## Local likelihood

The default continuum multiplies the model by an event intercept and slope
in units of one candidate duration. Independent Gaussian offsets have
zero mean and standard deviation 0.002. The constant option drops the slope.
The likelihood integrates these coefficients analytically, retaining the
determinant term. Replications draw their conditional posterior coefficients.
The fixed option keeps the Phase 11 baseline, including unit-baseline support.

Gaussian, jitter and AR(1) residuals support marginalization. Set
`infer_ar=True` with AR(1) for a uniform coefficient on [0, 0.99].
The Gaussian `moving_average=True` option uses four equal taps, with
correlations 0.75, 0.50 and 0.25 over one to three cadences. A banded
Cholesky factor handles gaps on the rounded cadence grid. Correlation
resets between events. Student-t noise requires a fixed continuum.

## Reproducing the validation

Run `make phase111 PHASE111_WORKERS=4` offline. Individual targets end in
`-screen`, `-long`, `-extended`, `-retention` and `-report`. The default
output is `benchmarks/cache/phase111`. The [pinned report](../benchmarks/v11_1/report.json)
uses deterministic proposal counts per minimum bulk ESS as a cost proxy.
This excludes preprocessing, optimization and sensitivity refits.

- The 776 screens include 250 matched prior-predictive draws with a
  rectangular prior and 500 fixed-truth independent strip integrations.
  The latter include 200 grazing and 100 near-boundary cases. Overlapping
  subsets contain 100 noise mismatches, 100 matched four-tap cases and
  100 alternative priors covering limb darkening, dilution, density, radius
  and impact. Each block of 25 reserves the first five for development.
- Six pinned difficult cases repeat seeds 10101420, 10101518, 10101197,
  10101193, 10101182 and 10101162 with two temperatures. The archive
  repeats all Phase 11 observations, blind injections and controls and
  adds [two FITS products](../benchmarks/v11_1/products.json).
- Two 96-draw populations cannot reach ESS 400. Screens test failures,
  preservation and reproducibility. Forty selected trials use three
  populations with 800 warmup sweeps and 4,000 retained draws. A subset
  of 17 repeats the same seeds with 16,000 retained draws. The report
  keeps the longest run per case and excludes screen-only cases from
  convergence and risk gates.
- Rank histograms use one terminal draw per independent population.
  The report separates raw screen ranks from explored validation ranks.
  Equal-tailed coverage at 50, 68, 90, 95 and 99% is conditional on
  exploration. The informative subset uses the Phase 11 95% width test
  for the same cohort at every level. Availability counts all held-out
  cases in its denominator. Contraction compares the 95% width to the
  known rectangular prior width at that level.
- A grazing risk flag requires validated mass of at least 5%. End-to-end
  recall counts abstentions as misses. Conditional recall includes only
  explored grazing cases. Rate gates use 95% Wilson intervals. Fewer than
  50 qualifying cases or an interval straddling a target is inconclusive.
  Scientific targets are reported separately from software invariants.

## Results and limits

| Budget per population | Trials | Numerical pass | Exploration pass |
| --- | ---: | ---: | ---: |
| 96 | 776 | 0 | 0 |
| 4,000 | 40 | 1 | 1 |
| 16,000 | 17 | 14 | 10 |

These subsets overlap. Of 24 held-out fixed cases given longer budgets,
four passed both checks, all non-grazing. None of the ten grazing cases
passed. The two extended grazing cases reached minimum bulk ESS of about
9 and 5. None of the prior comparisons supported a stability claim.
Of the seven explored prior-predictive draws, the 95% intervals contained
the truth in six radius cases and seven impact cases. Selection and sample
size preclude a calibration claim. All 45 scientific gates are inconclusive.

The blind searches found periods near 1.545 days for Kepler-76 and 1.651
days for TOI-564. TOI-564 crossed between regimes in both populations
but showed large occupancy drift. Its grazing mass remains unknown.
AI Phe retained insufficient support. All six pinned difficult cases
abstained at screen budget. The upstream retention replay matched the
Phase 9.1 file byte for byte. These are regression observations only.
