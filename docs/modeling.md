# Phase 10 · Physical transit modeling

Use the same normalized snapshot that fed the blind search. Fit before
interpreting a box depth as a radius ratio. A fit describes the local flux
under specified assumptions. A small residual alone cannot establish a
planetary origin.

```python
from heimdall.core import PhysicalFitConfig, QuadraticLimbDarkening
from heimdall.engine import fit_candidates

# Illustrative coefficients only. Choose inputs for the star and passband.
settings = PhysicalFitConfig(QuadraticLimbDarkening(0.3, 0.2), dilution=0.0)
modeled = fit_candidates(original, vetted, settings)
assert modeled.vetting is vetted
for fit in modeled.fits:
    print(fit.candidate, fit.status, fit.uncertainty)
    if fit.solution:
        print(fit.solution.orbit, fit.solution.warnings)
```

Use `fit_transit(original, candidate, duration_hours, settings)` for a
single box. Both paths require normalized flux near one and positive
per-sample errors. The pipeline checks snapshot metadata and timing as in
refinement. The caller must preserve flux identity. Detrended snapshots
are invalid. Supply `exposure_seconds` for arrays lacking segment metadata.
An explicit value overrides every segment. Each fit preserves the input box,
duration, configuration and backend identity. No ordering, detection or
vetting decision is updated.

## Forward model

The circular orbit is specified by period in days, inferior conjunction
in BJD TDB, radius ratio k, impact parameter b and scaled semimajor axis a/R★.
The orbit must be detached and transiting. Inclination follows from
cos(i) = b / (a/R★). The duration is first to fourth contact in hours.
The planet is opaque and dark. The stellar intensity follows
I(μ) = 1 − u₁(1 − μ) − u₂(1 − μ)². The fixed dilution is the fraction of
out-of-transit flux contributed by other sources. Both the intensity law
and dilution are explicit inputs.

`AnnularTransit` integrates fully covered central rings analytically and
partially occulted rings with 24-point Gauss–Legendre quadrature. A sine
change of variable smooths the two radial endpoints. The annular approach
is related to [Kreidberg 2015](https://arxiv.org/abs/1507.08285).
The project implements the occultation geometry with NumPy and uses SciPy
for quadrature nodes and least squares. A replacement `TransitModel` must
supply an identity and evaluate normalized flux at offsets **relative** to
the fitted epoch in days, with one centered exposure in seconds per row.

The integrator uses each segment's exposure time, separately from cadence.
It approximates the exposure as continuous and symmetric. It does not
reconstruct dead time between individual reads. Exposures may span at most
half an orbit. The standalone model allows zero for instantaneous checks.
Each exposure is split at contacts and integrated with seven nodes per
piece by default. The maximum absolute difference at 2n+1 nodes is recorded
in ppm at the final solution. This measures temporal convergence only.

## Local inference

1. Predict windows around the preferred box with Phase 8 defaults, a 1.5
   duration mask, bilateral side support and segment boundaries. Keep those
   rows fixed throughout optimization. Require two supported events and
   measured errors. Fewer events, missing errors or a duration at least
   10 hours per day of period return insufficient support. The window budget
   and numerical or iteration failures also leave the box available.
2. Initialize k from the dilution-corrected square root of depth. Start
   b/(1+k) at 0.15, 0.65 and 0.92. Bound it to [0, 0.9999] and k to
   [0.0001, 0.5]. Limit the shift at the middle cycle and cumulative drift
   across the observed span each to a quarter of the input duration.
   Scale duration by 0.55 to 1.7, capped below half the shortest trial
   period. Invert the circular contact equation for a/R★ at each trial.
   Relative times protect small finite differences from BJD rounding.
3. Choose `PhysicalBaseline.FIXED` to hold the Phase 8 sideband line fixed,
   `CONSTANT` for a per-event level or `LINEAR` for a level and slope.
   The default linear fit solves the weighted multiplicative baseline
   analytically at every trial. The unintegrated input box gets the same
   rows, weights and baseline procedure. Its timing and depth stay fixed.
   RMS comparisons are in-sample and do not penalize extra parameters.
4. Minimize weighted residuals using bounded trust-region least squares.
   Select the lowest chi-square among converged starts. Each start has
   its own evaluation budget. A missing start cost indicates a failed
   start. Baseline tuples record cycle, level at the predicted center and
   slope per day. Inspect convergence separately from scientific quality.

## Uncertainty and reliability

The covariance uses the singular value decomposition of the profiled
residual Jacobian, transformed into the five physical coordinates above
and scaled by the larger of one and reduced chi-square. Degrees of freedom
subtract the five orbit parameters and fitted continuum parameters.
The reported epoch is at the input cycle. Unless disabled, two profile
points fix k at ±1 local standard error and reoptimize the remaining
parameters. Missing points indicate a bound or failed optimization.
A negative change in chi-square can expose a better minimum. The two
points diagnose local curvature. They do not establish confidence limits.

The implementation warns on two events, fewer than three exposure lengths
across the transit, grazing geometry, active bounds, competing geometries,
absolute within-window lag-one residual correlation above 0.2, reduced
chi-square above two, temporal differences above 1 ppm or unresolved
profiles. A Jacobian condition above 10⁷ suppresses covariance.
Uncertainty is `unavailable` without covariance, `unreliable` with warnings
and otherwise `uncalibrated`. Phase 9.1 depth factors do not apply.
The local Gaussian approximation omits limb, dilution, model and
correlated-noise uncertainty. Fixed baselines omit continuum uncertainty.

## Reproduction and results

Run `make phase10 PHASE10_WORKERS=4`. The default output directory is
`benchmarks/cache/phase10`. Compare with the versioned
[archive](../benchmarks/v10/archive.json),
[injections](../benchmarks/v10/injections.json) and
[report](../benchmarks/v10/report.json). Use `make phase10-report` to
resummarize existing outputs. Numerical libraries can exchange nearly
tied minima. Regression tests compare quantities with tolerances.

To verify upstream decisions independently, run
`make vetting-retention VETTING_DIR=benchmarks/cache/phase10 VETTING_WORKERS=4`
and compare the output to the [Phase 9.1 snapshot](../benchmarks/v9_1/retention.json).
This separate command may fetch additional pinned products. The replay matched
the snapshot, retaining 109 supported injections, 112 initial matches including
fallbacks and 10 catalog matches. The six archive fits below additionally
check object identity at the physical-model handoff.

The [reference manifest](../benchmarks/v10/products.json) links each
published solution and its existing checksum-pinned product manifest.
The five planet comparisons use the leading blind candidate from each
fixture, followed by refinement and vetting. Reference values enter only
after optimization. The common illustrative limb coefficients and zero
dilution simplify cross-target comparisons. Different bandpasses, data
spans and assumptions limit their interpretation.

| Target | Reference k | Fitted k | Fitted b | RMS, box → physical (ppm) |
| --- | ---: | ---: | ---: | ---: |
| [HAT-P-7 b](https://exoplanetarchive.ipac.caltech.edu/overview/HAT-P-7%20b) | 0.07552 | 0.07914 | 0.631 | 808 → 66 |
| [Kepler-10 b](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-10%20b) | 0.01255 | 0.01242 | 0.337 | 64 → 60 |
| [pi Men c](https://exoplanetarchive.ipac.caltech.edu/overview/pi%20Men%20c) | 0.01710 | 0.01738 | 0.753 | 124 → 120 |
| [WASP-5 b](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-5%20b) | 0.11100 | 0.10953 | 0.320 | 2501 → 2315 |
| [WASP-121 b](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-121%20b) | 0.12170 | 0.12044 | 0.000 | 1555 → 1126 |
| KIC 10661783, binary control | — | 0.43799 | 0.450 | 24292 → 5141 |

All five radius ratios were within 10% of the reference. Only two impact
parameters were within 0.1 and three scaled axes within 10%. The pi Men
profile found a lower cost and WASP-121 reached a degenerate central
solution. The binary retained poor-fit and residual correlation warnings.

Synthetic trials use an independent Cartesian strip integral with 31
quadrature nodes in both space and time. They start from perturbed boxes,
so they measure conditional recovery. The grid crosses two mission-like
cadences, two or six events, three geometries, white or four-sample
moving-average noise, and four seeds per cell. Dilution is 5%.
Profiles run on the first replicate. No interval scaling was learned
from these trials. Standard-error coverage excludes missing covariance
and includes warned solutions. This small experiment cannot calibrate
population uncertainties.

| Cohort | Converged | Median absolute relative k error | k within one standard error |
| --- | ---: | ---: | ---: |
| All | 92/96 | 5.44% | 68/90 |
| Non-grazing | 64/64 | 1.66% | 49/62 |
| Grazing | 28/32 | 48.49% | 19/28 |
| White noise | 46/48 | 2.86% | 36/45 |
| Correlated noise | 46/48 | 8.08% | 32/45 |

The report separates integrity checks from exploratory targets. Convergence
cleared 95%. Median radius error missed 5%, and the five parameters did
not all reach 58–78% one-standard-error coverage in both noise groups.
Under correlated noise only 17/45 epoch intervals contained the truth.
These results support diagnostic use. Phase 11, posterior inference,
eccentricity, free stellar parameters and automatic disposition remain
outside this stage.
