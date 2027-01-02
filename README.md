# Project Heimdall

Heimdall is a Python framework for analyzing TESS and Kepler light curves.
The worker downloads and reads archive light curves. The engine filters
observations, identifies gaps, normalizes each segment and optionally removes
slow variability. It measures noise at configurable durations and searches
for periodic dips with Box Least Squares (BLS). The pipeline accepts custom
detectors. Jobs run in memory.

## Development

Install Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
With Make installed, run `make sync` and then `make check` from the repository
root. Running `make` alone also runs all checks.

| Task | Make | Direct uv command |
| --- | --- | --- |
| Set up the environment | `make sync` | `uv sync --locked` |
| Lint | `make lint` | `uv run --locked ruff check .` |
| Check formatting | `make format-check` | `uv run --locked ruff format --check .` |
| Check types | `make typecheck` | `uv run --locked mypy` |
| Run tests with coverage | `make test` | `uv run --locked pytest` |
| Apply formatting | `make format` | `uv run --locked ruff format .` |

Use `uv add` for runtime dependencies and `uv add --dev` for development tools.
Commit changes to `pyproject.toml` and `uv.lock` together.

## TESS and Kepler data

Run `make benchmark` for the development sample or `make benchmark-evaluation`
for an explicit held-out run. The [archive workflow](.github/workflows/benchmarks.yml)
checks development products on Mondays at 05:17 UTC and accepts manual runs of
either split. Missing products are downloaded from MAST. See the
[ingestion guide](docs/ingestion.md) for local FITS reading, archive search,
quality masks, benchmark splits and diagnostics. Preprocessing preserves
native flux units. Use [segment normalization](docs/ingestion.md#normalization-and-segmentation)
to produce a relative-flux light curve.

```python
from pathlib import Path

from heimdall.engine import normalize, preprocess
from heimdall.worker import read_fits

path = Path("tests/fixtures/kepler/kplr010666592-2009259160929_llc.fits")
result = normalize(preprocess(read_fits(path)))
print(len(result.curve.times), len(result.segments))  # 4070 5
```

Pass `result.curve` to the pipeline through the existing request API.
The curve carries the normalization version and segment boundaries.
[Segment diagnostics](docs/ingestion.md#segment-diagnostics) flag short
intervals for review without discarding samples.

## Detrending

Use a [rolling biweight or median](docs/detrending.md) after normalization.
Choose a full window width in days. This example uses 12 hours.

```python
from heimdall.engine import Detrender, NumericalCurve

stage = Detrender(window_days=0.5)
flattened = stage(NumericalCurve(result.curve))
estimate = flattened.detrending[-1]
print(len(estimate.skipped_indices))
```

For blind searches, compare [experimental protection strategies](docs/detrending.md#blind-detrending)
using the [paired recovery benchmarks](docs/recovery.md). The default remains
one-step biweight with an explicit window. See
[time-aware regression and duration families](docs/detrending.md#time-aware-local-regression)
and the [Phase 5.2 validation results](docs/sensitivity.md).

## Noise characterization

Measure the [residual noise](docs/noise.md) on a detrended snapshot. The
report includes per-segment diagnostics and pooled duration statistics.

```python
from heimdall.engine import NoiseCharacterizer

noise = NoiseCharacterizer()(flattened)
for duration in noise.durations:
    print(duration.hours, duration.bins, duration.precision_ppm, duration.beta)
```

Use `Pipeline(detector, stages=(stage,), noise=NoiseCharacterizer())` to
include the report in an analysis. For independent comparisons across
[several widths and filters](docs/noise-aware.md), use `evaluate_detrending`.
Run `make noise-recovery` for paired development injections and
`make noise-recovery-validation` for the separate validation sample.

## Periodic transit search

Search a normalized, detrended curve for one signal at a time.

```python
from heimdall.engine import BLSDetector, DetectionContext

detector = BLSDetector()
search = detector.search(DetectionContext(flattened, noise))
for candidate in search.candidates:
    print(candidate.period_days, candidate.epoch_bjd_tdb, candidate.fractional_depth)
```

Inspect `search.peaks` for diagnostic alternatives, including harmonics.
See the [Phase 7 guide](docs/detection.md) for grid selection, multi-scale
searches, catalog recovery, false alarms and sensitivity limits.

[Phase 7.1 ranking and calibration](docs/ranking.md) adds optional
`rank_scales` diagnostics, event contributions, local refinement and
empirical thresholds. Use `make -s ranking` for the synthetic pilot and
`make -s ranking-archive` for the full-product comparisons. Both write
JSON lines. The standard pipeline keeps its original BLS threshold.

Use the [Phase 7.2 guide](docs/readiness.md) to inspect a candidate handoff,
trace injection losses or reproduce the versioned calibration profiles.
Run `make readiness` for the offline simulation and `make handoff-archive`
for the separate catalog check.

## Candidate refinement

The optional [Phase 8 reconstruction stage](docs/refinement.md) takes the
original normalized curve and a ranked candidate handoff. It measures
local transit depth, timing, noise and stability across masks and baselines.
Use `refine_candidates` to inspect independent fits and `reconstructed_curve`
to replay a saved path. Blind candidates and their acceptance remain unchanged.

Run `make -s refinement` for synthetic trials and `make -s refinement-archive`
for the profiled catalog comparison.

## Quality checks

CI runs `make check` on Python 3.12, 3.13 and 3.14 on pushes and pull requests.
The full pytest suite requires 100% statement and branch coverage across
`src/heimdall`. The tests cover package boundaries, individual components,
in-process submission, reusable component contracts and Hypothesis properties.

The [offline regression suite](tests/fixtures/README.md) checks all rows of
five real mission products for both SAP and PDCSAP. It runs as part of
`make test` and `make check` without fetching observations.

Use `make test-unit`, `make test-integration` or `make test-regression` for
focused runs. Only the complete suite enforces the global coverage gate.
Run `make check` before submitting changes.

## Architecture

See [architecture and data contracts](docs/architecture.md) for package
boundaries, observation units, pipeline interfaces, job states and logging.
Pass `BLSDetector()` or a custom detector to `Pipeline`.

The integration suite uses deterministic fakes for empty and populated results.
Run `uv run --locked pytest --no-cov tests/contracts tests/integration` to exercise
the interfaces without running a broker.

### Refinement reliability

[Phase 8.1](docs/refinement-quality.md) adds event validation, staged
comparisons and uncertainty diagnostics. Use `candidate.preferred` for
parameter estimates and the original handoff for detection decisions.
Run `make reliability` to reproduce the [acceptance report](benchmarks/v8/report.json).

## Candidate vetting

[Phase 9](docs/vetting.md) measures eclipse consistency, alternative periods,
shape, secondary signals and observational artifacts. Review flags preserve
every detection decision. Run `make phase9 VETTING_WORKERS=4` for offline
diagnostics and interval experiments. The separate `make vetting-retention`
command replays the previous cohorts and may download pinned archive files.

### Secondary significance and interval calibration

[Phase 9.1](docs/vetting-calibration.md) adds per-event secondary diagnostics,
independent null calibration and depth interval validation. The raw evidence
and original candidate order remain available. See the [acceptance report](benchmarks/v9_1/report.json)
and the [experimental profiles](benchmarks/v9_1/profiles.json).
Use `make phase91 PHASE91_WORKERS=4` for the full offline experiments and
archive replay. Additional archive products may require network access.

## Physical transit modeling

[Phase 10](docs/modeling.md) fits circular, exposure-integrated transits
to the original normalized samples after vetting. Supply limb darkening and
dilution explicitly. The fit preserves every candidate and its earlier evidence.
Uncertainties are experimental, especially for grazing or sparsely sampled
events. Run `make phase10 PHASE10_WORKERS=4` to reproduce the offline
[acceptance report](benchmarks/v10/report.json).

### Parameter reliability and uncertainty

[Phase 10.1](docs/modeling-quality.md) adds optional per-parameter
assessments, adaptive profile scans, sensitivity refits and noise-aware
interval comparisons. Use `assess_candidates` on the original normalized
snapshot and the vetting result. Run `make phase101 PHASE101_WORKERS=4`
to reproduce the [validation report](benchmarks/v10_1/report.json).
Grazing radii and the uncertainty intervals remain experimental.

## Bayesian transit inference

[Phase 11](docs/inference.md) adds optional independent-chain MCMC on the
Phase 10.1 assessment. Call `infer_transit` for one candidate or
`infer_candidates` for a preserved handoff. Check convergence, interval
eligibility and predictive residuals before interpreting results.
The intervals remain **uncalibrated**, especially for grazing transits.
Run `make phase11 PHASE11_WORKERS=4` to reproduce the offline
[acceptance report](benchmarks/v11/report.json).

### Population inference

[Phase 11.1](docs/population-inference.md) adds optional differential
evolution, tempering, joint local baselines and explicit prior refits.
Use `robust_infer_transit` or `robust_infer_candidates`. Read
`mixing.grazing_mass` only when available. Calibration remains experimental.
Run `make phase111 PHASE111_WORKERS=4` for the offline
[validation report](benchmarks/v11_1/report.json).

### Geometry-aware inference

[Phase 11.2](docs/umbrella-inference.md) adds `infer_umbrella` for a single
Phase 10.1 assessment. It samples overlapping contact geometries, checks
independent reconstructions and supports resumable local checkpoints.
Posterior intervals remain experimental. See the [validation report](benchmarks/v11_2/report.json)
and run `make phase112 PHASE112_WORKERS=4` to reproduce the benchmark.
The independent nested sampler uses the optional uv `reference` group.

### Inference strategies and diagnostics

[Phase 11.3](docs/inference-strategies.md) adds `infer_strategy` for
candidate-local backend selection, per-window diagnostics and parameter-level
reliability. It retains the original assessment on every outcome. Calibrated
uncertainty release remains disabled. Run `make phase113 PHASE113_WORKERS=4`
to reproduce the [readiness report](benchmarks/v11_3/report.json).

### Transit characterization

[Phase 12](docs/characterization.md) derives transit durations, duty fraction
and contact times for requested orbital cycles from the deterministic fit.
Use `characterize_transit` or `characterize_candidates` with optional
experimental inference. Run `make -s phase12` to reproduce the offline
[paired benchmark](benchmarks/v12/report.json). Timing errors remain
uncalibrated.

### Event timing and ephemeris refinement

[Phase 12.1](docs/ephemeris.md) measures individual transit centers,
fits a second linear ephemeris and retains observed-minus-calculated
residuals and reliability flags. Use `refine_ephemeris` with the original
normalized curve and a Phase 12 characterization. Run `make phase121`
for the [offline validation](benchmarks/v12_1/report.json). Timing
intervals remain experimental. Automatic scheduling is disabled.

### Event-balanced transit profiles

[Phase 13](docs/transit-profiles.md) measures the signed central flux
deficit of a phase-folded candidate. `profile_transit` and
`profile_candidates` retain the original fold alongside an optional
timing-refined comparison. Each supported event contributes equal weight.
Depth errors are experimental. Run `make phase13` to reproduce the
[offline benchmark](benchmarks/v13/report.json).

### Adaptive profiles and uncertainty comparisons

[Phase 13.1](docs/adaptive-profiles.md) adds the opt-in
`adaptive_profile` entry point. It preserves the original profile and
compares cadence-aware windows, exposure weighting, event aggregation
and four uncertainty estimators. Run `make phase131` to reproduce the
[offline comparison](benchmarks/v13_1/report.json). No interval is
certified for automatic use.

### Candidate review

[Phase 14](docs/priority.md) adds `prioritize_candidates` for a single
blind search. It preserves every association, links measurements to their
sources and explains score contributions, review flags and abstentions.
Run `make phase14` to reproduce the [70-search audit](benchmarks/v14/report.json).
No candidate in that audit reached the follow-up queue. Use the results
for manual inspection only.

### Reliability-aware review

[Phase 14.1](docs/review.md) adds `review_candidates` for human review.
It retains the Phase 14 result alongside each new decision and separates
two-event signals, competing periods and ordinary follow-up. Run
`make phase141` to reproduce the [paired audit](benchmarks/v14_1/report.json).
The follow-up completeness target remains unmet. No route confirms a planet.

### Follow-up eligibility and timing recovery

[Phase 14.2](docs/eligibility.md) adds `assess_follow_up` to evaluate
alternative measurements in the existing review order. Use
`recover_timing` for separate period and epoch experiments and
`timing_alignment` to compare against a known reference. The original
review and ephemeris remain unchanged. Run `make phase142` to reproduce
the [offline audit](benchmarks/v14_2/report.json). Decisions are for
human follow-up only.

### Iterative search for multiple transit signals

[Phase 15](docs/multisignal.md) adds the opt-in `search_system` engine
entry point. Start with normalized photometry and exposure metadata.
Each pass records the full review, links to earlier signals, residual
diagnostics and the reason for stopping. Run `make phase15` for the
[offline benchmark](benchmarks/v15/report.json). Complete-system
selection remains below target. Treat the output as a human review aid.

### Adaptive system recovery

[Phase 15.1](docs/system-recovery.md) adds `recover_system` for a saved
Phase 15 result and `search_adaptive` for a fresh normalized curve.
It preserves the original selections and separately measures weak,
repeatable events, removal support and follow-up eligibility. Use
`make phase151` for the full paired benchmark or `make phase151-report
PHASE151_DIR=benchmarks/v15_1` to rebuild the pinned audit offline.

### Shape-aware discovery and depth transfer

[Phase 15.2](docs/discovery.md) adds an optional exposure-integrated
search on the original light curve and the last accepted residual.
`discover_transits` retains the Phase 15.1 selections and records additional
review candidates separately. Run `make phase152` for the paired experiment
or `make phase152-report PHASE152_DIR=benchmarks/v15_2` to rebuild the
pinned report. No search result automatically triggers follow-up.

### Weak signals and residual calibration

[Phase 15.3](docs/weak.md) adds the opt-in `search_weak` experiment.
It compares masked and model-corrected residuals and measures how much
of a shallow transit survives preprocessing and primary subtraction.
Its review list has no follow-up or production removal authority.
Use `make phase153` for the offline experiment and
`make phase153-report PHASE153_DIR=benchmarks/v15_3` for the pinned audit.

### End-to-end scientific pipeline

[Phase 16](docs/science.md) runs the established search from local FITS
products through candidate review. The example uses a bundled Kepler
observation. To process multiple quarters or sectors of the same target,
pass their paths as additional positional arguments.

```python
from pathlib import Path

from heimdall.core import ExecutionProfile, ScienceConfig
from heimdall.worker import run_science, save_science

config = ScienceConfig(ExecutionProfile.STANDARD)
source = Path("tests/fixtures/kepler/kplr010666592-2009259160929_llc.fits")
result = run_science(source, config=config)
print(result.state, result.signals, result.limitations)
save_science(result, Path("benchmarks/cache/example16.json"))
```

Use `make phase16` to rerun the offline study and
`make phase16-report PHASE16_DIR=benchmarks/v16` to rebuild the pinned
readiness report. The default profile keeps weak-signal experiments
and Bayesian sampling disabled.

## Phase 16.1 validation

Run `make phase161` for the offline Kepler and TESS study. Use
`make phase161-resume` to reuse verified trials after an interruption.
The [validation guide](docs/validation-study.md) explains the independent
splits, larger study budgets and uncertainty diagnostics. The
[offline report](benchmarks/v16_1/report.md) records the evidence behind
each decision. Automatic release remains disabled.

## Phase 16.2 validation campaigns

Use `make phase162` for balanced regression trials or `make phase162-pilot`
for the independent archive and inference pilot. Both commands resume
completed work and leave the final holdout sealed. The [campaign guide](docs/certification.md)
describes populations, costs and interpretation. See the
[offline results](benchmarks/v16_2/offline/report.md) and
[pilot results](benchmarks/v16_2/pilot/report.md) for separate engineering
and scientific readiness decisions.
