# Architecture and data contracts

Heimdall ships as one Python distribution. The service prepares requests and
the worker runs them synchronously in memory. Hosting them in separate
processes would require a transport adapter.

## Package boundaries

| Package | Responsibility | Allowed sibling imports |
| --- | --- | --- |
| core | Immutable domain objects, provenance, settings and errors | None |
| engine | Filter, segment, normalize and detrend observations, characterize noise, compose stages and call a detector | core |
| service | Prepare inputs and assign request IDs | core, optionally engine |
| worker | Acquire archive products, execute pipelines and track job state | core, engine |

Import sibling symbols from the package's public exports, for example
`from heimdall.core import Target`. Use relative imports for local implementation
details. Keep the root initializer free of package imports. The architecture
suite checks static imports, including relative and nested imports, for cycles
and boundary violations. It cannot inspect dynamic imports or attribute access.

Core uses only the standard library. The engine uses NumPy for storage.
SciPy provides quadrature and optimization. Astropy supports transit searches.
Keep HTTP, queues and persistence in service or worker adapters.

## Observation conventions

The [archive adapters](ingestion.md) produce `RawObservation` in native flux
units. `engine.preprocess` returns a `QualityReport` referencing those rows.
`engine.normalize(report, ...)` produces a `NormalizedLightCurve`. Its `curve`
uses the conventions below. Its `segments` retain the input reports, row
indices and scales for [each segment](ingestion.md#normalization-and-segmentation).
Pass `result.curve` to `create_request` as usual. It carries the same immutable
`NormalizationMetadata` as `result.metadata`, including the source reports.
Requests reject a target that differs from the observations. Plain light
curves remain supported with `normalization=None`.

| Field | Convention |
| --- | --- |
| Target | Pair a mission with a nonblank catalog ID string. Use TIC for TESS and KIC for Kepler. |
| Times and candidate epoch | Full BJD in days on the TDB time scale. Restore any source offset before submission. |
| Flux | Dimensionless relative flux with a baseline of one. |
| Uncertainties | Optional finite, strictly positive per-sample standard errors in the same units as flux. |
| Quality | Optional unsigned 64-bit integer masks. Preserve flags for later interpretation. |
| Candidate period and depth | Finite positive period in days and fractional depth in (0, 1]. |

Use `service.prepare_curve(times, fluxes, uncertainties=..., quality=...)` to
snapshot iterables into aligned tuples. Times must be strictly increasing
after conversion to double precision. Omit missing rows, retain time gaps,
and pass None for unavailable optional columns. Resolve duplicate timestamps
upstream. Flux and timestamps must be finite. No sorting, normalization,
interpolation or unit inference happens here. Catalog IDs retain leading
zeros and lose surrounding whitespace.

## Numerical storage

The engine converts a validated LightCurve into a NumericalCurve once at
pipeline entry. All present columns are contiguous one-dimensional NumPy arrays
of equal length. Times, fluxes and uncertainties use float64. Flags use uint64.
The original tuple snapshot stays on the request. Each column uses an
immutable byte buffer. Reading a column returns a new NumPy view that shares
those bytes. Changing a view’s shape cannot affect another stage.
The conversion allocates a temporary array per column. Budget eight bytes per
sample per retained numerical column in addition to the domain object.

Stages and detectors can inspect `curve.segments` on the numerical snapshot.
This tuple is empty for plain input. For normalized inputs, use
`curve.fluxes[segment.start:segment.stop]` to stay within one baseline.
The underlying `segment.report.observation` provides the target, product,
exposure and original quality data. Reports are shared by reference, so
the raw observations remain in memory during processing.

Return the same snapshot or use `curve.with_fluxes(values)` for aligned flux
replacement. This checks length and finiteness and shares immutable times,
uncertainties, flags and metadata. Use it only when uncertainties remain valid.
The pipeline rejects a stage that changes or drops normalization metadata.
A reconstructed `LightCurve` with metadata must match the original timestamps
and flags and cover all retained rows. Perform row selection before normalization.

The optional [detrending stage](detrending.md) uses
`NumericalCurve.remove_trend` to scale both flux and errors. It appends an
immutable `TrendEstimate` to the curve. Later stages must preserve this history.
The detector receives the processed curve and the pipeline returns the history
in `AnalysisResult.detrending`. No stages are enabled implicitly.

## Submission and reproducibility

1. Identify the exact input product with `DataProvenance(source, revision)`.
   The caller supplies a stable source identifier and immutable revision.
   Heimdall does not retrieve or verify the upstream product.
2. Call `service.create_request(target, curve, config, provenance)` once.
   For multiple products, provide a collection identifier as request provenance.
   Execution metadata separately records the contributing products in time
   order, with duplicates removed.
   The request config specifies the detector name, version, optional unsigned
   64-bit seed and any required parameters. Parameters are sorted string
   key/value pairs with unique, nonblank keys. Parameter keys retain
   their case after trimming. Algorithm names are trimmed and lowercased.
   Versions are trimmed and compared exactly.
3. Supply an `engine.Detector` and optional ordered `engine.CurveStage` objects
   to `engine.Pipeline`. Each component exposes its resolved `AnalysisConfig` as
   `config`. Its `config.identity` contains the algorithm name and version.
   Bind defaults and any random seed before execution. The pipeline rejects
   mismatched detector identity, explicit seed or parameter values before
   running stages. Components must keep their configuration stable during a run.
4. Call `worker.Job(request).run(pipeline)`. Each stage takes and returns a
   NumericalCurve. A detector can implement `detect(curve)` and return a tuple
   of TransitCandidate objects. An empty tuple is successful. When a detector
   implements `ContextDetector`, the pipeline calls `search(context)` once
   with the final curve, optional noise report and source revisions. It stores
   the returned `DetectionResult` in `result.detection` and exposes the same
   candidates through `result.candidates`. Legacy results leave detection unset.
5. Inspect `result.config` for the request and `result.execution.pipeline`
   for the effective detector and ordered stage configurations, including
   defaults. The result preserves the target, job ID and data provenance.
   `result.execution.pipeline.normalization` records the baseline algorithm,
   version and warning thresholds, or None for plain inputs.
   `result.execution.sources` lists the contributing product revisions or
   the original request provenance for a plain curve.
   Execution metadata records Heimdall, Python and NumPy versions. Component
   identities are self-reported. Keep the corresponding source revision and
   lockfile with experiments for replay.

The detector and stage protocols live in engine so core stays independent of
NumPy. The fixtures in `tests/conftest.py` exercise both empty and populated
results. Parameterize the detector fixture with new implementations and supply
a matching analysis fixture to reuse `tests/contracts`. Use deterministic
settings for these replay tests.

## Job lifecycle

| Current state | Permitted next states |
| --- | --- |
| Pending | Running, cancelled |
| Running | Succeeded, failed, pending on a retryable error with attempts left |
| Succeeded, failed, cancelled | None |

Job is synchronous and single-owner. Cancellation is allowed only while
pending, including between attempts. Calling `cancel()` during a run raises
`InvalidTransition` without interrupting the active computation. Status and attempt count are read-only. A run increments
the count only after entering running. On `RetryableError`, retry the same job
only if it returned to pending. The default limit is three total attempts,
configurable with `Job(request, max_attempts=...)`. Exhaustion or any other
ordinary execution exception marks the job failed. The original exception
propagates. There is no automatic retry scheduling or durable state.

## Configuration and logs

Configure each hosting process once at startup. For example, a command-line
host can use the following setup.

```python
import logging
import os

from heimdall.core import Settings

logging.basicConfig()
Settings.from_env(os.environ).configure_logging()
```

`HEIMDALL_LOG_LEVEL` accepts DEBUG, INFO (default), WARNING, ERROR and CRITICAL.
Settings changes the heimdall logger level only when explicitly applied.
Service and worker records carry a `job_id` field for correlation. Configure
the host formatter to include it. Keep raw observation arrays out of logs.

## Time-aware stages

The engine dispatches local windows to either a flux-only estimator or a
[time-aware estimator](detrending.md#time-aware-local-regression). Numerical
arrays and multi-scale execution stay in the engine. Core stores immutable
per-cadence model diagnostics in `TrendEstimate` using standard-library types.
The single-curve pipeline remains unchanged. Multi-scale evaluation is an
explicit engine operation that returns independent curves. The benchmark
runners use the worker's existing checksum-verified archive adapter.

## Noise reports

The optional pipeline `noise` component observes the final numerical curve
after all stages and before the injected detector. It returns a separate
[noise report](noise.md) and leaves the curve, measurement errors and detector
contract unchanged. Core defines immutable `NoiseReport`, `SegmentNoise` and
`DurationNoise` records. The engine computes statistics. The pipeline stores
the component configuration in `ExecutionMetadata.pipeline.noise` and the
report in `AnalysisResult.noise`. Both fields default to `None`.

## Comparing detrending configurations

`engine.evaluate_detrending` accepts one original snapshot and strategy
templates. It reuses `detrend_scales` and `NoiseCharacterizer`. Frozen engine
results retain numerical snapshots. Core owns immutable support, alignment,
local and lag diagnostics. Only the benchmark package knows injected profiles,
scores recovery or computes the Pareto frontier. Service and worker contracts
are unchanged. See [Phase 6.1](noise-aware.md).


## Periodic detection

Core owns immutable search settings, periodograms and results. Engine owns
the search protocols, numerical grids and [Astropy BLS adapter](detection.md).
The worker continues to load observations and run the pipeline. Catalog
ephemerides, injection models and scoring live in benchmarks. Service and
worker have no dependency on the concrete detector implementation.

### Diagnostic ranking

`engine.rank_scales` consumes a detrending evaluation and a BLS detector.
It returns a frozen `core.RankedSearch` with original searches and grouped
peak measurements. Each member references its input by scale index, retains
both original and refined peaks, and carries the window width. Use
`engine.associate` to compare ranking settings on the same measured peaks.
The benchmark layer owns trial generation and injection truth. Core's
`EmpiricalNull` only consumes full-search maxima. See the
[calibration guide](ranking.md) for the assumptions and limits.

### Candidate handoff and empirical calibration

Core owns immutable candidate budgets, handoffs and versioned calibration
profiles. The engine records one fitted epoch per period alongside power
so downstream experiments can diagnose losses before peak retention.
`CandidateHandoff` references the complete ranked search. Consumers should
keep its corresponding detrending evaluation for scale lookup. Synthetic
truth, block resampling, scoring and population summaries remain in
benchmarks. See the [Phase 7.2 contract](readiness.md).

### Candidate refinement

Core's immutable refinement records preserve settings, the blind handoff,
window boundaries, baseline coefficients, measurements and failure states.
The engine's `RefinementContext` ties the handoff to the original normalized
curve. `refine_candidates` accepts a `CandidateRefiner` implementation and
limits the number of groups before fitting. The default `BoxRefiner` never
modifies the detection result. `reconstructed_curve` replays stored trends
into a new numerical snapshot. No stage consumes the residuals of another
candidate. See the [Phase 8 guide](refinement.md) for support, convergence
and statistical limitations. The service and worker contracts are unchanged.

The [Phase 8.1 quality assessment](refinement-quality.md) attaches immutable
core records to each refinement. Engine validation uses only the original
curve and the group's own fits. A parameter fallback leaves the handoff
intact. Archive truth and acceptance checks stay in benchmarks.

### Diagnostic vetting

The [Phase 9 API](vetting.md) consumes the normalized snapshot and the
immutable refinement result. Public evidence types and interval profiles
live in core. Engine checks share local measurements, and optional checks
receive immutable diagnostics. The result references the original handoff
and group order. No diagnostic changes candidate selection. Benchmark
code alone uses injection truth, catalog labels, residual resampling and
calibration splits. The service and worker interfaces are unchanged.

### Vetting calibration

The [Phase 9.1 procedure](vetting-calibration.md) shares the Phase 9 scan
between diagnostics and calibration. Core records retain signed event
measurements, competing phase hypotheses, immutable domains and empirical
null maxima. Engine computes the statistics, with no file access or
catalog labels. A profile is applied explicitly and cannot alter a
handoff. Benchmark code manages simulations, archival snapshots, profile
serialization and validation. Per-candidate diagnostics have no access
to the flux residuals of other candidates.

### Physical transit modeling

[Phase 10](modeling.md) keeps immutable geometry, fixed photometric inputs,
optimizer settings and results in core. The engine supplies a `TransitModel`
protocol, an annular integrator and the local fit. `fit_candidates` reuses
the refinement context validation and consumes the complete vetting result.
It keeps the vetting object and appends one fit per input in order, including
unsuccessful fits. Neither adapter depends on the optimizer or its array types.

### Parameter reliability

[Phase 10.1](modeling-quality.md) shares the original local-window preparation,
physical objective and solution construction with Phase 10. The engine
owns coordinate transforms, optimization, profile scans, resampling and
reliability assessment. Core owns immutable settings, diagnostic records and
states. The worker validates both Kepler cadence modes when reading local
FITS products. Each assessment retains its input candidate and the complete
vetting handoff remains available in the aggregate result.

### Bayesian inference

[Phase 11](inference.md) consumes a Phase 10.1 assessment and the original
normalized snapshot. Immutable contracts in `core.inference` contain only
standard-library values. The numerical target, independent-chain kernels,
diagnostics and summaries live in `engine.inference`. Its only external
numerical dependencies are NumPy and SciPy. The sampler protocol accepts a
log-density callable and an independent seed per chain. Callers may provide
a mutable mapping for complete-chain checkpoints. Persistent storage remains
the caller's responsibility. No sampler runs by default in the service or
worker.

[Phase 11.1](population-inference.md) keeps the population sampler opt-in.
The immutable settings, regional fits, mixing diagnostics and reliability
dimensions live in `core.inference_quality`. The engine consumes the same
normalized snapshot and assessment as Phase 11. All FITS access stays
outside the engine. The benchmark passes observations through the worker
adapter and records results independently of the service and worker.

[Phase 11.2](umbrella-inference.md) defines immutable window settings and
posterior evidence in `core.inference_geometry`. The window sampler and
stationary overlap calculation belong to `engine.inference`. Callers can
supply a checkpoint directory for numerical state. Only the benchmark
imports the optional nested-sampling package. FITS ingestion, service
requests, worker jobs and earlier inference entry points are unchanged.

[Phase 11.3](inference-strategies.md) adds immutable strategy and result
contracts in `core.inference_strategy`. The engine selects and executes
MCMC methods and validates independent posterior evidence through the
`NestedBackend` protocol. Only the benchmark adapter imports dynesty.
The service and worker do not start inference implicitly. The existing
Phase 11, 11.1 and 11.2 interfaces remain available for direct comparisons.

[Phase 12](characterization.md) keeps immutable prediction contracts in
`core.characterization` and contact geometry in `engine.characterization`.
The engine takes an existing assessment and optionally attaches a
Phase 11.3 result for the same object. Only the deterministic assessment
and requested cycles enter the prediction function. The batch wrapper
retains the vetting result and candidate order. Neither interface starts
a sampler, reads files or depends on the service or worker.

[Phase 12.1](ephemeris.md) defines immutable timing contracts in
`core.ephemeris`. The `engine.ephemeris` package separates template
measurement, robust timing regression, scale calibration and integration.
It accepts replaceable estimators through structural protocols.
The input characterization remains available unchanged. The engine
does not read calibration artifacts, invoke inference or access FITS
files. Only the benchmark runner assembles the archive cohorts.

[Phase 13](transit-profiles.md) adds immutable profile, bin, event,
parameter and timing-comparison contracts in `core.profiles`.
`engine.profiles` receives the original normalized curve and an existing
characterization. Its primary fold depends only on the curve, deterministic
evidence and profile settings. The optional second fold uses the
caller-supplied ephemeris. No inference, detection, file access or
service invocation occurs in the profile engine. Batch results retain
the original candidate and vetting order.

[Phase 13.1](adaptive-profiles.md) keeps immutable adaptive measurements,
settings and diagnostics in `core.profile_quality`. The original folding
implementation lives in `engine.profiles.folding` and keeps its public
imports. The package separates replaceable numerical strategies, block
resampling and adaptive orchestration. Callers supply a Phase 13 reference
and the original normalized curve. The engine does not read trial files
or start inference. Only the benchmark runner uses archive adapters.

[Phase 14](priority.md) defines frozen review records and policy in
`core.priority`. The pure `engine.priority` entry point joins the supplied
batch by association identity, verifies the links between stages and
returns a separate ordered view. It cannot run a search, change a fitted
candidate, enqueue work or read benchmark labels. The benchmark owns
fixture access, truth matching and readiness reporting.

[Phase 14.1](review.md) adds frozen evidence, severity and routing records
and the structural `ReviewStrategy` protocol in `core.review`.
`engine.review` derives review evidence from a Phase 14 result and
applies the supplied strategy. It keeps references to the original rows
and scientific measurements. Strategy implementations receive no truth
labels or archive access. The benchmark runner owns simulation, fixture
access and scoring against injected truth. Service and worker boundaries
remain unchanged.

[Phase 14.2](eligibility.md) separates immutable eligibility and timing
contracts in `core.eligibility` and `core.timing_recovery`. The pure
`engine.eligibility` module consumes a scientific review. The optional
`engine.timing_recovery` module estimates exposure-integrated centers
and delegates the joint linear fit to the existing robust ephemeris
estimator. Neither module changes ranks, starts inference or reads files.
The benchmark layer owns target selection, truth matching and acceptance
gates. The worker remains responsible for decoding observation products.

[Phase 15](multisignal.md) adds immutable search settings, associations,
residuals and iteration records in `core.multisignal`. The
`engine.multisignal` package owns the bounded loop. Search, selection,
event association, removal and stopping each have a strategy protocol.
Each accepted residual becomes a new normalized input. The original
observation, source row mapping and earlier assessments remain accessible.
Benchmark code alone reads catalog labels and evaluates recovery. FITS
decoding stays in the worker. The service has no new execution path.

[Phase 15.1](system-recovery.md) uses frozen contracts in
`core.system_recovery`. Inside `engine.multisignal`, `support` measures
evidence and independent original-curve contrasts, `exploration`
evaluates bounded residual alternatives, and `recovery` combines their
proposals with the preserved Phase 15 selections. A detection-only
proposal cannot initiate a removal through the default support strategy.
The result retains its baseline, so previous signal positions, residual
snapshots and follow-up decisions remain accessible. The benchmark
layer owns all reference matching, star splits and fixture loading.
Service and worker imports are unchanged.

[Phase 15.2](discovery.md) defines immutable shape, calibration and
discovery records in `core.morphology_detection` and transfer measurements
in `core.signal_transfer`. The numerical templates and folded search
live under `engine.detection`. The `engine.discovery` module joins
their evidence with the Phase 15.1 result and checks the original curve.
`engine.multisignal.preservation` fits simultaneous conditional depths
and evaluates matched sets of cadences. Only the benchmark layer uses
reference timing and counterfactual injections. The worker still decodes
FITS products. There is no automatic removal or service submission from
a complementary detection.

[Phase 15.3](weak.md) keeps weak-search evidence and empirical calibration
in immutable `core.weak` records. The `engine.weak_depth` module estimates
noise and fits conditional depths. The `engine.weak` module maintains a
bounded list of scratch models and calibrates review decisions. It accepts
a numerical curve and an exposure in seconds. It never mutates the curve,
the Phase 15.2 discovery result or the processing pipeline. Benchmark code
loads observations through the worker and owns the injected ephemerides,
paired controls, one-to-one scoring and reporting. No service or worker
behavior changes.

## Phase 16 scientific execution

The existing `Pipeline` and worker `Job` contracts still serve the
single-detector API. [SciencePipeline](science.md) is the separate
observation-to-review entry point. It has no dependency on the service,
worker, benchmark code or reference catalogs.

- `core.science` owns the immutable settings hierarchy, states, stage
  records, selected signals and portable run contract. It uses the
  standard library and existing core records.
- `engine.science` accepts decoded observations or a prepared normalized
  input. A new journal belongs to each call. The Phase 15 search and
  recovery functions still own selection, stopping, signal association,
  residual generation and rollback.
- `engine.science_pass` implements the residual search protocol. It calls
  each established algorithm in dependency order. Candidate rank and
  pass number identify evidence even when a residual branch revisits
  an earlier iteration. Predictions and sampler evidence remain separate.
- `worker.science` handles FITS paths, validated snapshot loading, atomic
  publication and exact-key local result reuse. Paths and cache policy
  stay outside the numerical engine.
- `benchmarks.science_inputs`, `science_trials` and `science_report` own
  the injection recipes, references, direct baseline comparison and
  scoring. No scoring thresholds are used to promote scientific results.

The service API and its imports are unchanged. The architecture tests
check all new Python modules and the public imports between packages.

### Phase 16.1 offline validation

Core defines immutable interval measurements and split labels. Engine
fits calibration scales and checks applicability. Worker publishes
content-addressed JSON checkpoints. The benchmark owns the labeled data,
population design, process pool and downstream scoring. Neither the
production pipeline nor the service imports the study or its reference
catalogs. The experimental observer temporarily wraps functions in an
isolated worker process to retain search, fit and inference results for
scoring. Never run this observer in a threaded service. The standard
pipeline and its journal remain unchanged.

### Phase 16.2 certification

Core owns the immutable `PopulationGoal` and `Detectability` records. Engine
computes sensitivity from aligned numerical arrays. Worker reuses the
existing MAST adapter and atomic checkpoint primitive. Service has no
dependency on reference labels or calibration experiments.

The `benchmarks.certify_*` modules own the experiment. Input construction
and inference run independently. The campaign reuses the frozen Phase 16.1
scorer with a process-local input factory and periodogram observer.
Capture ends before sensitivity and attribution are calculated. A report
can be regenerated from the manifest and trial ledgers without invoking
transit search or sampling. Validation code cannot promote a production
strategy. The scientific baseline is checked before executing trials.
