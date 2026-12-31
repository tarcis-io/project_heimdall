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
