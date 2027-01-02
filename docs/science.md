# Phase 16 · End-to-end scientific runs

The scientific pipeline starts with one or more FITS products for a single
target. It returns an immutable review record. It does not confirm planets,
publish results, or schedule observations. Phase 17 is deferred.

## Entry points and reuse

```python
import json
from pathlib import Path

from heimdall.core import ExecutionProfile, ScienceConfig
from heimdall.engine import SciencePipeline
from heimdall.worker import load_science, read_fits, run_science, save_science

source = Path("tests/fixtures/kepler/kplr010666592-2009259160929_llc.fits")
cache = Path("benchmarks/cache/science")
standard = ScienceConfig()
result = run_science(source, config=standard, cache=cache)
for signal in result.signals:
    print(signal.candidate.period_days, signal.priority, signal.follow_up)
    for stage in result.stages:
        if stage.name == "adaptive_profile" and stage.pass_number == signal.pass_number:
            profiles = json.loads(stage.evidence)
            if signal.rank <= len(profiles):
                print(profiles[signal.rank - 1]["depth_ppm"])

save_science(result, cache / "review.json")
assert load_science(cache / "review.json", standard) == result

# Reuse the same quality selection and segmentation with another search budget.
prepared = SciencePipeline(standard).prepare(read_fits(source))
screen = SciencePipeline(ScienceConfig(ExecutionProfile.FAST)).run(prepared)
```

The worker accepts additional paths positionally. It verifies FITS metadata
and checksums through the existing adapter. File system errors and unreadable
products are reported by the adapter before the engine has a target.
Applications with decoded observations can call `SciencePipeline.run`
directly. The engine requires compatible targets, flux columns and disjoint
time segments. The same snapshot can be reused when preparation settings
and normalized arrays match. Keep the original source files for a rerun.

## Profiles and effective configuration

| Profile | Execution |
| --- | --- |
| `FAST` | One window of one day, one pass, one refined candidate, no expanded search or physical parameter profiling |
| `STANDARD` | Established multiscale search, residual safeguards, adaptive recovery and deterministic characterization |
| `DEEP` | Adds the Phase 11.3 inference strategy for each modeled candidate, including residual passes |
| `EXPERIMENTAL` | Adds separate Phase 15.3 diagnostics and optionally calibrated Phase 15.2 morphology |
| `VALIDATION` | Uses the standard algorithms with a distinct configuration identity for paired benchmark runs |

The default `ScienceConfig` embeds the existing search, physical model,
assessment, refinement, vetting, inference, timing, profile, recovery and
priority configurations. `preparation` holds the quality mask, gap threshold
and segment policy. Median normalization, biweight detrending and the
Phase 6 noise estimator retain their established implementations.
`search.windows` sets the detrending scales, `noise_hours` sets the noise
durations, and `cycles` selects prediction cycles. The configuration manifest
includes sampler, assessment, bootstrap and timing seeds. Configure the
initial refinement budget and `search.candidates_per_pass` together.
Alternative branches can expand their rank budget. FAST enforces its caps
at construction. DEEP can be computationally expensive.

```python
import json
from pathlib import Path

from heimdall.core import (
    CombinedCalibration,
    ExecutionProfile,
    MorphologySearchConfig,
    ScienceConfig,
    WeakCalibration,
    WeakSearchConfig,
)

root = Path("benchmarks")
shape = json.loads((root / "v15_2/calibration.json").read_text())
weak = json.loads((root / "v15_3/calibration.json").read_text())
experimental = ScienceConfig(
    ExecutionProfile.EXPERIMENTAL,
    morphology=CombinedCalibration(MorphologySearchConfig(), tuple(shape)),
    weak=WeakCalibration(
        WeakSearchConfig(), tuple(weak["maxima"]), tuple(weak["residual"])
    ),
)
```

The optional searches write their own evidence. They cannot change the
baseline candidates, authorize more removals or create follow-up eligibility.
Without weak calibration, only the raw maximum is available. Mixed exposures
skip the single-exposure weak path. Existing synthetic calibration has
limited applicability to native variability. See the [Phase 15.2](discovery.md)
and [Phase 15.3](weak.md) reports before interpreting these scores.

## Evidence and failure handling

A run contains the configuration, environment, observation summaries,
stage history, selected signals and scientific limitations. In memory,
structured metadata and evidence are immutable canonical JSON strings.
The [example snapshot](../benchmarks/v16/example.json) shows their expanded
on-disk form. Periods are days, epochs BJD TDB, durations hours, candidate
depths dimensionless, and profile depth summaries ppm.

The journal records the actual pass sequence, including searches that
produced no selections. Detrending and noise share one timed operation.
Each detected group retains its strongest peak, score and harmonic label.
The per-candidate stages retain refinement reliability, diagnostic findings,
physical parameters and constraints, inference failures or parameter summaries,
contact predictions, timing states, profile bins and intervals. Priority
rows carry their original one-based rank even after sorting. A promoted
blind rank can lack a fitted profile. Use the signal's pass number and rank
to locate evidence. Iteration and branch numbers describe the search path.

| State | Interpretation |
| --- | --- |
| `invalid_input` | Quality filtering or normalization rejected the observations |
| `insufficient_support` | The normalized data failed the minimum count or span check |
| `no_supported_signal` | Search completed without a retained baseline candidate |
| `numerical_failure` | An input constraint or numerical error interrupted the search before selection completed |
| `limited` | Selected signals exist with scientific caveats or a later operation failed |

Physical fit status, posterior availability and timing calibration remain
separate. A physical fit may reach its iteration limit while the blind
evidence remains useful. DEEP records failed diagnostics and continues
deterministic characterization when sampling is unavailable. Journal
entries preceding failed stages survive. If adaptive recovery fails after
the primary search returns, the original selections survive. If an earlier
pass is interrupted, inspect the recorded stage evidence before rerunning.
An empty result with skipped or failed stages does not establish absence
of transits. All measured candidates carry an uncertainty warning.
Follow-up flags denote human review eligibility only.

## Provenance and persistence

The configuration and scientific result have independent SHA-256
fingerprints. Source metadata includes the archive digest and a digest of
the actual rows, so injections sharing a filename remain distinct. Each
stage links to the preceding evidence fingerprint. The normalized and
residual array digests identify the data entering the search. Timing
fields are excluded from scientific identity. The snapshot checksum covers
telemetry too. Parent iteration and recovery timings include nested passes,
so summing all durations double-counts work.

The worker publishes JSON with an atomic file replacement. The reader
checks schema, checksum, stage history, scientific identity and optional
expected configuration. Use the checksum to detect accidental corruption.
It provides no proof of authorship. Result caching keys include runtime
versions, input content and effective settings. Invalid runs, numerical
failures and partial runs containing failed stages are not cached. A cache
hit returns the original telemetry. Bump the schema or algorithm version
when changing scientific semantics and invalidate development caches after
unversioned code edits. The summary omits raw cadence arrays, full
periodograms and chain draws. The original individual stage APIs remain
available for these data.

## Validation protocol

```sh
make phase16 PHASE16_WORKERS=3
make phase16-report PHASE16_DIR=benchmarks/v16
make check
```

The first command runs the [case plan](../benchmarks/v16/plan.json)
offline and stores new results in `benchmarks/cache/phase16`. Each case
runs in an isolated process. Runtime includes input preparation and the
integrated analysis, excluding snapshot checks and the independent replay.
Peak resident memory is a process high-water mark. The second command
verifies the [frozen inputs](../benchmarks/v16/baseline.sha256) and rebuilds
the [report](../benchmarks/v16/report.json) and
[effective configuration](../benchmarks/v16/configuration.json) from the
[ledger](../benchmarks/v16/trials.jsonl). Results vary with software versions
and hardware. Runtime is expected to vary on identical scientific runs.

The scorer holds back all catalog ephemerides and injected orbits until
selection is complete. It applies one-to-one matching at 1% period and
half-duration epoch tolerance. A separate observable subset requires
the configured search period range and at least three distinct cycles
with a retained in-transit cadence. This is a minimal sampling check.
It does not establish signal strength. Only generated noise controls
have known absence of transits. Unmatched native signals require review.

## Readiness findings

All 37 searchable cases returned the same ordered candidate periods,
epochs and depths as a direct Phase 15.1 run. The invalid duplicate
observation and the short observation reached their expected stops.
Each run passed a JSON round trip. Four repeated analyses using prepared
observations produced identical scientific fingerprints. No stage raised
an unhandled numerical failure in the scored runs. Physical fits reached
the iteration limit in at least one candidate on nine runs and reported
insufficient support on four. These counts can overlap.

| Population | Cases | Matches | Additional selections |
| --- | ---: | ---: | ---: |
| Single archive products | 9 | 7/16 | 9 |
| Two-sector or two-quarter products | 4 | 12/13 | 0 |
| Injections on real observations | 8 | 10/10 | 5 |
| Generated noise only | 16 | No injected transits | 0 |

Eight single-product catalog periods exceeded 15 days. The remaining
eight references passed the sampling check and seven matched. The paired
observations recovered all references for TOI-125, TOI-270 and Kepler-80,
and two of three for Kepler-24. The median absolute fractional period
error among all matches was 0.0081%. The corresponding duration error
was 12.61%. No generated noise control triggered a selection or follow-up.
With only 16 controls the Wilson 95% upper limit is about 19%. This is
a regression study, not a survey false-alarm calibration.

The injections use 16 Cyg A and pi Men. Each host has a central, grazing,
shallow and near-resonant experiment. The two-planet case repeats the
central primary. All ten injected signals matched. To evaluate depth
intervals, the scorer applies the same adaptive profile estimator to
the isolated injected orbit on the selected pass's actual cadence grid,
holding the blind timing and event windows fixed. The median absolute
error was 21.1 ppm. Nominal 95% intervals covered 6/10 block, 7/10 event,
9/10 hierarchical and 10/10 Student estimates. The small, correlated
sample does not justify choosing a calibration method or promoting a
detector. These are conditional profile-depth checks. They do not measure
Bayesian posterior coverage. The validation profile skips sampling.

The pinned system took a median 6.18 seconds per searchable case and a
maximum 55.43 seconds. The largest worker used 217.46 MiB peak resident
memory. All five integration checks passed. Automatic release remains
disabled and the [Phase 15.3 limitations](weak.md) remain in force.
