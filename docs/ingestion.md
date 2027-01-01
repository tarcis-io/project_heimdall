# Archive ingestion, quality filtering and normalization

The worker reads one official [TESS SPOC](https://outerspace.stsci.edu/spaces/TESS/pages/16712852/2.1%2BLevels%2Bof%2Bdata%2Bprocessing)
two-minute sector or [Kepler DR25](https://archive.stsci.edu/kepler/release_notes/release_notes25/KSCI-19065-001DRN25.pdf)
long-cadence quarter or short-cadence month per product. Kepler discovery
still selects long cadence. Use `read_fits` on a local short-cadence file.
Downloading is optional. The engine works
offline and keeps each product separate.

## Acquire observations

Run the following from an installed environment with archive access.

```python
from pathlib import Path

from heimdall.core import Mission, Target
from heimdall.engine import preprocess
from heimdall.worker import fetch_product, search_products

target = Target(Mission.TESS, "100100827")
for product in search_products(target, sector=2):
    raw = fetch_product(product, Path("benchmarks/cache"))
    report = preprocess(raw)
    print(raw.provenance, report.retained, report.rejected_by_reason)
    for segment in report.segments:
        rows = report.rows(segment)
        print(rows[0].time_bjd_tdb, rows[-1].time_bjd_tdb, len(rows))
```

For Kepler, use `search_products(Target(Mission.KEPLER, "10666592"))`.
Search reads the public MAST mission directory and filters filenames by
target and product type. TESS requires an explicit sector. An absent target
directory returns an empty tuple. A transient network failure raises
`RetryableError`. No login or archive call is required for local FITS files.

```python
from pathlib import Path

from heimdall.core import FluxColumn
from heimdall.engine import preprocess
from heimdall.worker import read_fits

path = Path("benchmarks/cache/kplr010666592-2009259160929_llc.fits")
raw = read_fits(path, flux=FluxColumn.SAP)
report = preprocess(raw, gap_factor=5.0)
```

Both readers default to PDCSAP. SAP selects the matching SAP uncertainty
column. Neither reader substitutes another flux product. A missing error
column produces None. The worker checks mission, ID, cadence, release or
pipeline, time metadata, flux units, file length and available FITS checksums.
It adds the header BJD reference once to the archived TDB times, preserving
invalid measurements until filtering. Exposure per sample is estimated as
TIMEDEL × DEADC in seconds. It excludes readout and other dead time.

Original bytes are cached by archive filename after validation. Provenance
stores the archive URL or local basename and SHA-256 digest. Pass
`expected_sha256` to `fetch_product` to pin a revision. An unexpected revision
or invalid cached product raises `InvalidInput`. Inspect it and select a fresh
cache directory to download a replacement.

## Selection and diagnostics

The first applicable rejection reason wins, in this order.

1. Nonfinite time.
2. Nonfinite flux.
3. Present uncertainty that is nonfinite or nonpositive.
4. Negative quality or a flag selected by the mission mask.
5. Duplicate full BJD timestamp after the first usable row in file order.

The v1 masks follow [Lightkurve's default bit selections](https://github.com/lightkurve/lightkurve/blob/main/src/lightkurve/utils.py).
TESS uses 17087 on QUALITY and Kepler uses 1130799 on SAP_QUALITY.
Override with `quality_mask`. Zero disables bit rejection. The report records
the chosen mask and gap factor. No clipping or interpolation occurs.

Each segment contains chronological, zero-based indices into the original
rows. Split when successive retained timestamps differ by more than five
nominal cadences by default. The report includes the original observation,
one rejection reason or None per row, per-reason counts, the retained count,
and these time diagnostics.

| Field | Definition |
| --- | --- |
| `baseline_days` | Last retained timestamp minus first |
| `coverage_days` | Union of nominal cadence windows, including the final sample |
| `exposure_days` | Retained count times estimated live exposure per sample |
| `median_cadence_seconds` | Median spacing of retained times, including gaps |
| `gaps_days` | Time between retained samples across each split |

Use `len(raw.rows)`, `len(report.gaps_days)` and `len(report.segments)` for
the original size, gap count and segment count. Empty selections have no
segments. Fewer than two samples produce no median spacing.

## Normalization and segmentation

The quality report retains flux in electrons per second. Call `normalize`
to create a separate dimensionless `LightCurve` and a map back to those data.

```python
from heimdall.engine import normalize

result = normalize(report)
for segment in result.segments:
    window = slice(segment.start, segment.stop)
    relative_flux = result.curve.fluxes[window]
    print(segment.median_flux, len(relative_flux))
    original_rows = segment.report.rows(segment.source)
```

By default, for each segment defined by `preprocess`, the engine takes the unweighted
median of the retained fluxes. It divides both flux and its standard error
by that median. Errors describe the original measurement uncertainty with
the scale held fixed. They do not include uncertainty in the estimated median.
The engine preserves individual negative fluxes, timestamps and quality flags.
It does no clipping, interpolation, detrending or rebinning.

To experiment with a different **constant** scale, pass a
`NormalizationStrategy` to `normalize(report, strategy=...)`. Implement
`estimate_scale(fluxes: tuple[float, ...]) -> float` and expose an
`AnalysisConfig` as `config`. Each call receives one segment in native units
and must return a finite positive divisor. The engine keeps responsibility for
segment boundaries, chronology, error scaling and provenance. Strategy settings
are combined with the reserved `min_samples` and `min_duration_seconds` policy
keys. The default `MedianNormalization()` keeps the original scale and identity.

Use `segment.normalization_scale` to reverse the transformation with any
strategy. The `median_flux` field always contains the actual native median.
Older records without an explicit applied scale use that median.

Use `normalize(first_report, second_report)` to combine products for the same
target and flux column. The engine orders segments chronologically, retaining
sector and quarter boundaries even for adjacent observations. It never
recomputes a gap threshold or pools the scales of neighboring segments.
Each segment's half-open output interval `[start, stop)` corresponds to
`segment.source.indices` in `segment.report.observation.rows`. The report
also retains the file provenance and selection policy.

A single retained sample with positive flux is preserved and scales to one.
Such a sample provides no independent baseline estimate. Inspect segment
lengths before interpreting normalized values, especially for short segments.
The engine raises `InvalidInput` for an empty selection, a nonpositive or
nonfinite median, overlapping time ranges, or incompatible targets or columns.
Uncertainties may be absent from every retained row. Partial availability
raises an error because the combined curve requires a fully aligned column.

### Segment diagnostics

Inspect `segment.sample_count`, `segment.duration_seconds`, `segment.median_flux`
and `segment.warnings`. Duration is the elapsed time between the first and
last retained cadence centers. A singleton has zero duration. Warnings are
advisory and never change the selected observations, fluxes or uncertainties.

The default policy flags fewer than three samples because a one- or two-point
median cannot resist a single extreme value. The duration check is disabled
by default. The example below illustrates a stricter review policy.

```python
from heimdall.core import SegmentPolicy
from heimdall.engine import normalize

policy = SegmentPolicy(min_samples=6, min_duration_seconds=3600)
result = normalize(report, policy=policy)
for segment in result.segments:
    if segment.warnings:
        print(segment.start, segment.stop, segment.warnings)
```

Both `insufficient_samples` and `insufficient_duration` may apply. Thresholds
are inclusive minima. These are configurable review criteria, not calibrated
limits for transit detection. Even an unflagged segment may be entirely
in transit. Dividing a flat, fully in-transit segment by its own median yields
one and loses the depth relative to the missing out-of-transit baseline.
Use the stored median and original observations for review.

By default, `result.metadata.config` identifies the algorithm as `segment-median` version
`1.0.0` and records both policy values. The normalized curve carries these
details through the [numerical pipeline](architecture.md#numerical-storage).

## Benchmark v1

From the repository root, run the development sample first. Reserve the
evaluation sample for reproducibility checks after settings have been fixed.

```sh
uv run --locked benchmarks/run.py
uv run --locked benchmarks/run.py --split evaluation
```

The equivalent Make targets are `make benchmark` and `make benchmark-evaluation`.
The first run downloads pinned products if absent. Later runs reuse
`benchmarks/cache/`. Use `--cache PATH` to change it. Each line of output is
a JSON report. The runner checks content hashes, sector or quarter, and
reference row, retained and segment counts. It also checks that normalization
preserves the retained count and produces a unit median for every segment.
Reports include native segment medians, the count of singletons, normalization
settings and counts by warning type. The
reference counts are regression baselines from the v1 policy. The [offline regression suite](../tests/fixtures/README.md)
independently checks the development products against their binary records and
frozen row selections without accessing the archive.

[products.json](../benchmarks/v1/products.json) separates targets by star.
The development set contains 16 Cyg A, HAT-P-7, Kepler-10, Kepler-17 and
pi Men. Evaluation contains [KIC 9832227](https://arxiv.org/abs/1809.02771),
Kepler-11, TOI-700 and WASP-18. The comparison star is not a certified
planet-free control. These individual products do not span every listed orbit.

Reference transits are a snapshot of the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/TAP/sync)
PSCompPars fields pl_name, pl_orbper, pl_tranmid, pl_trandur and pl_trandep
for the selected systems with reported depths. The manifest keeps catalog
midpoints in the published JD convention and depths in percent. Check each
source ephemeris and time scale before using it for transit matching.
These values are annotations only. The runner does not search for transits.
[controls.json](../benchmarks/v1/controls.json) supplies offline quiet and
contaminated series with expected row indices, exercised by pytest.
