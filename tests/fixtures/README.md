# Offline archive fixtures v1

These five original NASA mission products come from the Mikulski Archive
for Space Telescopes (MAST) at STScI. See the [MAST data use policy](https://archive.stsci.edu/publishing/data-use).
The [manifest](manifest.json) records each source URL, mission identifier,
release, processing version, file path, SHA-256 digest and reference file.
The digest covers both the archive and fixture copy because they are identical.

| Mission | Product | Targets | Rows per file |
| --- | --- | --- | ---: |
| Kepler | DR25 quarter 2, long cadence | 16 Cyg A, HAT-P-7, Kepler-10, Kepler-17 | 4,354 |
| TESS | SPOC sector 1, two-minute cadence | pi Men | 20,076 |

All five belong to the [development split](../../benchmarks/v1/products.json).
The files total about 3.7 MiB. Keep the full products to preserve headers,
checksums, gaps and original zero-based row numbers. The evaluation targets
stay out of these tests. No observation cache or network is required.

## Independent references

Run `make test-regression` from the repository root. For both SAP and PDCSAP,
the suite reads the table bytes with Python's struct module to check every
timestamp, flux, uncertainty and quality flag against the application reader.
It also checks the original header values recorded in the manifest.

[reference.py](reference.py) measures filtering and segmentation independently
using NumPy, without importing Heimdall or Astropy. Its table layout is specific
to these products. The light-curve data start at byte 20,160 with 100-byte
big-endian records. The two mission epochs, nominal cadence and quality bits
are explicit. The mask uses [Lightkurve's default bit choices](https://github.com/lightkurve/lightkurve/blob/main/src/lightkurve/utils.py).
The script labels rejected rows using vectorized predicates, splits on
intervals over five nominal cadences and measures coverage by subtracting
overlapping windows. The retained times in these files are strictly increasing.
Synthetic tests separately exercise unsorted rows and duplicate timestamps.

For Phase 4 the reference script splits the selected flux samples at the
independently detected gaps and measures their medians in float64. The
regression tests divide the archived flux and error columns by those frozen
scales and compare every normalized row, timestamp, quality flag and segment
mapping for SAP and PDCSAP. Independent durations use the time range of each
retained group in seconds. Tests check sample and duration warnings against
those frozen lengths and durations, and pass the normalized curves through
two snapshot stages and a test detector. The pi Men product includes segments
of just one or two samples. No samples are removed by the warning policy.

The frozen JSON files in `expected/` encode rejected rows as
`[start, stop, reason]` with an exclusive stop. Segment lengths partition the
remaining ordered rows. Together they specify every retained index and segment
boundary. These are independent checks of the chosen preprocessing policy.
They do not establish whether that policy preserves transit signals.

## Tolerances

| Quantity | Comparison |
| --- | --- |
| IDs, header versions, counts, flags, row selections and membership | Exact |
| Flux and error | Exact, including matching NaN positions, since binary32 widens losslessly |
| Segment median in native units | Exact median of promoted binary32 samples |
| Relative flux, scaled error and unit median | Relative tolerance 1e-14 and zero absolute tolerance |
| Full BJD timestamp | Absolute 50 microseconds, just over one binary64 spacing here |
| Intervals, baseline, coverage, cadence and exposure | Absolute 100 microseconds |
| Input integrity | Exact SHA-256 before and after preprocessing |

Timing checks use zero relative tolerance so a large Julian date cannot hide
a timing error.

## Reviewing a change

Expected values are never regenerated during normal tests. To independently
inspect a reference for one catalog ID, run from the repository root

```sh
uv run --locked python tests/fixtures/reference.py 261136679 | diff -u tests/fixtures/expected/261136679.json -
```

For a new revision, verify the source digest, headers, table layout and
development membership first. Review differences in rejected rows and gaps
before updating the manifest version and expected data together.
