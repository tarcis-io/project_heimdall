"""Print independent v1 reference measurements for manual review, never during CI."""

import json
import sys
from math import sqrt
from pathlib import Path
from statistics import fmean, median, stdev

import numpy as np
from astropy.stats import biweight_location  # type: ignore[import-untyped]
from numpy.typing import NDArray

# Verified LIGHTCURVE binary table layout for the five pinned products only.
# Seven 2880-byte header blocks precede the 100-byte, big-endian records.
LAYOUT = np.dtype(
    {
        "names": ["time", "sap", "sap_err", "pdcsap", "pdcsap_err", "quality"],
        "formats": [">f8", ">f4", ">f4", ">f4", ">f4", ">i4"],
        "offsets": [0, 16, 20, 32, 36, 40],
        "itemsize": 100,
    }
)


def trend_anchors(
    times: NDArray[np.float64], flux: NDArray[np.float64], breaks: NDArray[np.intp]
) -> list[dict[str, float]]:
    """Independent 12-hour fits at edges and interiors of representative segments."""
    groups = np.split(np.arange(len(times)), breaks + 1)
    result = []
    for index in sorted(
        {
            0,
            1,
            len(groups) // 2,
            len(groups) - 1,
            int(np.argmin([len(g) for g in groups])),
        }
    ):
        group = groups[index]
        values = flux[group] / np.median(flux[group])
        for row in np.unique(group[[0, len(group) // 2, -1]]):
            window = values[np.abs(times[group] - times[row]) <= 0.25]
            result.append(
                {
                    "index": int(row),
                    "support": len(window),
                    "median": float(np.median(window)) if len(window) >= 5 else 1.0,
                    "biweight": float(biweight_location(window))
                    if len(window) >= 5
                    else 1.0,
                }
            )
    return result


def noise_reference(
    times: NDArray[np.float64],
    flux: NDArray[np.float64],
    errors: NDArray[np.float64],
    breaks: NDArray[np.intp],
    cadence: float,
) -> dict[str, float]:
    """Direct median windows and scalar statistics on the longest segment."""
    group = max(np.split(np.arange(len(times)), breaks + 1), key=len)
    t = times[group]
    native = flux[group]
    baseline = np.array([np.median(native[abs(t - center) <= 0.25]) for center in t])
    residual = ((native / baseline - 1) * 1e6).tolist()
    sigma = errors[group] / baseline * 1e6
    midpoint = median(residual)
    # Use consecutive three-hour intervals, omitting incomplete/sparse bins.
    hours = (t - t[0]) * 24
    means = []
    counts = []
    selected = []
    formal = []
    for j in range(int((hours[-1] + cadence * 24) / 3)):
        indices = np.flatnonzero((hours >= 3 * j) & (hours < 3 * (j + 1)))
        if len(indices) * cadence * 24 >= 2.4:
            values = [residual[k] for k in indices]
            counts.append(len(values))
            means.append(fmean(values))
            selected.extend(values)
            formal.append(sum(float(sigma[k]) ** 2 for k in indices) / len(values) ** 2)
    bin_center = median(means)
    return dict(
        scatter=stdev(residual),
        robust=median(abs(x - midpoint) for x in residual) * 1.482602218505602,
        bins=len(means),
        samples=len(selected),
        precision=stdev(means),
        robust_precision=median(abs(v - bin_center) for v in means) * 1.482602218505602,
        white=stdev(selected) * sqrt(fmean(1 / n for n in counts)),
        measurement=sqrt(fmean(formal)),
    )


def measure(path: Path, count: int, column: str) -> dict[str, object]:
    table = np.fromfile(path, dtype=LAYOUT, count=count, offset=20160)
    if path.parent.name == "tess":
        epoch, cadence = 2457000, 120 / 86400
        bits = (0, 1, 2, 3, 4, 5, 7, 9, 14)
    else:
        epoch, cadence = 2454833, 0.02043359821692
        bits = (0, 1, 2, 3, 5, 8, 14, 16, 20)
    mask = sum(1 << bit for bit in bits)
    time = table["time"] + epoch
    error = table[column + "_err"]
    flags = table["quality"]
    labels = np.select(
        [
            ~np.isfinite(time),
            ~np.isfinite(table[column]),
            ~np.isfinite(error) | (error <= 0),
            (flags < 0) | ((flags & mask) != 0),
        ],
        ["invalid_time", "invalid_flux", "invalid_error", "quality"],
        default="",
    )
    kept = np.flatnonzero(labels == "")
    times = time[kept]
    # These specific archive files are already ordered and contain no ties.
    delta = np.diff(times)
    assert np.all(delta > 0)
    breaks = np.flatnonzero(delta > 5 * cadence)
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, count]
    return {
        "mask": mask,
        "noise": noise_reference(
            times,
            table[column][kept].astype(np.float64),
            error[kept].astype(np.float64),
            breaks,
            cadence,
        ),
        "trend_anchors": trend_anchors(
            times, table[column][kept].astype(np.float64), breaks
        ),
        "retained": len(kept),
        "rejected_ranges": [
            [int(start), int(stop), str(labels[start])]
            for start, stop in zip(edges[:-1], edges[1:], strict=True)
            if labels[start]
        ],
        "segment_medians": [
            float(np.median(group))
            for group in np.split(table[column][kept].astype(np.float64), breaks + 1)
        ],
        "segment_durations_seconds": [
            float(np.ptp(group) * 86400) for group in np.split(times, breaks + 1)
        ],
        "segment_lengths": np.diff(np.r_[0, breaks + 1, len(kept)]).tolist(),
        "gaps_days": delta[breaks].tolist(),
        "median_cadence_seconds": float(np.median(delta) * 86400),
        "baseline_days": float(np.ptp(times)),
        "coverage_days": float(
            len(times) * cadence - np.maximum(cadence - delta, 0).sum()
        ),
    }


if __name__ == "__main__":
    root = Path(__file__).parent
    manifest = json.loads((root / "manifest.json").read_text())
    for item in manifest["fixtures"]:
        if item["catalog_id"] == sys.argv[1]:
            result = {
                col: measure(root / item["path"], item["rows"], col)
                for col in ("pdcsap", "sap")
            }
            print(json.dumps(result, indent=2))
            break
    else:
        raise SystemExit("Unknown fixture ID")
