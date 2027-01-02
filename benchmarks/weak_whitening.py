"""Diagnostic comparison on disjoint train/test blocks, outside the detector."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.signal import welch  # type: ignore[import-untyped]

from heimdall.engine import innovations

from .physical_injections import Vector
from .posterior import Row
from .weak_data import sample


def whiten(train: Vector, test: Vector, rho: float) -> dict[str, Vector]:
    """Use only the training block to learn local filters for the next block."""
    sigma = max(float(np.std(train)), 1e-12)
    clipped = np.clip(train - np.median(train), -3 * sigma, 3 * sigma)
    local = float(
        np.clip(
            clipped[1:] @ clipped[:-1] / max(float(clipped @ clipped), 1e-24), 0, 0.92
        )
    )
    # Welch power with a diagonal floor limits amplification near spectral zeros.
    freq, power = welch(clipped, nperseg=64, noverlap=32)
    reflected = np.pad(test, 32, mode="reflect")
    spectrum = np.interp(np.fft.rfftfreq(len(reflected)), freq, power)
    divisor = np.sqrt(np.maximum(spectrum, 0.05 * max(float(power.mean()), 1e-24)))
    spectral = np.fft.irfft(np.fft.rfft(reflected) / divisor, n=len(reflected))[32:-32]
    return dict(
        diagonal=test[1:],
        global_ar=test[1:] - rho * test[:-1],
        local_ar=test[1:] - local * test[:-1],
        spectral=spectral[1:],
    )


def study() -> Row:
    """Check lag-one and lag-four correlation on the same contiguous blocks."""
    values: dict[str, list[float]] = defaultdict(list)
    for i in range(64):
        source = sample(("noise", i))
        data = innovations(source.curve, source.seconds)
        gap = np.flatnonzero(np.diff(data.time) > 1.2 * data.cadence) + 1
        for part in np.split(data.deficit, gap):
            for j in range(0, len(part) - 255, 256):
                blocks = whiten(part[j : j + 128], part[j + 128 : j + 256], data.rho)
                for method, block in blocks.items():
                    for lag in (1, 4):
                        key = f"{source.tags[0]}_{method}_lag{lag}"
                        values[key].append(
                            abs(float(np.corrcoef(block[lag:], block[:-lag])[0, 1]))
                        )
    return {
        k: dict(blocks=len(v), median_abs_correlation=median(v))
        for k, v in values.items()
    }


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True, parents=True)
    (output / "whitening.json").write_text(
        json.dumps(study(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
