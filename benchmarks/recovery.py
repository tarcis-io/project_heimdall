"""Blind paired injections on pinned observations. Only the scorer receives truth."""

import argparse
import json
import tracemalloc
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import product as grid
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from heimdall.core import FluxColumn, LightCurve, Mission, Target
from heimdall.engine import (
    AsymmetricWeighting,
    Detrender,
    DetrendMethod,
    IterativeBiweight,
    NumericalCurve,
    ProvisionalMask,
    normalize,
    preprocess,
)
from heimdall.worker import Product, fetch_product

ROOT = Path(__file__).parent
WIDTHS = (0.3, 0.5, 1.0, 1.5, 2.0)
DEPTHS = (100, 300, 500, 1000, 3000, 10000)
HOURS = (0.5, 1, 2, 4, 6, 8, 12)
POSITIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def strategies() -> dict[str, Detrender]:
    return {
        "median": Detrender(0.5, DetrendMethod.MEDIAN),
        "iterative": Detrender(0.5, estimator=IterativeBiweight()),
        "asymmetric": Detrender(
            0.5, estimator=IterativeBiweight(protection=AsymmetricWeighting())
        ),
        "mask": Detrender(
            0.5, estimator=IterativeBiweight(protection=ProvisionalMask())
        ),
        "central": Detrender(0.5, protected_days=0.1),
        **{f"biweight-{w}": Detrender(w) for w in WIDTHS},
    }


def score(
    stage: Detrender, curve: NumericalCurve, profile: NDArray[np.float64]
) -> dict[str, float | None]:
    """Compare matched curves. Count missing support separately from successful fits."""
    start = perf_counter()
    control = stage(curve)
    injected = stage(curve.with_fluxes(tuple((curve.fluxes * (1 - profile)).tolist())))
    elapsed = perf_counter() - start
    inside = profile > 0
    lost = 1 - injected.fluxes / control.fluxes
    excluded = np.zeros(len(profile), dtype=bool)
    for output in (control, injected):
        excluded[list(output.detrending[-1].skipped_indices)] = True
    supported = not excluded[inside].any()
    top = profile == profile.max()
    detected = inside & (lost >= profile.max() / 2)
    original = profile >= profile.max() / 2
    return {
        "retention": float(np.median(lost[top]) / profile.max()) if supported else None,
        "area": float(lost[inside].sum() / profile.sum()) if supported else None,
        "duration": float(detected.sum() / original.sum()) if supported else None,
        "timing_minutes": float(
            (curve.times[detected].mean() - curve.times[original].mean()) * 1440
        )
        if supported and detected.any()
        else None,
        "outside_dip_ppm": float(max(0.0, lost[~inside].max()) * 1e6),
        "outside_brightening_ppm": float(max(0.0, -lost[~inside].min()) * 1e6),
        "peak_amplification": float(lost[inside].max() / profile.max())
        if supported
        else None,
        "outside_rms_ppm": float(np.sqrt(np.mean(lost[~inside] ** 2)) * 1e6),
        "control_bias_ppm": float(np.median(control.fluxes - 1) * 1e6),
        "mad_ppm": float(
            np.median(abs(control.fluxes - np.median(control.fluxes))) * 1e6
        ),
        "unsupported": float(excluded[inside].mean()),
        "seconds": elapsed,
        "fallback_fraction": len(injected.detrending[-1].fallbacks) / len(profile),
        "edge_distortion_ppm": float(
            np.max(
                abs(lost - profile)[list(injected.detrending[-1].edge_indices)],
                initial=0,
            )
            * 1e6
        ),
        "unconverged": float(
            np.mean(
                [
                    not ok and n > 0
                    for ok, n in zip(
                        injected.detrending[-1].converged,
                        injected.detrending[-1].iterations,
                        strict=True,
                    )
                ]
            )
        ),
    }


@dataclass(frozen=True)
class Injection:
    hours: float
    ppm: int
    fraction: float
    shape: str

    def prepare(
        self, times: NDArray[np.float64], flux: NDArray[np.float64]
    ) -> tuple[NumericalCurve, NDArray[np.float64], float]:
        center = float(times[round(self.fraction * (len(times) - 1))])
        # Every in-event sample has context for the widest window unless
        # the real segment ends first. Include a small out-of-event margin.
        keep = abs(times - center) <= max(WIDTHS) / 2 + self.hours / 48 + 0.05
        curve = NumericalCurve(
            LightCurve(tuple(times[keep].tolist()), tuple(flux[keep].tolist()))
        )
        distance = abs(curve.times - center) * 48 / self.hours
        profile = (
            np.where(distance <= 1, 1.0, 0.0)
            if self.shape == "box"
            else np.clip((1 - distance) * 5, 0, 1)
        )
        return curve, profile * self.ppm / 1e6, center


def cases(full: bool) -> Iterator[Injection]:
    shapes = ("box", "trapezoid")
    if full:
        for args in grid(HOURS, DEPTHS, POSITIONS, shapes):
            yield Injection(*args)
    else:
        positions = (0.5, 0.25, 0.5, 0.75, 0.0, 1.0, 0.5)
        for i, hours in enumerate(HOURS):
            yield Injection(
                hours, DEPTHS[(i + 2) % len(DEPTHS)], positions[i], shapes[i % 2]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("development", "evaluation"), default="development"
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Cartesian sweep instead of seven paired cases per column",
    )
    parser.add_argument(
        "--memory", action="store_true", help="Trace peak allocations per pair (slower)"
    )
    args = parser.parse_args()
    stages = strategies()
    for item in json.loads((ROOT / "v1/products.json").read_text()):
        if item["split"] != args.split:
            continue
        target = Target(Mission(item["mission"]), item["catalog_id"])
        product = Product(
            target,
            item["filename"],
            item["sector_or_quarter"] if target.mission == Mission.TESS else None,
        )
        for column in FluxColumn:
            raw = fetch_product(
                product, args.cache, flux=column, expected_sha256=item["sha256"]
            )
            result = normalize(preprocess(raw))
            segment = max(result.segments, key=lambda s: s.sample_count)
            times = np.asarray(result.curve.times[segment.start : segment.stop])
            flux = np.asarray(result.curve.fluxes[segment.start : segment.stop])
            for case in cases(args.full):
                curve, profile, center = case.prepare(times, flux)
                for label, stage in stages.items():
                    if args.memory:
                        tracemalloc.start()
                    metrics = score(stage, curve, profile)
                    if args.memory:
                        metrics["peak_bytes"] = tracemalloc.get_traced_memory()[1]
                        tracemalloc.stop()
                    row = dict(
                        split=args.split,
                        target=item["target"],
                        column=column.name,
                        center=center,
                        cadence_seconds=raw.cadence_seconds,
                        strategy=label,
                        config=asdict(stage.config),
                        **asdict(case),
                        **metrics,
                    )
                    print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
