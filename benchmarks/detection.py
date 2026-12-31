"""Full-product searches. Truth is used only by the scorer and injector."""

import argparse
import json
import tracemalloc
from dataclasses import asdict, dataclass
from math import remainder
from time import perf_counter

from heimdall.core import BLSConfig, DetectionResult, Mission, Target
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    NumericalCurve,
    evaluate_detrending,
    search_scales,
)
from heimdall.engine.detection import harmonic_ratio
from heimdall.worker import Product, fetch_product

from .noise_aware import Vector, normalized, response
from .recovery import ROOT

SETTINGS = BLSConfig(grid_size=8001)
WINDOWS = (0.5, 1.0, 2.0, 3.0, 4.0)


@dataclass(frozen=True)
class Truth:
    name: str
    period_days: float
    midpoint_jd: float
    duration_hours: float
    depth_percent: float


def score(result: DetectionResult, truth: Truth) -> dict[str, object]:
    p = truth.period_days
    periods = result.periodogram.periods_days
    if not periods[0] <= p <= periods[-1]:
        return dict(name=truth.name, status="outside")
    if not result.candidates:
        return dict(name=truth.name, status="miss")
    (candidate,) = result.candidates
    return ephemeris(result, truth, candidate.period_days, candidate.epoch_bjd_tdb)


def ephemeris(
    result: DetectionResult, truth: Truth, fitted: float, epoch_bjd: float
) -> dict[str, object]:
    """Score timing at either a grid point or a retained peak."""
    p = truth.period_days
    relative = abs(fitted / p - 1)
    # Compare centers near the observation, avoiding years of fitted-period drift.
    center = result.reference_bjd + result.baseline_days / 2
    epoch = center + remainder(truth.midpoint_jd - center, p)
    delta = abs(remainder(epoch_bjd - epoch, fitted)) * 24
    half = truth.duration_hours / 2
    period_ok = relative <= 0.005 and relative * result.baseline_days * 24 <= half
    return dict(
        name=truth.name,
        status="recovered" if period_ok and delta <= half else "miss",
        period_ok=period_ok,
        epoch_ok=delta <= half,
        relative_error=relative,
        epoch_error_hours=delta,
        harmonic=harmonic_ratio(fitted, p, 0.005),
    )


def run(
    curve: NumericalCurve,
    truths: tuple[Truth, ...],
    label: str,
    windows: tuple[float, ...] = WINDOWS,
    profile: bool = False,
    paired: tuple[NumericalCurve, Vector] | None = None,
) -> None:
    if profile:
        tracemalloc.start()
    start = perf_counter()
    evaluation = evaluate_detrending(
        curve, (Detrender(1.0),), families=(DurationFamily(1, 12, windows),)
    )
    prepared = perf_counter()
    results = search_scales(evaluation, BLSDetector(SETTINGS))
    elapsed = perf_counter() - prepared
    peak_bytes = None
    if profile:
        peak_bytes = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    for width, r, item in zip(windows, results, evaluation.configurations, strict=True):
        paired_response = None
        if paired is not None:
            original, loss = paired
            paired_response = asdict(
                response(Detrender(width)(original), item.scale.curve, loss, None, None)
            )
        print(
            json.dumps(
                dict(
                    label=label,
                    width=width,
                    samples=r.samples,
                    paired_response=paired_response,
                    sources=[asdict(source) for source in r.sources],
                    noise=asdict(item.noise.config),
                    normalization=asdict(r.normalization) if r.normalization else None,
                    excluded=len(r.excluded_indices),
                    baseline=r.baseline_days,
                    config=asdict(r.config),
                    detrending=asdict(r.detrending[-1]),
                    peak=asdict(r.peaks[0]) if r.peaks else None,
                    accepted=bool(r.candidates),
                    truth=[asdict(t) for t in truths],
                    matches=[score(r, t) for t in truths],
                    batch_prepare_s=prepared - start,
                    batch_search_s=elapsed,
                    batch_peak_bytes=peak_bytes,
                ),
                allow_nan=False,
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("development", "validation"), default="development"
    )
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    version = "v4" if args.split == "validation" else "v1"
    for item in json.loads((ROOT / version / "products.json").read_text()):
        if item["split"] != args.split:
            continue
        target = Target(Mission(item["mission"]), item["catalog_id"])
        product = Product(
            target,
            item["filename"],
            item["sector_or_quarter"] if target.mission == Mission.TESS else None,
        )
        raw = fetch_product(product, ROOT / "cache", expected_sha256=item["sha256"])
        run(
            normalized(raw),
            tuple(Truth(**ref) for ref in item["reference_transits"]),
            item["target"],
            profile=args.profile,
        )


if __name__ == "__main__":
    main()
