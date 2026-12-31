"""Measure runtime separately from peak traced allocations on pinned cutouts."""

import argparse
import json
import tracemalloc
from time import perf_counter

from heimdall.core import LightCurve, Mission, Target
from heimdall.engine import (
    Detrender,
    NumericalCurve,
    RobustLocalRegression,
    detrend_scales,
    normalize,
    preprocess,
)
from heimdall.worker import Product, fetch_product

from .recovery import ROOT


def measure(
    curve: NumericalCurve, stage: Detrender, multiple: bool
) -> dict[str, float]:
    def apply() -> tuple[NumericalCurve, ...]:
        if multiple:
            return tuple(scale.curve for scale in detrend_scales(curve, stage).scales)
        return (stage(curve),)

    start_time = perf_counter()
    outputs = apply()
    elapsed = perf_counter() - start_time
    tracemalloc.start()
    try:
        apply()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return dict(
        seconds_per_thousand=elapsed * 1000 / len(curve.times),
        peak_bytes=peak,
        fallbacks=sum(len(output.detrending[0].fallbacks) for output in outputs),
        scales=len(outputs),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("development", "validation"), default="development"
    )
    args = parser.parse_args()
    version = "v2" if args.split == "validation" else "v1"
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
        result = normalize(preprocess(raw))
        segment = max(result.segments, key=lambda s: s.sample_count)
        for size in (250, 1000):
            if segment.sample_count < size:
                continue
            start = (segment.start + segment.stop - size) // 2
            section = slice(start, start + size)
            curve = NumericalCurve(
                LightCurve(result.curve.times[section], result.curve.fluxes[section])
            )
            for degree in (0, 1, 2):
                model = RobustLocalRegression(degree) if degree else None
                for width in (0.5, 2.0, None):
                    stage = Detrender(width or 2.0, estimator=model)
                    metrics = measure(curve, stage, width is None)
                    print(
                        json.dumps(
                            dict(
                                target=item["target"],
                                size=size,
                                width=width,
                                degree=degree,
                                **metrics,
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
