"""Controlled, paired sensitivity sweeps. Keep the independent split explicit."""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from heimdall.core import FluxColumn, LightCurve, Mission, Target
from heimdall.engine import (
    Detrender,
    NumericalCurve,
    RobustLocalRegression,
    normalize,
    preprocess,
)
from heimdall.worker import Product, fetch_product

from .recovery import DEPTHS, HOURS, ROOT, score, strategies

type Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Probe:
    axis: str
    center: float
    hours: float = 2
    ppm: int = 1000
    shape: str = "box"

    def prepare(self, t: Vector, y: Vector) -> tuple[NumericalCurve, Vector]:
        # Equal context across fits. Clip only at actual segment boundaries.
        select = abs(t - self.center) <= 1.05 + self.hours / 48
        curve = NumericalCurve(
            LightCurve(tuple(t[select].tolist()), tuple(y[select].tolist()))
        )
        distance = abs(curve.times - self.center) * 48 / self.hours
        shape = (
            np.where(distance <= 1, 1.0, 0.0)
            if self.shape == "box"
            else np.clip((1 - distance) * 5, 0, 1)
        )
        return curve, shape * self.ppm / 1e6


def probes(t: Vector, y: Vector) -> Iterator[Probe]:
    mid = len(t) // 2
    center = float(t[mid])
    for h in HOURS:
        for shape in ("box", "trapezoid"):
            yield Probe("duration", center, h, shape=shape)
    for h in (2, 6, 12):
        for depth in DEPTHS:
            if depth != 1000:
                yield Probe("depth", center, h, depth)
    yield Probe("between", float((t[mid] + t[mid + 1]) / 2))
    yield Probe("start", float(t[0]))
    yield Probe("end", float(t[-1]))
    # Smoothed extrema and slopes are deterministic proxies for local structure.
    n = min(len(t) // 8, max(1, round(0.1 / np.median(np.diff(t)))))
    smooth = np.convolve(y, np.ones(2 * n + 1) / (2 * n + 1), mode="valid")
    slope = np.gradient(smooth, t[n:-n])
    for label, values in (
        ("rising", slope),
        ("falling", -slope),
        ("maximum", smooth),
        ("minimum", -smooth),
    ):
        yield Probe(label, float(t[n + np.argmax(values)]))


def run(
    split: str, cache: Path, column: FluxColumn, stages: dict[str, Detrender]
) -> None:
    version = "v2" if split == "validation" else "v1"
    for item in json.loads((ROOT / version / "products.json").read_text()):
        if item["split"] != split:
            continue
        target = Target(Mission(item["mission"]), item["catalog_id"])
        product = Product(
            target,
            item["filename"],
            item["sector_or_quarter"] if target.mission == Mission.TESS else None,
        )
        raw = fetch_product(product, cache, flux=column, expected_sha256=item["sha256"])
        result = normalize(preprocess(raw))
        segment = max(result.segments, key=lambda s: s.sample_count)
        t = np.asarray(result.curve.times[segment.start : segment.stop])
        y = np.asarray(result.curve.fluxes[segment.start : segment.stop])
        for probe in probes(t, y):
            curve, profile = probe.prepare(t, y)
            for label, stage in stages.items():
                metrics = score(stage, curve, profile)
                row = dict(
                    split=split,
                    target=item["target"],
                    column=column.name,
                    strategy=label,
                    config=asdict(stage.config),
                    samples=len(profile),
                    in_event=int(np.count_nonzero(profile)),
                    **asdict(probe),
                    **metrics,
                )
                print(json.dumps(row, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("development", "evaluation", "validation"),
        default="development",
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--column", choices=("SAP", "PDCSAP"), default="PDCSAP")
    stages = {
        **strategies(),
        "linear": Detrender(2.0, estimator=RobustLocalRegression()),
        "quadratic": Detrender(2.0, estimator=RobustLocalRegression(2)),
    }
    parser.add_argument("--strategies", nargs="+", choices=stages, default=list(stages))
    args = parser.parse_args()
    run(
        args.split,
        args.cache,
        FluxColumn[args.column],
        {key: stages[key] for key in args.strategies},
    )


if __name__ == "__main__":
    main()
