"""Blind, paired, full-segment trials. Injection truth stays in this module."""

import argparse
import json
import tracemalloc
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from statistics import median
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from heimdall.core import Mission, RawObservation, Target
from heimdall.engine import (
    Detrender,
    NoiseCharacterizer,
    NumericalCurve,
    normalize,
    preprocess,
)
from heimdall.worker import Product, fetch_product

from .recovery import ROOT

type Vector = NDArray[np.float64]
HOURS = (2.0, 6.0, 12.0)
WIDTHS = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Trial:
    hours: float
    ppm: int
    repeats: int
    phase: float

    def profile(self, t: Vector) -> Vector:
        middle = len(t) // 2
        center = t[middle] + self.phase * (t[middle + 1] - t[middle])
        period = 0.30 * (t[-1] - t[0])
        centers = center + period * (np.arange(self.repeats) - (self.repeats - 1) / 2)
        inside = np.min(np.abs(t[:, None] - centers), axis=1) <= self.hours / 48
        return np.asarray(inside, dtype=np.float64) * (self.ppm * 1e-6)


def trials(hours: float) -> Iterator[Trial]:
    for ppm in (100, 1000):
        for repeats in (1, 3):
            for phase in (0.0, 0.5):
                yield Trial(hours, ppm, repeats, phase)


def normalized(raw: RawObservation, profile: Vector | None = None) -> NumericalCurve:
    if profile is not None:
        rows = tuple(
            replace(row, flux=row.flux * (1 - float(depth)))
            for row, depth in zip(raw.rows, profile, strict=True)
        )
        raw = replace(raw, rows=rows)
    return NumericalCurve(normalize(preprocess(raw)).curve)


@dataclass(frozen=True)
class Response:
    retention: float | None
    area: float | None
    artifact: float | None
    ordinary_ratio: float | None
    robust_ratio: float | None


def response(
    control: NumericalCurve,
    injected: NumericalCurve,
    profile: Vector,
    precision: float | None,
    robust: float | None,
) -> Response:
    inside = profile > 0
    if (
        not np.array_equal(control.times, injected.times)
        or not inside.any()
        or inside.all()
    ):
        raise ValueError(
            "Expected aligned measurements with in-event and control samples"
        )
    for curve in (control, injected):
        if inside[list(curve.detrending[-1].skipped_indices)].any():
            return Response(None, None, None, None, None)
    loss = 1 - injected.fluxes / control.fluxes
    depth = float(np.median(loss[inside]))
    return Response(
        depth / float(profile.max()),
        float(loss[inside].sum() / profile.sum()),
        float(np.max(abs(loss[~inside])) / profile.max()),
        depth * 1e6 / precision if precision else None,
        depth * 1e6 / robust if robust else None,
    )


@dataclass(frozen=True)
class Assessment:
    width: float
    rejected: tuple[str, ...]
    objectives: tuple[float, ...]


def frontier(options: list[Assessment]) -> list[float]:
    """Return all eligible nondominated widths. All objectives are costs."""
    valid = [a for a in options if not a.rejected]

    def dominates(a: Assessment, b: Assessment) -> bool:
        pairs = list(zip(a.objectives, b.objectives, strict=True))
        return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)

    return [b.width for b in valid if not any(dominates(a, b) for a in valid)]


def assess(
    width: float, results: list[Response], bins: int, bias: float, unreliable: float
) -> Assessment:
    if any(r.ordinary_ratio is None or r.robust_ratio is None for r in results):
        return Assessment(width, ("unsupported",), ())
    depths = [r.retention for r in results if r.retention is not None]
    area = median(r.area for r in results if r.area is not None)
    artifact = max(r.artifact for r in results if r.artifact is not None)
    p5 = float(np.percentile(depths, 5))
    rejected = tuple(
        reason
        for reason, bad in (
            ("depth", not 0.95 <= median(depths) <= 1.05),
            ("lower_tail", p5 < 0.85),
            ("area", area < 0.95),
            ("artifact", artifact > 0.20),
            ("bias", abs(bias) > 50),
            ("support", bins < 10),
            ("unreliable", unreliable > 0.05),
        )
        if bad
    )
    return Assessment(
        width,
        rejected,
        (
            -median(r.ordinary_ratio for r in results if r.ordinary_ratio is not None),
            -median(r.robust_ratio for r in results if r.robust_ratio is not None),
            artifact,
            abs(bias),
            max(abs(1 - v) for v in depths),
        ),
    )


def observations(split: str) -> Iterator[tuple[str, RawObservation]]:
    version = "v3" if split == "validation" else "v1"
    for item in json.loads((ROOT / version / "products.json").read_text()):
        if item["split"] != split:
            continue
        target = Target(Mission(item["mission"]), item["catalog_id"])
        product = Product(
            target,
            item["filename"],
            item["sector_or_quarter"] if target.mission == Mission.TESS else None,
        )
        raw = fetch_product(product, ROOT / "cache", expected_sha256=item["sha256"])
        report = preprocess(raw)
        segment = max(report.segments, key=lambda s: len(s.indices))
        yield item["target"], replace(raw, rows=report.rows(segment))


def run(name: str, raw: RawObservation, split: str) -> None:
    original = normalized(raw)
    measure = NoiseCharacterizer(HOURS, lags_hours=(1, 3, 6), local_bins=20)
    baseline = measure(original)
    controls = {}
    for width in WIDTHS:
        stage = Detrender(width)
        start = perf_counter()
        control = stage(original)
        noise = measure(control)
        seconds = perf_counter() - start
        tracemalloc.start()
        try:
            measure(stage(original))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        controls[width] = (stage, control, noise)
        print(
            json.dumps(
                dict(
                    target=name,
                    split=split,
                    width=width,
                    config=asdict(stage.config),
                    noise_config=asdict(noise.config),
                    samples=len(original.times),
                    source=asdict(raw.provenance),
                    correlations=[asdict(c) for c in noise.segments[0].correlations],
                    seconds=seconds,
                    peak_bytes=peak,
                    seconds_per_thousand=seconds * 1000 / len(original.times),
                ),
                allow_nan=False,
            ),
            flush=True,
        )
    for index, hours in enumerate(HOURS):
        results: dict[float, list[Response]] = {w: [] for w in WIDTHS}
        for trial in trials(hours):
            profile = trial.profile(original.times)
            injected = normalized(raw, profile)
            for width, (stage, control, noise) in controls.items():
                stats = noise.alignments[index]
                results[width].append(
                    response(
                        control,
                        stage(injected),
                        profile,
                        stats.precision_ppm,
                        stats.robust_ppm,
                    )
                )
        options = []
        for width, (_, control, noise) in controls.items():
            stats = noise.alignments[index]
            before = baseline.alignments[index].precision_ppm
            local = [
                window.alignment.precision_ppm
                for window in noise.segments[0].local
                if window.alignment.estimates[0].hours == hours
            ]
            bias = float(np.median(control.fluxes - 1) * 1e6)
            fit = control.detrending[-1]
            failure = 1 - sum(fit.converged) / len(control.times)
            option = assess(width, results[width], stats.support_bins, bias, failure)
            options.append(option)
            print(
                json.dumps(
                    dict(
                        target=name,
                        split=split,
                        hours=hours,
                        **asdict(option),
                        bias_ppm=bias,
                        unreliable=failure,
                        alignment=asdict(stats),
                        local_precision_ppm=local,
                        original_precision_ppm=before,
                        noise_reduction=1 - stats.precision_ppm / before
                        if before and stats.precision_ppm is not None
                        else None,
                        trials=[
                            dict(**asdict(t), **asdict(r))
                            for t, r in zip(trials(hours), results[width], strict=True)
                        ],
                    ),
                    allow_nan=False,
                )
            )
        print(
            json.dumps(
                dict(target=name, split=split, hours=hours, frontier=frontier(options))
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("development", "validation"), default="development"
    )
    args = parser.parse_args()
    for name, raw in observations(args.split):
        run(name, raw, args.split)


if __name__ == "__main__":
    main()
