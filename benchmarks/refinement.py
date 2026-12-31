"""Compare blind and reconstructed hypotheses. Never use fit results for selection."""

import argparse
import json
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from time import perf_counter
from typing import Any

import numpy as np

from heimdall.core import (
    CandidateHandoff,
    DetectionPeak,
    DetectionResult,
    Mission,
    RankedSearch,
    RefinementConfig,
    Target,
    TransitCandidate,
)
from heimdall.engine import (
    NumericalCurve,
    RefinementContext,
    rank_scales,
    refine_candidates,
    refine_path,
)
from heimdall.engine.refinement.reliability import diagnose
from heimdall.worker import Product, fetch_product

from .calibration import DETECTOR, RANKING, evaluate, generate
from .detection import Truth, ephemeris
from .detection_losses import simulation
from .handoff import catalog_search
from .noise_aware import normalized
from .recovery import ROOT

type Row = dict[str, Any]


def measure(
    curve: NumericalCurve,
    search: RankedSearch,
    truth: Truth | None,
    profile: bool = False,
) -> Row:
    context = RefinementContext(curve, CandidateHandoff(search))
    if profile:
        tracemalloc.start()
    start = perf_counter()
    result = refine_candidates(context)
    seconds = perf_counter() - start
    memory = None
    if profile:
        memory = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    candidates = []
    for ref in result.candidates:
        initial = ref.initial
        box = ref.primary.final
        scale = search.searches[ref.group.members[0].scale]

        def timing(
            candidate: TransitCandidate, scale: DetectionResult = scale
        ) -> Row | None:
            return (
                ephemeris(scale, truth, candidate.period_days, candidate.epoch_bjd_tdb)
                if truth
                else None
            )

        candidates.append(
            dict(
                initial=asdict(initial),
                quality=asdict(ref.quality),
                fallback=ref.preferred is initial,
                preferred=timing(ref.preferred.candidate),
                before=timing(initial.candidate),
                after=timing(box.candidate) if box else None,
                fit=asdict(box) if box else None,
                status=ref.primary.status,
                steps=len(ref.primary.steps),
                delta_ppm=ref.depth_change_ppm,
                mask_span=ref.mask_depth_span_ppm,
                baseline_span=ref.baseline_depth_span_ppm,
                alternatives=[
                    dict(
                        mask=p.mask,
                        baseline=p.baseline,
                        status=p.status,
                        depth=p.final.candidate.fractional_depth if p.final else None,
                    )
                    for p in ref.paths
                ],
            )
        )
    return dict(
        seconds=seconds,
        peak_bytes=memory,
        truth=asdict(truth) if truth else None,
        candidates=candidates,
        settings=asdict(result.settings),
        config=asdict(result.algorithm),
    )


def incorrect(curve: NumericalCurve, t: Truth) -> list[Row]:
    """Stress tests seeded from deliberately wrong timing, outside the blind search."""
    rows = []
    config = RefinementConfig()
    for label, period, epoch in (
        ("shift", t.period_days, t.midpoint_jd + t.period_days * 0.3),
        ("period", t.period_days * 1.073, t.midpoint_jd),
        ("harmonic", 2 * t.period_days, t.midpoint_jd),
    ):
        c = TransitCandidate(period, epoch, t.depth_percent / 100)
        dt = curve.times - epoch
        inside = abs(dt - period * np.rint(dt / period)) <= t.duration_hours / 48
        if not inside.any():
            continue
        before = float(curve.fluxes[~inside].mean() - curve.fluxes[inside].mean())
        peak = DetectionPeak(0, c, t.duration_hours, 0.0, 0.0, 0, 0, None)
        path = refine_path(curve, peak, config, config.masks[0], config.baselines[0])
        box = path.final
        # Deliberate wrong timings have no corresponding blind measurement.
        quality = asdict(diagnose(curve, peak, (path,), config))
        del quality["blind"]
        rows.append(
            dict(
                kind=label,
                quality=quality,
                before=before,
                status=path.status,
                after=box.candidate.fractional_depth if box else None,
                snr=box.snr if box else None,
            )
        )
    return rows


def trial(task: tuple[str, str, int]) -> Row:
    mission, kind, i = task
    truth = None
    if kind == "injection":
        seed, noise, raw, truth, loss = simulation(mission, i)
        evaluation = evaluate(raw, loss)
    else:
        seed = (1300000 if mission == "TESS" else 2300000) + i
        noise = "block" if i % 2 else "correlated"
        evaluation = evaluate(generate(mission, seed, noise))
    search = rank_scales(evaluation, DETECTOR, RANKING)
    result = measure(evaluation.original, search, truth)
    return dict(
        mission=mission,
        kind=kind,
        seed=seed,
        noise=noise,
        controls=incorrect(evaluation.original, truth) if truth else [],
        **result,
    )


def archive(profile: bool) -> None:
    for version in ("v1", "v4", "v5", "v6"):
        for item in json.loads((ROOT / version / "products.json").read_text()):
            if item["split"] == "evaluation":
                continue
            target = Target(Mission(item["mission"]), item["catalog_id"])
            product = Product(
                target,
                item["filename"],
                item["sector_or_quarter"] if target.mission == Mission.TESS else None,
            )
            raw = fetch_product(product, ROOT / "cache", expected_sha256=item["sha256"])
            references = item["reference_transits"]
            truth = Truth(**references[0]) if references else None
            result = measure(normalized(raw), catalog_search(raw), truth, profile)
            print(
                json.dumps(
                    dict(target=item["target"], version=version, **result),
                    allow_nan=False,
                ),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--injections", type=int, default=120)
    parser.add_argument("--controls", type=int, default=60)
    args = parser.parse_args()
    if args.archive:
        archive(args.profile)
        return
    if (
        not 1
        <= min(args.controls, args.injections)
        <= max(args.controls, args.injections)
        <= 100000
    ):
        parser.error("Expected 1 to 100000 trials per split")
    tasks = [
        (m, k, i)
        for k, n in (("injection", args.injections), ("null", args.controls))
        for i in range(n)
        for m in ("Kepler", "TESS")
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(trial, tasks):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
