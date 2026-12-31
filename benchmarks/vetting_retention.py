"""Replay Phase 8.1 matches through Phase 9. No truth enters the vetter."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from heimdall.core import CandidateHandoff, Mission, Target
from heimdall.engine import (
    RefinementContext,
    rank_scales,
    refine_candidates,
    vet_candidates,
)
from heimdall.worker import Product, fetch_product

from .calibration import DETECTOR, RANKING, evaluate
from .detection import Truth, ephemeris
from .detection_losses import simulation
from .handoff import catalog_search
from .noise_aware import normalized
from .recovery import ROOT

type Row = dict[str, Any]


def replay(task: tuple[str, int] | dict[str, Any]) -> Row:
    if isinstance(task, dict):
        mission = task["mission"]
        product = Product(
            Target(Mission(mission), task["catalog_id"]),
            task["filename"],
            task["sector_or_quarter"] if mission == "TESS" else None,
        )
        raw = fetch_product(product, ROOT / "cache", expected_sha256=task["sha256"])
        truth = Truth(**task["reference_transits"][0])
        curve = normalized(raw)
        search = catalog_search(raw)
        name = task["target"]
    else:
        mission, i = task
        seed, _, raw, truth, loss = simulation(mission, i)
        name = str(seed)
        evaluation = evaluate(raw, loss)
        curve = evaluation.original
        search = rank_scales(evaluation, DETECTOR, RANKING)
    handoff = CandidateHandoff(search)
    result = refine_candidates(RefinementContext(curve, handoff))
    vetting = vet_candidates(curve, result)
    first = vetting.candidates[0].source
    scale = search.searches[first.group.members[0].scale]

    def matched(period: float, epoch: float) -> bool:
        return bool(ephemeris(scale, truth, period, epoch)["status"] == "recovered")

    initial = first.initial.candidate
    preferred = first.preferred.candidate
    before = matched(initial.period_days, initial.epoch_bjd_tdb)
    return dict(
        name=name,
        mission=mission,
        before=before,
        supported=before and first.primary.final is not None,
        preferred=matched(preferred.period_days, preferred.epoch_bjd_tdb),
        unchanged=vetting.refinement.handoff is handoff
        and all(
            a.source is b
            for a, b in zip(vetting.candidates, result.candidates, strict=True)
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    products = [
        p
        for v in ("v1", "v4", "v5", "v6")
        for p in json.loads((ROOT / v / "products.json").read_text())
        if p["split"] != "evaluation" and p["reference_transits"]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        catalog = list(pool.map(replay, products))
        injections = list(
            pool.map(replay, [(m, i) for i in range(120) for m in ("Kepler", "TESS")])
        )
    checks = dict(
        handoff=all(r["unchanged"] for r in catalog + injections),
        catalog=sum(r["before"] and r["preferred"] for r in catalog) == 10,
        supported=sum(r["supported"] and r["preferred"] for r in injections) == 109,
        original=sum(r["before"] and r["preferred"] for r in injections) == 112,
    )
    print(
        json.dumps(
            dict(checks=checks, catalog=catalog, injections=injections), indent=2
        )
    )
    if not all(checks.values()):
        raise SystemExit("Timing retention regression")
