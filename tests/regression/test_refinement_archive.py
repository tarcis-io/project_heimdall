"""Reconstruct the primary blind peak on full Kepler and TESS PDCSAP data."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.detection import Truth, ephemeris
from benchmarks.handoff import catalog_search
from benchmarks.noise_aware import normalized
from benchmarks.recovery import ROOT
from heimdall.core import CandidateHandoff, FitStatus, Reliability
from heimdall.engine import RefinementContext, refine_candidates
from heimdall.worker import read_fits


@pytest.mark.parametrize(
    ("target", "ppm", "status"),
    [("HAT-P-7", 6275, FitStatus.CONVERGED), ("pi Men", 282, FitStatus.LIMIT)],
)
def test_reconstruction(target: str, ppm: int, status: FitStatus) -> None:
    item = next(
        i
        for i in json.loads((ROOT / "v1" / "products.json").read_text())
        if i["target"] == target
    )
    raw = read_fits(
        Path(__file__).parents[1]
        / "fixtures"
        / item["mission"].lower()
        / item["filename"]
    )
    curve = normalized(raw)
    search = catalog_search(raw)
    result = refine_candidates(RefinementContext(curve, CandidateHandoff(search)))
    first = result.candidates[0]
    assert first.primary.status == status and len(result.candidates) == 5
    assert first.group == search.groups[0] and first.primary.final
    truth = Truth(**item["reference_transits"][0])
    box = first.primary.final
    assert box.candidate.fractional_depth * 1e6 == pytest.approx(ppm, abs=1.0)
    assert box.noise.outside_ppm > 0 and box.noise.inside_ppm > 0
    assert box.noise.outside > box.noise.inside > 0 and len(box.noise.event_depths) >= 2
    assert (
        ephemeris(
            search.searches[first.group.members[0].scale],
            truth,
            box.candidate.period_days,
            box.candidate.epoch_bjd_tdb,
        )["status"]
        == "recovered"
    )
    for step in first.primary.steps:
        for w in step.windows:
            if w.reason is None:
                assert any(
                    s.start <= w.start < w.stop <= s.stop for s in curve.segments
                )


@pytest.mark.parametrize(
    ("version", "target", "events", "depth", "rating"),
    [
        ("v4", "WASP-121", 17, 15324, Reliability.UNSTABLE),
        ("v6", "WASP-5", 14, 12600, Reliability.RELIABLE),
    ],
)
def test_independent_tess_support(
    version: str, target: str, events: int, depth: int, rating: Reliability
) -> None:
    product = next(
        i
        for i in json.loads((ROOT / version / "products.json").read_text())
        if i["target"] == target
    )
    assert product["split"] == "validation"
    file = Path(__file__).parents[1] / "fixtures" / "refinement" / product["filename"]
    assert sha256(file.read_bytes()).hexdigest() == product["sha256"]
    raw = read_fits(file)
    search = catalog_search(raw)
    ref = refine_candidates(
        RefinementContext(normalized(raw), CandidateHandoff(search))
    ).candidates[0]
    q = ref.quality
    assert q.iterative and q.iterative.depth_ppm == pytest.approx(depth, abs=1)
    assert q.reliability == rating and q.validation == "complete"
    assert len(q.events) == events and all(
        e.held_out_depth_ppm is not None for e in q.events
    )
    assert q.uncertainty and q.uncertainty.combined_ppm > q.uncertainty.measurement_ppm
    assert sum(e.evidence_fraction for e in q.events) == pytest.approx(1)
    rejected = [w for w in q.support if w.classification != "full"]
    assert {w.classification for w in rejected} == {"gap_or_edge", "one_sided"}
    assert all(not w.expanded_usable for w in rejected)
    assert ref.preferred is (
        ref.primary.final if rating == Reliability.RELIABLE else ref.initial
    )
    truth = Truth(**product["reference_transits"][0])
    candidate = ref.preferred.candidate
    assert (
        ephemeris(
            search.searches[ref.group.members[0].scale],
            truth,
            candidate.period_days,
            candidate.epoch_bjd_tdb,
        )["status"]
        == "recovered"
    )
