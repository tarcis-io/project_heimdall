"""Independent-scale diagnostics on complete offline Kepler and TESS products."""

import pytest

from benchmarks.detection import SETTINGS
from benchmarks.noise_aware import normalized
from benchmarks.ranking import fixture
from heimdall.core import RankingConfig, Statistic
from heimdall.engine import (
    BLSDetector,
    Detrender,
    DurationFamily,
    evaluate_detrending,
    rank_scales,
)


@pytest.mark.parametrize(
    ("mission", "period", "dominance", "effective"),
    [
        ("Kepler", 12.168890, 0.90873, 1.204),
        ("TESS", 6.267451, 0.22198, 4.976),
    ],
)
def test_event_contributions(
    mission: str, period: float, dominance: float, effective: float
) -> None:
    curve = normalized(fixture(mission))
    evaluation = evaluate_detrending(
        curve, (Detrender(2.0),), families=(DurationFamily(1, 12, (2.0, 4.0)),)
    )
    ranked = rank_scales(
        evaluation,
        BLSDetector(SETTINGS),
        RankingConfig(Statistic.BETA, refine=2, event_weight=0.25, consensus_bonus=0.2),
    )
    primary = ranked.groups[0]
    assert {p.window_days for p in primary.members} == {2.0, 4.0}
    peak = primary.members[0]
    assert peak.peak.candidate.period_days == pytest.approx(period, abs=1e-6)
    assert peak.evidence.dominance == pytest.approx(dominance, abs=0.0001)
    assert peak.evidence.effective_events == pytest.approx(effective, abs=0.001)
    assert len(peak.evidence.events) == peak.peak.event_count == 5
    assert sum(e.samples for e in peak.evidence.events) == peak.peak.in_transit_samples
    assert peak.beta_snr and peak.duration_snr and peak.local_sde
    assert ranked.searches[peak.scale].sources
    if mission == "TESS":
        assert ranked.groups[1].harmonic_of_primary == "2:1"
