"""Refit the first 70 percent of rows. Never use later flux to select the candidate."""

import json
from dataclasses import replace
from math import hypot

from heimdall.core import CandidateHandoff
from heimdall.engine import (
    assess_transit,
    characterize_transit,
    measure_events,
    refine_ephemeris,
)

from .geometry_archive import archive_input
from .handoff import catalog_search
from .noise_aware import normalized
from .physical import CONFIG
from .posterior import FAST, Row

TARGETS = (0, 1, 2, 3, 4, 5, 7, 8)


def chronological(i: int) -> Row:
    name, raw, _, _ = archive_input(i)
    cut = len(raw.rows) * 7 // 10
    early = replace(raw, rows=raw.rows[:cut])
    training = normalized(early)
    handoff = CandidateHandoff(catalog_search(early))
    row: Row = dict(
        index=i, name=name, split_row=cut, measurements=[], state="no_candidate"
    )
    if not handoff.selected:
        return row
    peak = handoff.selected[0].members[0].peak
    source = assess_transit(training, peak.candidate, peak.duration_hours, CONFIG, FAST)
    char = characterize_transit(source)
    result = refine_ephemeris(training, char)
    row.update(state=result.state, used=sum(not e.reason for e in result.events))
    fit = result.ephemeris
    if fit and char.prediction:
        late = normalized(replace(raw, rows=raw.rows[cut:]))
        assert late.times[0] > training.times[-1]
        orbit = char.prediction.orbit
        # Holdout centers are measured around the frozen physical prediction.
        # This is a conditional recovery check with a finite local search range.
        events = measure_events(late, orbit, CONFIG, result.settings)
        row["requested"] = len(events)
        for event in events:
            if event.observed is None:
                continue
            center, sigma = fit.predict(event.cycle)
            measured = max(event.sigma_seconds or 0, event.bootstrap_seconds or 0)
            row["measurements"].append(
                dict(
                    cycle=event.cycle,
                    error=(event.observed - center) * 86400,
                    sigma=hypot(sigma, measured),
                    measurement_sigma=measured,
                )
            )
    return row


if __name__ == "__main__":
    for index in TARGETS:
        print(
            json.dumps(chronological(index), allow_nan=False, separators=(",", ":")),
            flush=True,
        )
