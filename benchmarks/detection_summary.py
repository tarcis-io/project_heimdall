"""Summarize JSON lines from a single detection benchmark on standard input."""

import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass


@dataclass
class Counts:
    eligible: int = 0
    recovered: int = 0
    periods: int = 0
    epochs: int = 0
    harmonics: int = 0
    outside: int = 0
    controls: int = 0
    false_alarms: int = 0
    unmatched_triggers: int = 0


def summarize(lines: Iterable[str]) -> dict[float, Counts]:
    groups: dict[float, Counts] = {}
    for line in lines:
        row = json.loads(line)
        if row["label"] == "stress":
            continue
        counts = groups.setdefault(row["width"], Counts())
        if row["label"].endswith("-null"):
            counts.controls += 1
            counts.false_alarms += int(row["accepted"])
        elif not row["matches"]:
            counts.unmatched_triggers += int(row["accepted"])
        for match in row["matches"]:
            if match["status"] == "outside":
                counts.outside += 1
                continue
            counts.eligible += 1
            counts.recovered += int(match["status"] == "recovered")
            counts.periods += int(match.get("period_ok", False))
            counts.epochs += int(match.get("epoch_ok", False))
            counts.harmonics += int(bool(match.get("harmonic")))
    return groups


if __name__ == "__main__":
    for width, counts in summarize(sys.stdin).items():
        print(
            json.dumps(
                dict(
                    width=width,
                    **asdict(counts),
                    completeness=counts.recovered / counts.eligible
                    if counts.eligible
                    else None,
                    false_alarm_fraction=counts.false_alarms / counts.controls
                    if counts.controls
                    else None,
                )
            )
        )
