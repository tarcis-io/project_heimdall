"""Apply independent empirical thresholds and report held-out recovery."""

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from math import sqrt
from typing import Any

from heimdall.core import EmpiricalNull

type Row = dict[str, Any]


def interval(successes: int, total: int) -> dict[str, object]:
    """Wilson 95% interval, conditional on the fitted threshold."""
    if not total:
        return dict(count=0, total=0, fraction=None, interval=None)
    p = successes / total
    z = 1.96
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / scale
    return dict(
        count=successes,
        total=total,
        fraction=p,
        interval=(max(0.0, center - half), min(1.0, center + half)),
    )


def summarize(lines: Iterable[str], alpha: float) -> Iterator[Row]:
    rows = [json.loads(line) for line in lines]
    if not 0 < alpha < 1 or not rows or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct trial seeds and a probability in (0, 1)")
    for mission in sorted({r["mission"] for r in rows}):
        sample = [r for r in rows if r["mission"] == mission]
        if any(
            r.get("experiment") != sample[0].get("experiment")
            or r["methods"].keys() != sample[0]["methods"].keys()
            for r in sample
        ):
            raise ValueError("Do not mix search procedures within a calibration")
        for method in sample[0]["methods"]:
            calibration = EmpiricalNull(
                tuple(
                    r["methods"][method]["maximum"]
                    for r in sample
                    if r["split"] == "calibration"
                )
            )
            if alpha * (len(calibration.maxima) + 1) < 1:
                raise ValueError(
                    "Insufficient calibration controls for requested level"
                )
            counts: dict[str, list[bool]] = {}

            def add(
                name: str, flag: bool, target: dict[str, list[bool]] = counts
            ) -> None:
                target.setdefault(name, []).append(flag)

            for row in sample:
                if row["split"] == "calibration":
                    continue
                item = row["methods"][method]
                passed = calibration.probability(item["maximum"]) <= alpha
                if row["split"] == "test":
                    add("false_alarm", passed)
                    add("correlated" if row["red"] else "white", passed)
                    continue
                rank = item["rank"]
                for k in (1, 5, 10):
                    add(f"top{k}", rank is not None and rank <= k)
                primary = item["primary"] or {}
                for key in ("period_ok", "epoch_ok", "harmonic"):
                    add(key, bool(primary.get(key)))
                add("threshold_miss", rank == 1 and not passed)
                add("ranking_miss", rank is not None and rank > 1)
                add("absent", rank is None)
                hit = passed and rank == 1
                add("recovered", hit)
                t = row["truth"]
                add(f"ppm_{round(t['depth_percent'] * 10000)}", hit)
                if t["depth_percent"] <= 0.01:
                    hours = t["duration_hours"]
                    add(
                        "short" if hours < 4 else "medium" if hours < 8 else "long", hit
                    )
            yield dict(
                mission=mission,
                method=method,
                alpha=alpha,
                controls=len(calibration.maxima),
                cutoff_exclusive=sorted(calibration.maxima, reverse=True)[
                    int(alpha * (len(calibration.maxima) + 1)) - 1
                ],
                **{
                    key: interval(sum(flags), len(flags))
                    for key, flags in counts.items()
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.05)
    for row in summarize(sys.stdin, parser.parse_args().alpha):
        print(json.dumps(row))
