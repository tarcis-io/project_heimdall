"""Offline paired characterization of simulated and observed transit candidates."""

import json
from collections import Counter
from hashlib import sha256

from heimdall.core import PosteriorState, StrategyConfig, UmbrellaConfig
from heimdall.engine import characterize_transit, infer_strategy

from .posterior import Row
from .recovery import ROOT
from .strategy_trials import STANDARD
from .umbrella_validation import SCREEN, observation

PIN = ROOT / "v12"
CASES = (7, 306, 308, 309, *range(756, 784))


def frozen() -> bool:
    return all(
        sha256((ROOT.parent / path).read_bytes()).hexdigest() == digest
        for digest, path in (
            line.split() for line in (PIN / "baseline.sha256").read_text().splitlines()
        )
    )


def trial(i: int) -> Row:
    name, group, curve, source, truth, model = observation(
        i, STANDARD if i in (7, 306) else SCREEN
    )
    cycles = (-1, 0, 10)
    plain = characterize_transit(source, cycles)
    inference = infer_strategy(
        curve,
        source,
        StrategyConfig(
            windows=UmbrellaConfig(model, centers=(0.2, 1.1, 5.0), bandwidth=1.1)
        ),
    )
    paired = characterize_transit(source, cycles, inference=inference)
    p = plain.prediction
    # Compare the nearest injected center, then advance ten injected periods.
    error = None
    if p and truth:
        offset = round(
            (p.orbit.epoch_bjd_tdb - truth.epoch_bjd_tdb) / truth.period_days
        )
        error = (
            abs(
                p.contacts[-1].center
                - (truth.epoch_bjd_tdb + (offset + 10) * truth.period_days)
            )
            * 86400
        )
    return dict(
        index=i,
        name=name,
        group=group,
        fit=source.fit.status,
        geometry=source.geometry.state if source.geometry else None,
        period=p.orbit.period_days if p else None,
        full_hours=p.full_duration_hours if p else None,
        duration_hours=p.duration_hours if p else None,
        sigma_seconds=p.contacts[-1].center_sigma_seconds if p else None,
        timing=p.timing_uncertainty if p else None,
        cycle10_error_seconds=error,
        state=paired.posterior_state,
        failures=inference.attempts[-1].failures,
        preserved=plain.source is paired.source is source
        and paired.inference is inference,
        independent=plain.prediction == paired.prediction
        and plain.posterior_state == PosteriorState.DISABLED,
        withheld=plain.grazing_mass is None
        and (paired.grazing_mass is None) == bool(inference.attempts[-1].failures)
        and not inference.calibrated,
    )


def report(rows: list[Row]) -> Row:
    checks = dict(
        frozen=frozen(),
        complete=[r["index"] for r in rows] == list(CASES),
        independent=all(r["independent"] for r in rows),
        provenance=all(r["preserved"] for r in rows),
        withholding=all(r["withheld"] for r in rows),
        both_states={r["state"] for r in rows} == {"failed", "experimental"},
        support=all((r["period"] is None) == (r["fit"] != "converged") for r in rows),
        no_numerical_errors=all("numerical_failure" not in r["failures"] for r in rows),
    )
    summary = {}
    for group in sorted({r["group"] for r in rows}):
        sample = [r for r in rows if r["group"] == group]
        errors = [
            r["cycle10_error_seconds"]
            for r in sample
            if r["cycle10_error_seconds"] is not None
        ]
        summary[group] = dict(
            total=len(sample),
            predicted=sum(r["period"] is not None for r in sample),
            timing_available=sum(r["sigma_seconds"] is not None for r in sample),
            max_cycle10_error_seconds=max(errors, default=None),
        )
    return dict(
        version="12",
        checks=checks,
        disabled=len(rows),
        posterior_states=dict(Counter(r["state"] for r in rows)),
        groups=summary,
        rows=rows,
    )


if __name__ == "__main__":
    result = report([trial(i) for i in CASES])
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(result["checks"].values()):
        raise SystemExit("Phase 12 characterization check failed")
