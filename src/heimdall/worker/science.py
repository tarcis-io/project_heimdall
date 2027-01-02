"""Portable JSON snapshots and local FITS execution. Never deserialize Python objects."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from heimdall.core import (
    InvalidInput,
    ScienceConfig,
    ScienceResult,
    ScienceSignal,
    ScienceStage,
    ScienceState,
    TransitCandidate,
    canonical,
    digest,
)
from heimdall.engine import SciencePipeline, describe_observations, environment

from .adapters.fits import read_fits


def save_science(result: ScienceResult, path: Path) -> None:
    """Publish a complete snapshot atomically on the destination filesystem."""
    payload = asdict(result)
    for key in ("configuration", "environment", "observations"):
        payload[key] = json.loads(payload[key])
    for stage in payload["stages"]:
        stage["evidence"] = json.loads(stage["evidence"])
    text = canonical(
        dict(
            result=payload,
            fingerprint=result.fingerprint,
            checksum=digest(canonical(payload)),
        )
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        f.write(text + "\n")
    Path(f.name).replace(path)


def load_science(path: Path, expected: ScienceConfig | None = None) -> ScienceResult:
    """Reject corrupt, incompatible, or broken stage histories."""
    try:
        entry = json.loads(path.read_text(encoding="utf8"))
        data = entry["result"]
        if data["schema"] != "16.0" or digest(canonical(data)) != entry["checksum"]:
            raise ValueError("Schema or checksum mismatch")
        info = canonical(data["observations"])
        source = digest(info)
        stages = []
        for row in data["stages"]:
            record = ScienceStage(**{**row, "evidence": canonical(row["evidence"])})
            if record.input_digest != source or not 0 <= record.elapsed_seconds < float(
                "inf"
            ):
                raise ValueError("Broken history")
            stages.append(record)
            source = record.fingerprint
        signals = tuple(
            ScienceSignal(**{**r, "candidate": TransitCandidate(**r["candidate"])})
            for r in data["signals"]
        )
        result = ScienceResult(
            canonical(data["configuration"]),
            canonical(data["environment"]),
            info,
            ScienceState(data["state"]),
            tuple(stages),
            signals,
            tuple(data["limitations"]),
        )
        if result.fingerprint != entry["fingerprint"] or (
            expected and expected.manifest != result.configuration
        ):
            raise ValueError("Incompatible scientific result")
        return result
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise InvalidInput("Invalid scientific snapshot") from exc


_DEFAULT = ScienceConfig()


def run_science(
    first: Path,
    *others: Path,
    config: ScienceConfig = _DEFAULT,
    cache: Path | None = None,
) -> ScienceResult:
    """Reuse only exact content, settings and numerical library versions."""
    products = tuple(read_fits(p) for p in (first, *others))
    if cache is None:
        return SciencePipeline(config).run(products[0], *products[1:])
    info = describe_observations(products)
    runtime = environment()
    path = cache / (digest(canonical([info, runtime, config.fingerprint])) + ".json")
    if path.exists():
        saved = load_science(path, config)
        if saved.observations != info or saved.environment != runtime:
            raise InvalidInput("Wrong cached observation or runtime")
        return saved
    result = SciencePipeline(config).run(products[0], *products[1:])
    if result.state not in (ScienceState.INVALID, ScienceState.NUMERICAL) and not any(
        s.state == "failed" for s in result.stages
    ):
        save_science(result, path)
    return result
