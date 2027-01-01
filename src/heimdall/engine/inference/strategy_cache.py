"""Atomic non-pickle checkpoints of completed independent chains."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from heimdall.core import ChainProfile, InferenceStrategy, InvalidInput, StrategyConfig

from ..modeling.transit import Vector
from .adaptation import fingerprint
from .continuum import LocalDensity
from .strategy_kernel import Trace, run_chain


def cached_chain(
    target: LocalDensity,
    starts: Vector,
    index: int,
    window: int,
    method: InferenceStrategy,
    c: StrategyConfig,
    folder: Path | None,
) -> Trace:
    if folder is None:
        return run_chain(target, starts, index, window, method, c)
    folder.mkdir(parents=True, exist_ok=True)
    key = sha256(
        repr(
            ("113.1", fingerprint(target, c.windows, starts), c, method, index, window)
        ).encode()
    ).hexdigest()
    path = folder / f"{key}.npz"
    if not path.exists():
        trace = run_chain(target, starts, index, window, method, c)
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            np.savez(
                f,
                samples=trace.samples,
                profile=json.dumps(asdict(trace.profile)),
                key=key,
            )
        Path(f.name).replace(path)
        return trace
    with np.load(path, allow_pickle=False) as data:
        x = data["samples"]
        values = json.loads(str(data["profile"]))
        for name in ("warmup", "rejected"):
            values[name] = tuple(tuple(row) for row in values[name])
        profile = ChainProfile(**values)
        if not (
            str(data["key"]) == key
            and x.shape == (target.config.sampler.draws, len(target.names))
            and 0 <= profile.acceptance <= 1
            and profile.calls > 0
            and all(target.valid(row) for row in x)
        ):
            raise InvalidInput("Invalid strategy checkpoint")
        return Trace(x, profile)
