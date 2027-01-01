"""Exercise the optional adapter on matched data, retaining both outcomes."""

import json

from heimdall.core import InferenceStrategy, StrategyConfig, UmbrellaConfig
from heimdall.engine import infer_strategy

from .posterior import Row
from .strategy_nested import dynamic_backend
from .strategy_trials import STANDARD, profile
from .umbrella_validation import observation


def replay(i: int) -> Row:
    _, _, curve, source, _, model = observation(i, STANDARD)
    config = StrategyConfig(
        windows=UmbrellaConfig(model, centers=(0.2, 1.1, 5.0), bandwidth=1.1),
        fallback=InferenceStrategy.NESTED,
    )
    result = infer_strategy(curve, source, config, nested=dynamic_backend)
    return {
        "index": i,
        "primary": profile(result.attempts[0]),
        "last": result.attempts[-1].strategy,
        "failures": result.attempts[-1].failures,
        "reference_calls": [r.calls for r in result.attempts[-1].nested],
        "preserved": result.source is source,
        "eligible": any(p.estimate and p.estimate.eligible for p in result.parameters),
    }


if __name__ == "__main__":
    for index in (55, 56):
        print(json.dumps(replay(index), allow_nan=False), flush=True)
