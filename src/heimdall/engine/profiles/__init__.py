"""Reference and opt-in adaptive transit profiles."""

from .adaptive import ProfileEstimators, ProfileReliabilityEstimator, adaptive_profile
from .estimators import (
    EventAggregator,
    ExposureBinner,
    ProfileBaselineEstimator,
    ProfileWindowStrategy,
)
from .folding import _fold as _fold
from .folding import profile_candidates, profile_transit
from .uncertainty import ProfileUncertaintyEstimator

__all__ = [
    "EventAggregator",
    "ExposureBinner",
    "ProfileBaselineEstimator",
    "ProfileEstimators",
    "ProfileReliabilityEstimator",
    "ProfileUncertaintyEstimator",
    "ProfileWindowStrategy",
    "adaptive_profile",
    "profile_candidates",
    "profile_transit",
]
