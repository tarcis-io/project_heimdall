"""Opt-in iterative transit search."""

from .association import EventAssociation, SignalAssociationStrategy
from .pipeline import (
    MultiSignalStrategies,
    ResidualSafeguards,
    ReviewOrder,
    SignalSelectionStrategy,
    StoppingStrategy,
    search_system,
)
from .removal import SignalRemovalStrategy, SignalRemover
from .search import OptionalInference, ResidualSearch, ResidualSearchStrategy

__all__ = [
    "EventAssociation",
    "MultiSignalStrategies",
    "OptionalInference",
    "ResidualSafeguards",
    "ResidualSearch",
    "ResidualSearchStrategy",
    "ReviewOrder",
    "SignalAssociationStrategy",
    "SignalRemovalStrategy",
    "SignalRemover",
    "SignalSelectionStrategy",
    "StoppingStrategy",
    "search_system",
]
