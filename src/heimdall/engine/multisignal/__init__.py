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
from .preservation import JointDepthCorrection, PreservationStrategy, measure_transfer
from .recovery import recover_system, search_adaptive
from .removal import SignalRemovalStrategy, SignalRemover
from .search import OptionalInference, ResidualSearch, ResidualSearchStrategy
from .support import CoherentSupport, SignalSupportStrategy, reassess

__all__ = [
    "CoherentSupport",
    "EventAssociation",
    "JointDepthCorrection",
    "MultiSignalStrategies",
    "OptionalInference",
    "PreservationStrategy",
    "ResidualSafeguards",
    "ResidualSearch",
    "ResidualSearchStrategy",
    "ReviewOrder",
    "SignalAssociationStrategy",
    "SignalRemovalStrategy",
    "SignalRemover",
    "SignalSelectionStrategy",
    "SignalSupportStrategy",
    "StoppingStrategy",
    "measure_transfer",
    "reassess",
    "recover_system",
    "search_adaptive",
    "search_system",
]
