"""Per-cadence diagnostics for multiplicative trend removal."""

from dataclasses import dataclass, field

from .provenance import AnalysisConfig


@dataclass(frozen=True, slots=True)
class TrendEstimate:
    """A trend of one leaves unsupported rows unchanged. Indices are zero-based."""

    config: AnalysisConfig
    trend: tuple[float, ...] = field(repr=False)
    support: tuple[int, ...] = field(repr=False)
    masked_indices: tuple[int, ...] = field(repr=False)
    skipped_indices: tuple[int, ...] = field(repr=False)
    iterations: tuple[int, ...] = field(default=(), repr=False)
    converged: tuple[bool, ...] = field(default=(), repr=False)
    effective_support: tuple[float, ...] = field(default=(), repr=False)
    edge_indices: tuple[int, ...] = field(default=(), repr=False)
    # Each entry identifies an output row and the original input rows affected
    # by blind protection in that local fit. Explicit masks are kept separate.
    excluded_by_fit: tuple[tuple[int, tuple[int, ...]], ...] = field(
        default=(), repr=False
    )
    downweighted_by_fit: tuple[tuple[int, tuple[int, ...]], ...] = field(
        default=(), repr=False
    )

    degrees: tuple[int, ...] = field(default=(), repr=False)
    conditions: tuple[float | None, ...] = field(default=(), repr=False)
    fallbacks: tuple[tuple[int, tuple[str, ...]], ...] = field(default=(), repr=False)

    segment_starts: tuple[int, ...] = field(default=(), repr=False)

    @property
    def trend_range(self) -> float:
        return max(self.trend) - min(self.trend)
