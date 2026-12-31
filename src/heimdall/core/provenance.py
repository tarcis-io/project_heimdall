"""Serializable descriptions of inputs and effective pipeline settings."""

from dataclasses import dataclass

from .exceptions import InvalidInput


@dataclass(frozen=True, slots=True)
class DataProvenance:
    source: str
    revision: str

    def __post_init__(self) -> None:
        if not self.source.strip() or not self.revision.strip():
            raise InvalidInput("Source and revision are required")


@dataclass(frozen=True, slots=True)
class AlgorithmIdentity:
    name: str
    version: str

    def __post_init__(self) -> None:
        name = self.name.strip().lower()
        version = self.version.strip()
        if not name or not version:
            raise InvalidInput("Algorithm name and version are required")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "version", version)


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Requested constraints or resolved settings for one pipeline component."""

    algorithm: str
    version: str
    seed: int | None = None
    parameters: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        identity = self.identity
        object.__setattr__(self, "algorithm", identity.name)
        object.__setattr__(self, "version", identity.version)
        if self.seed is not None and (
            type(self.seed) is not int or not 0 <= self.seed < 2**64
        ):
            raise InvalidInput("Expected an unsigned 64-bit seed")
        pairs = tuple(sorted((key.strip(), value) for key, value in self.parameters))
        if len(dict(pairs)) != len(pairs) or any(not key for key, _ in pairs):
            raise InvalidInput("Parameter names must be unique and nonblank")
        object.__setattr__(self, "parameters", pairs)

    @property
    def identity(self) -> AlgorithmIdentity:
        return AlgorithmIdentity(self.algorithm, self.version)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    detector: AnalysisConfig
    stages: tuple[AnalysisConfig, ...]
    normalization: AnalysisConfig | None = None
    noise: AnalysisConfig | None = None


@dataclass(frozen=True, slots=True)
class ExecutionMetadata:
    pipeline: PipelineConfig
    heimdall_version: str
    python_version: str
    numpy_version: str
    sources: tuple[DataProvenance, ...] = ()
