"""Versioned empirical control distributions, bound to one search procedure."""

import json
from dataclasses import dataclass

from .exceptions import InvalidInput
from .observations import Mission
from .significance import EmpiricalNull


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    mission: Mission
    procedure: str
    generator: str
    seeds: tuple[int, ...]
    null: EmpiricalNull
    version: int = 1

    def __post_init__(self) -> None:
        seeds = tuple(self.seeds)
        if (
            type(self.version) is not int
            or self.version != 1
            or not self.procedure.strip()
            or not self.generator.strip()
        ):
            raise InvalidInput("Unknown calibration version or missing procedure")
        if (
            len(seeds) != len(self.null.maxima)
            or len(set(seeds)) != len(seeds)
            or any(type(i) is not int or i < 0 for i in seeds)
        ):
            raise InvalidInput("Expected one distinct seed per control")
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "mission", Mission(self.mission))

    def probability(
        self,
        maximum: float,
        *,
        mission: Mission,
        procedure: str,
        generator: str,
        seed: int | None = None,
    ) -> float:
        if (mission, procedure, generator) != (
            self.mission,
            self.procedure,
            self.generator,
        ) or seed in self.seeds:
            raise InvalidInput("Mismatched calibration or reused control")
        return self.null.probability(maximum)

    def cutoff(self, alpha: float) -> float:
        """Require a score strictly above the cutoff, including at ties."""
        n = len(self.seeds)
        if not 1 / (n + 1) <= alpha < 1:
            raise InvalidInput(
                "Requested probability is outside calibration resolution"
            )
        # Use the same floating comparison as probability(), even at a boundary.
        count = sum(i / (n + 1) <= alpha for i in range(1, n + 1))
        return sorted(self.null.maxima, reverse=True)[count - 1]

    def to_json(self) -> str:
        return json.dumps(
            dict(
                version=self.version,
                mission=self.mission,
                procedure=self.procedure,
                generator=self.generator,
                seeds=self.seeds,
                maxima=self.null.maxima,
            ),
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> "CalibrationProfile":
        try:
            fields = json.loads(text)
            return cls(
                version=fields.pop("version"),
                null=EmpiricalNull(tuple(fields.pop("maxima"))),
                **fields,
            )
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise InvalidInput("Invalid calibration profile") from exc
