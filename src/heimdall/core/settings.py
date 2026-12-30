"""Shared settings parsed from values supplied by the application."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from .exceptions import InvalidInput


@dataclass(frozen=True, slots=True)
class Settings:
    log_level: int = logging.INFO

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        level = env.get("HEIMDALL_LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise InvalidInput(f"Invalid HEIMDALL_LOG_LEVEL: {level}")
        return cls(logging.getLevelNamesMapping()[level])

    def configure_logging(self) -> None:
        """Called explicitly at process startup, never at import time."""
        logging.getLogger("heimdall").setLevel(self.log_level)
