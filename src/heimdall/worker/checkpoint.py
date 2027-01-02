"""Content-addressed JSON checkpoints for independent offline jobs."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from heimdall.core import canonical, digest


def checkpoint(
    directory: Path, identity: str, payload: str | None = None
) -> str | None:
    """Atomically publish a completed payload or read a verified cache hit."""
    key = digest(identity)
    path = directory / f"{key}.json"
    if payload is None:
        try:
            data = json.loads(path.read_text())
            value: str = data["payload"]
            if isinstance(value, str) and data["checksum"] == digest(key + value):
                return value
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass
        return None
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=directory, delete=False) as tmp:
        tmp.write(canonical(dict(payload=payload, checksum=digest(key + payload))))
    Path(tmp.name).replace(path)
    return payload
