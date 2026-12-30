"""Check static imports, including relative imports and imports inside functions."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "heimdall"
ALLOWED = {
    "core": set(),
    "engine": {"core"},
    "service": {"core", "engine"},
    "worker": {"core", "engine"},
}


def import_targets(node, package):
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        base = resolve_name("." * node.level + (node.module or ""), package)
        if base == "heimdall":
            yield from (f"{base}.{alias.name}" for alias in node.names)
        else:
            yield base


@pytest.mark.parametrize(
    "path", sorted(ROOT.rglob("*.py")), ids=lambda path: str(path.relative_to(ROOT))
)
def test_import_boundaries(path):
    relative = path.relative_to(ROOT)
    owner = relative.parts[0] if len(relative.parts) > 1 else None
    package = ".".join(("heimdall", *relative.parent.parts))
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        for name in import_targets(node, package):
            root, _, target = name.partition(".")
            if root != "heimdall" or not target:
                continue
            dependency = target.split(".")[0]
            if dependency != owner:
                assert dependency in ALLOWED.get(owner, set()), (
                    f"{relative}:{node.lineno} imports {name}"
                )
