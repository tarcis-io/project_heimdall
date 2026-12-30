"""Enforce package boundaries on static imports, including nested imports."""

import ast
import sys
from collections.abc import Iterator
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src" / "heimdall"
ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "engine": {"core"},
    "service": {"core", "engine"},
    "worker": {"core", "engine"},
}
PUBLIC = {name: set(import_module(f"heimdall.{name}").__all__) for name in ALLOWED}
FILES = {
    ".".join(("heimdall", *path.relative_to(ROOT).with_suffix("").parts)).removesuffix(
        ".__init__"
    ): path
    for path in ROOT.rglob("*.py")
}


def imports(module: str, path: Path) -> Iterator[tuple[int, str, str]]:
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name, ""
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, base, alias.name


def allowed(owner: str, base: str, member: str) -> bool:
    root, _, target = base.partition(".")
    if root != "heimdall":
        if owner in {"core", "engine"}:
            return root in sys.stdlib_module_names or (
                owner == "engine" and root in {"numpy", "scipy", "astropy"}
            )
        return True
    dependency, _, internal = (target or member).partition(".")
    if not dependency or dependency == owner:
        return True
    return (
        dependency in ALLOWED.get(owner, set())
        and not internal
        and (not member or base == "heimdall" or member in PUBLIC[dependency])
    )


@pytest.mark.parametrize("module", sorted(FILES))
def test_import_boundaries(module: str) -> None:
    owner = module.partition(".")[2].partition(".")[0]
    for line, base, member in imports(module, FILES[module]):
        assert allowed(owner, base, member), f"{module}:{line} imports {base} {member}"


def test_no_import_cycles() -> None:
    graph: TopologicalSorter[str] = TopologicalSorter()
    for module, path in FILES.items():
        for _, base, member in imports(module, path):
            child = f"{base}.{member}"
            dependency = child if child in FILES else base
            if dependency in FILES:
                graph.add(module, dependency)
    graph.prepare()


@pytest.mark.parametrize(
    ("owner", "base", "member"),
    [
        ("engine", "heimdall", "worker"),
        ("engine", "heimdall.service", "prepare_curve"),
        ("worker", "heimdall.service", ""),
        ("service", "heimdall.worker", ""),
        ("core", "heimdall.engine", ""),
        ("core", "sqlalchemy", ""),
        ("engine", "fastapi", ""),
        ("worker", "heimdall.core.models", "Target"),
        ("service", "heimdall.core", "models"),
        ("service", "heimdall.core", "_private"),
    ],
)
def test_forbidden_imports(owner: str, base: str, member: str) -> None:
    assert not allowed(owner, base, member)
