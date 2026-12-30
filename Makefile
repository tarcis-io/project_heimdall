.PHONY: check sync test lint format format-check typecheck

check: lint format-check typecheck test

sync:
	uv sync --locked

test:
	uv run --locked pytest

lint:
	uv run --locked ruff check .

format:
	uv run --locked ruff format .

format-check:
	uv run --locked ruff format --check .

typecheck:
	uv run --locked mypy
