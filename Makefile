.PHONY: check sync test lint format format-check

check: lint format-check test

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
