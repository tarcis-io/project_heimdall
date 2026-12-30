.DEFAULT_GOAL := check
.PHONY: sync check lint format-check typecheck test format

# Environment setup
sync:
	uv sync --locked

# Run the same checks locally and in CI.
check: lint format-check typecheck test

lint:
	uv run --locked ruff check .

format-check:
	uv run --locked ruff format --check .

typecheck:
	uv run --locked mypy

test:
	uv run --locked pytest

# Apply formatting only when requested.
format:
	uv run --locked ruff format .
