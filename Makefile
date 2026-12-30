.DEFAULT_GOAL := check
.PHONY: sync check lint format-check typecheck test format
.PHONY: test-unit test-integration test-regression benchmark benchmark-evaluation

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

# Focused runs omit the full-suite coverage gate.
test-unit test-integration test-regression:
	uv run --locked pytest --no-cov tests/$(@:test-%=%)

# Full products may require network access. Keep evaluation explicit.
benchmark:
	uv run --locked benchmarks/run.py --split development

benchmark-evaluation:
	uv run --locked benchmarks/run.py --split evaluation

# Apply formatting only when requested.
format:
	uv run --locked ruff format .
