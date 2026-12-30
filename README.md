# Project Heimdall

Heimdall is a Python framework for analyzing TESS and Kepler light curves.
The worker downloads and reads archive light curves. The engine filters
observations and identifies gaps. A separate pipeline accepts injected detectors
and tracks jobs in memory. Scientific detectors, an HTTP API and distributed
execution are planned.

## Development

Install Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
With Make installed, run `make sync` and then `make check` from the repository
root. Running `make` alone also runs all checks.

| Task | Make | Direct uv command |
| --- | --- | --- |
| Set up the environment | `make sync` | `uv sync --locked` |
| Lint | `make lint` | `uv run --locked ruff check .` |
| Check formatting | `make format-check` | `uv run --locked ruff format --check .` |
| Check types | `make typecheck` | `uv run --locked mypy` |
| Run tests with coverage | `make test` | `uv run --locked pytest` |
| Apply formatting | `make format` | `uv run --locked ruff format .` |

Use `uv add` for runtime dependencies and `uv add --dev` for development tools.
Commit changes to `pyproject.toml` and `uv.lock` together.

## TESS and Kepler data

Run `uv run --locked benchmarks/run.py` to download and check the pinned
development sample. Cached files can be reused offline. See the
[ingestion guide](docs/ingestion.md) for local FITS reading, archive search,
quality masks, benchmark splits and diagnostics. Output retains native flux
units. Normalization and transit detection are deferred.

## Quality checks

CI runs `make check` on Python 3.12, 3.13 and 3.14 on pushes and pull requests.
The full pytest suite requires 100% statement and branch coverage across
`src/heimdall`. The tests cover package boundaries, individual components,
in-process submission, reusable component contracts and Hypothesis properties.

For a focused test run, use `uv run --locked pytest --no-cov tests/unit/core`.
Run `make check` before submitting changes.

## Architecture

See [architecture and data contracts](docs/architecture.md) for package
boundaries, observation units, pipeline interfaces, job states and logging.
The pipeline requires an injected detector. Scientific algorithms are deferred.

The integration suite uses deterministic fakes for empty and populated results.
Run `uv run --locked pytest --no-cov tests/contracts tests/integration` to exercise
the interfaces without installing a detector or running a broker.
