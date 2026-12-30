# project_heimdall

The **Project Heimdall** - distributed exoplanet-hunting engine and API
for *NASA* *TESS* and *Kepler* light curves.

## Development

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
With Make installed, run `make sync` to set up the environment and `make check`
to run linting, formatting checks, type checks, and tests. Run them individually with
`make lint`, `make format-check`, `make typecheck`, or `make test`. Use `make format` to apply formatting.

You can also run the following commands directly from the repository root.

```sh
uv sync --locked
uv run --locked mypy
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Run `uv run ruff format .` to apply formatting. Use `uv add` for runtime
dependencies and `uv add --dev` for development tools. Commit changes to
`pyproject.toml` and `uv.lock` together.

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
