# project_heimdall

The **Project Heimdall** - distributed exoplanet-hunting engine and API
for *NASA* *TESS* and *Kepler* light curves.

## Development

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
With Make installed, run `make sync` to set up the environment and `make check`
to run linting, formatting checks, and tests. Run them individually with
`make lint`, `make format-check`, or `make test`. Use `make format` to apply formatting.

You can also run the following commands directly from the repository root.

```sh
uv sync --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Run `uv run ruff format .` to apply formatting. Use `uv add` for runtime
dependencies and `uv add --dev` for development tools. Commit changes to
`pyproject.toml` and `uv.lock` together.

## Package boundaries

Each subpackage under `src/heimdall/` can grow its own internal modules.
Keep the top-level `heimdall/__init__.py` free of subpackage imports.

| Package   | Responsibility              | Allowed sibling imports     |
| --------- | --------------------------- | --------------------------- |
| `core`    | Shared types and validation | None                        |
| `engine`  | Numerical analysis          | `core`                      |
| `service` | Request handling            | `core`, optionally `engine` |
| `worker`  | Background job execution    | `core`, `engine`            |

`tests/test_architecture.py` checks these boundaries for static imports.

## Example

Run a sample job in process without an HTTP server or message broker.

```python
from heimdall.service import prepare_curve
from heimdall.worker import run_mean_flux_job

curve = prepare_curve([0, 1, 2], [1.0, 0.97, 1.0])
print(run_mean_flux_job(curve))  # 0.99
```
