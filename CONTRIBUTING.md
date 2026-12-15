# Contributing to MnemoCore

Thank you for your interest in contributing to MnemoCore!

## Development Setup

### 1. Clone and Install

```bash
git clone https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory.git
cd MnemoCore-Persistent-Cognitive-Ai-Memory

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install core v3 package plus dev/test tooling
pip install -e ".[dev]"
```

`pyproject.toml` is the canonical source of truth for package metadata and optional extras (`dependencies = []` — the v3 core runs on Python 3.10+ stdlib alone).

## Running Tests

```bash
# Full v3 suite (the same paths as the CI test-v3 job; see docs/TEST_LANES.md)
PYTHONPATH=src python -m pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py tests/test_binary_hdv_properties.py benchmarks/test_agent_memory_baseline.py benchmarks/test_public_eval_harness.py -q

# Include the offline LongMemEval/LoCoMo harness tests too
PYTHONPATH=src python -m pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment benchmarks tests/test_version_contract.py tests/test_binary_hdv_properties.py -q

# Run with coverage (settings live in [tool.coverage.*] in pyproject.toml, fail_under = 80)
PYTHONPATH=src python -m pytest tests/agent_memory tests/hybrid --cov=src/mnemocore --cov-report=html

# Run a single test file
PYTHONPATH=src python -m pytest tests/hybrid/test_context_packer.py -v
```

### Test Requirements

- Keep core `src/mnemocore/agent_memory` and `src/mnemocore/hybrid` pure Python 3.10+ stdlib (no runtime third-party dependencies).
- All new features must include deterministic unit tests and/or Hypothesis property tests.
- Enforce exact `MemoryScope` isolation on every storage, cache, retrieval, and erasure path.

## Code Quality

Ruff is the only linter, import sorter and formatter. black, isort and flake8 are not used. All tool configuration lives in `pyproject.toml` (`[tool.ruff]`, `[tool.mypy]`, `[tool.coverage.*]`), and the `dev` extra pins the tool versions that `.pre-commit-config.yaml` and CI use.

```bash
ruff check src tests benchmarks scripts
ruff format --check --diff src tests benchmarks scripts   # drop --check --diff to apply
mypy                                              # configuration comes from pyproject.toml
PYTHONPATH=src python scripts/ops/check_links.py
PYTHONPATH=src python scripts/docs/gen_reference.py --check
```

The same checks run in the CI `lint` job. `ruff format --check` is a hard gate, so run `ruff format` before you push. If you changed an MCP tool, CLI command, constant or schema table, run `PYTHONPATH=src python scripts/docs/gen_reference.py` to refresh the generated blocks (the text between `BEGIN GENERATED` and `END GENERATED` markers) instead of editing them by hand.

### Code Style Guidelines

- Follow PEP 8. Ruff selects `E4`, `E7`, `E9`, `F` and `I` and formats at a line length of 88.
- Use `from __future__ import annotations` and explicit type hints for all public functions and dataclasses.
- Write concise docstrings for classes and public functions.
- Features that no shipped surface (CLI, MCP, REST, integrations) calls at runtime are exported from `mnemocore.experimental`, not from the top-level package, and are not covered by semver. See [docs/FEATURES.md](docs/FEATURES.md).

## Version Numbers

The canonical version authority lives in [`src/mnemocore/_version.py`](src/mnemocore/_version.py) (`__version__`, currently 7.0.0), referenced dynamically by `pyproject.toml`. At runtime, `mnemocore.__version__` and `mnemocore.api.get_version()` report this version.

## Pull Request Process

1. **Create a feature branch** from `main`:
   ```bash
   git checkout -b feat/my-change
   ```
2. **Make your changes** with clear conventional commit messages (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
3. **Ensure all v3 tests, linters, and `mypy` pass locally**.
4. **Update documentation** if public APIs or CLI/MCP behavior changed.
5. **Submit a pull request** with a concise summary and verification output.

## Project Structure

```text
src/mnemocore/
  agent_memory/   # Zero-dep bitemporal SQLite store, admission filter, erasure, timeline
  hybrid/         # FTS5/BM25 index, BinaryHDV cache & retrieval, submodular packing, conformal, PPR
  api/            # Optional v3 FastAPI app (create_v3_app) and scope authorization
  cli/            # Pure-stdlib v3 CLI (mnemocore-v3 / mnemocore-cli)
  mcp/            # Pure-stdlib stdio MCP server (mnemocore-mcp)
  integrations/   # Framework-neutral tool & adapter bindings
  _surface.py     # Private helpers shared by the CLI, MCP server, REST API and runtime
  experimental.py # Experimental exports (no semver promise)

tests/
  agent_memory/   # Core SQLite, bitemporal, erasure, admission, and export tests
  hybrid/         # FTS5, HDV cache, context packing, conformal risk, and PPR tests
  api/            # Scoped v3 HTTP API tests
  integrations/   # v3 CLI, stdio MCP, and adapter tests
  deployment/     # Release smoke & workflow contract tests
```

## License

By contributing to MnemoCore, you agree that your contributions will be licensed under the MIT License.
