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
# Run the full v3 test suite
PYTHONPATH=src python -m pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment benchmarks/test_agent_memory_baseline.py tests/test_version_contract.py tests/test_binary_hdv_properties.py -q

# Run with coverage
PYTHONPATH=src python -m pytest tests/agent_memory tests/hybrid --cov=src/mnemocore --cov-report=html

# Run a single test file
PYTHONPATH=src python -m pytest tests/hybrid/test_context_packer.py -v
```

### Test Requirements

- Keep core `src/mnemocore/agent_memory` and `src/mnemocore/hybrid` pure Python 3.10+ stdlib (no runtime third-party dependencies).
- All new features must include deterministic unit tests and/or Hypothesis property tests.
- Enforce exact `MemoryScope` isolation on every storage, cache, retrieval, and erasure path.

## Code Quality

```bash
ruff check src tests
black --target-version py310 --check src tests
isort --profile black --check-only src tests
flake8 --max-line-length=120 --extend-ignore=E203,W503,C901,E704 src tests
mypy src/mnemocore --ignore-missing-imports --no-strict-optional
```

### Code Style Guidelines

- Follow PEP 8. CI formats with `black` and `isort --profile black` (88 characters); `flake8` and `ruff` enforce a 120-character hard limit.
- Use `from __future__ import annotations` and explicit type hints for all public functions and dataclasses.
- Write concise docstrings for classes and public functions.

## Version Numbers

The canonical version authority lives in [`src/mnemocore/_version.py`](src/mnemocore/_version.py) (`__version__`, currently 6.2.0), referenced dynamically by `pyproject.toml`. At runtime, `mnemocore.__version__` and `mnemocore.api.get_version()` report this version.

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

tests/
  agent_memory/   # Core SQLite, bitemporal, erasure, admission, and export tests
  hybrid/         # FTS5, HDV cache, context packing, conformal risk, and PPR tests
  api/            # Scoped v3 HTTP API tests
  integrations/   # v3 CLI, stdio MCP, and adapter tests
  deployment/     # Release smoke & workflow contract tests
```

## License

By contributing to MnemoCore, you agree that your contributions will be licensed under the MIT License.
