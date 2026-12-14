# MnemoCore Test Lanes & CI Reference

MnemoCore runs all required tests offline with zero external services (no Docker, Redis, Qdrant, or LLM API keys). Performance benchmarks live under `benchmarks/` and remain opt-in outside the default test run, except for the fast deterministic contract tests (`benchmarks/test_agent_memory_baseline.py`).

---

## Required GitHub Actions CI Lanes (`.github/workflows/ci.yml`)

Every push and pull request targeting `main` or `develop` runs the following required jobs on `ubuntu-latest`:

| Job | Scope | Commands |
| --- | --- | --- |
| **Lint & Format Check** (`lint`) | Changed `.py` files under `src/` and `tests/`, plus full-package `mypy` | `black --target-version py310 --check --diff`<br>`isort --profile black --check-only --diff`<br>`flake8 --max-line-length=120 --extend-ignore=E203,W503,C901,E704`<br>`ruff check`<br>`mypy src/mnemocore --ignore-missing-imports --no-strict-optional` |
| **v3 Suite (Python 3.10, 3.11, 3.12)** (`test-v3`) | Full v6.2.0 unit, integration, API, deployment, contract, and Hypothesis property suite (**1,260 tests**) | `pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment/test_agent_memory_release_smoke.py tests/deployment/test_release_automation_contracts.py tests/test_version_contract.py tests/test_binary_hdv_properties.py benchmarks/test_agent_memory_baseline.py --cov=src/mnemocore --cov-report=xml:coverage-v3.xml --tb=short -q` |
| **Minimal Zero-Dep Wheel Install** (`test-minimal-install`) | Verifies the built wheel installs into a clean `venv` with zero pip dependencies | `python -m build --wheel`, installs `dist/*.whl` in a fresh venv, imports `mnemocore`, `mnemocore.agent_memory`, `mnemocore.hybrid`, and runs `mnemocore-v3 --help`, `mnemocore-mcp --help`, `mnemocore-cli --help` |
| **Security Scan** (`security`) | Static security analysis over `src/mnemocore` | `bandit -r src/mnemocore -ll --skip B101,B601,B608` |
| **Build Status** (`build-status`) | Aggregated gate requiring all four jobs above to succeed | Uploads `coverage-v3.xml` and fails if any upstream job did not pass |

---

## Running Test Lanes Locally

### Linux / macOS (bash / zsh)

```bash
# Full CI-equivalent test suite (1,260 tests, including Hypothesis property tests)
PYTHONPATH=src python -m pytest \
  tests/agent_memory \
  tests/hybrid \
  tests/integrations \
  tests/api \
  tests/deployment/test_agent_memory_release_smoke.py \
  tests/deployment/test_release_automation_contracts.py \
  tests/test_version_contract.py \
  tests/test_binary_hdv_properties.py \
  benchmarks/test_agent_memory_baseline.py \
  -q

# Targeted module lanes
PYTHONPATH=src python -m pytest tests/agent_memory -q
PYTHONPATH=src python -m pytest tests/hybrid -q
PYTHONPATH=src python -m pytest tests/integrations -q
PYTHONPATH=src python -m pytest tests/api -q
PYTHONPATH=src python -m pytest tests/deployment -q
```

### Windows PowerShell 5.1+

```powershell
$env:PYTHONPATH = "src"

# Full local suite
python -m pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py benchmarks/test_agent_memory_baseline.py -q
```

> **Windows App Control / Hypothesis note**: On Windows environments where Windows App Control blocks `hypothesis`'s native `_native` extension DLL during plugin discovery, pass `-p no:hypothesispytest` and exclude the Hypothesis-only property file locally (Linux CI always runs `tests/test_binary_hdv_properties.py` in full across Python 3.10, 3.11, and 3.12):
>
> ```powershell
> $env:PYTHONPATH = "src"
> python -m pytest -p no:hypothesispytest --ignore=tests/test_binary_hdv_properties.py tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py benchmarks/test_agent_memory_baseline.py -q
> ```

---

## Optional Benchmark Runs

Benchmarks are deterministic, offline, and separate from the required PR test gate:

```bash
# Retrieval, scope isolation, bitemporal update, abstention, and context packing
PYTHONPATH=src python benchmarks/retrieval_eval.py

# Sleep-with-Ground-Truth synthetic consequence, poisoning, and cross-model benchmark
PYTHONPATH=src python benchmarks/consequence_eval.py

# Fresh-subprocess SQLite latency, WAL size, and RSS baseline (fast smoke profile)
python -m benchmarks.agent_memory_baseline --smoke
```

See [benchmarks/README.md](../benchmarks/README.md) for all benchmark options.
