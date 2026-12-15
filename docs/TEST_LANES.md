# MnemoCore Test Lanes & CI Reference

MnemoCore runs all required tests offline with zero external services (no Docker, Redis, Qdrant, or LLM API keys). Performance benchmarks live under `benchmarks/` and remain opt-in outside the default test run, except for the fast deterministic contract tests (`benchmarks/test_agent_memory_baseline.py`). The offline tests for the LongMemEval and LoCoMo harnesses (`benchmarks/test_public_eval_harness.py`) are not part of the CI `test-v3` command (see "Test counts" below).

---

## Required GitHub Actions CI Lanes (`.github/workflows/ci.yml`)

Every push and pull request targeting `main` or `develop` runs the following required jobs on `ubuntu-latest`:

| Job | Scope | Commands |
| --- | --- | --- |
| **Lint & Format Check** (`lint`) | `src`, `tests` and `benchmarks` (Python 3.11, tools installed from the `dev` extra so CI, local runs and `.pre-commit-config.yaml` use the same versions) | `ruff check src tests benchmarks` (includes import sorting)<br>`ruff format --check --diff src tests benchmarks` (line length 88, hard gate)<br>`mypy` (configuration in `[tool.mypy]` in `pyproject.toml`)<br>`python scripts/ops/check_links.py` (offline relative Markdown link check)<br>`PYTHONPATH=src python scripts/docs/gen_reference.py --check` (generated documentation blocks match the code) |
| **v3 Suite (Python 3.10, 3.11, 3.12, 3.13)** (`test-v3`) | Unit, integration, API, deployment, contract and Hypothesis property suite (**1,326 tests**, see "Test counts") with coverage (`fail_under = 80` from `[tool.coverage.report]`) | `pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py tests/test_binary_hdv_properties.py benchmarks/test_agent_memory_baseline.py --cov=src/mnemocore --cov-report=xml:coverage-v3.xml --tb=short -q` |
| **Packaging smoke** (`packaging-smoke`) | Wheel and sdist build, sdist content check, clean-venv install of both, import surface and version check, entry points, PEP 561 `py.typed` marker. Folded into `ci.yml`; there is no separate packaging workflow. | `python -m build`, then in fresh virtualenvs: `pip install dist/*.whl` and `pip install dist/*.tar.gz`, `mnemocore-v3 --version`, `mnemocore-cli --version`, `mnemocore-mcp --help`, `py.typed` present |
| **Security Scan** (`security`) | Static security analysis over `src/mnemocore` | `bandit -r src/mnemocore -ll --skip B101,B601,B608` |
| **Build Status** (`build-status`) | Aggregated gate requiring `lint`, `test-v3`, `packaging-smoke` and `security` | Uploads `coverage-v3.xml` to Codecov and fails if any upstream job did not pass |

The release workflow (`.github/workflows/release-publish.yml`) runs the same suites, including the whole `tests/deployment` directory. The pre-publish smoke script `scripts/ops/agent_memory_release_smoke.py` is exercised by `tests/deployment/test_agent_memory_release_smoke.py`. There is no Docker image workflow.

---

## Test counts

Counted with `pytest --collect-only -q` on Python 3.12.10 (2026-12-15):

| Selection | Collected | Plus Hypothesis | Total |
| --- | ---: | ---: | ---: |
| CI `test-v3` command (above, `benchmarks/test_agent_memory_baseline.py` only) | 1,322 | 4 | **1,326** |
| Full local selection (adds all of `benchmarks/`, including `benchmarks/test_public_eval_harness.py`) | 1,360 | 4 | **1,364** |

The 4 Hypothesis property tests live in `tests/test_binary_hdv_properties.py`, which cannot be collected where `hypothesis` is not installed or blocked (see the Windows note below). The full local selection ran with `1359 passed, 1 skipped` (a POSIX-only permission test is skipped on Windows) in 101 s on Windows with `-p no:hypothesispytest`.

---

## Running Test Lanes Locally

### Linux / macOS (bash / zsh)

```bash
# CI-equivalent test suite (1,326 tests, including Hypothesis property tests)
PYTHONPATH=src python -m pytest \
  tests/agent_memory \
  tests/hybrid \
  tests/integrations \
  tests/api \
  tests/deployment \
  tests/test_version_contract.py \
  tests/test_binary_hdv_properties.py \
  benchmarks/test_agent_memory_baseline.py \
  -q

# Add the offline LongMemEval/LoCoMo harness tests (1,364 tests in total)
PYTHONPATH=src python -m pytest \
  tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment \
  tests/test_version_contract.py tests/test_binary_hdv_properties.py benchmarks -q

# Lint, format, types, links, generated docs (the CI lint job)
ruff check src tests benchmarks
ruff format --check --diff src tests benchmarks
mypy
python scripts/ops/check_links.py
PYTHONPATH=src python scripts/docs/gen_reference.py --check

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

> **Windows App Control / Hypothesis note**: On Windows environments where Windows App Control blocks `hypothesis`'s native `_native` extension DLL during plugin discovery, pass `-p no:hypothesispytest` and exclude the Hypothesis-only property file locally (Linux CI always runs `tests/test_binary_hdv_properties.py` in full across Python 3.10 to 3.13):
>
> ```powershell
> $env:PYTHONPATH = "src"
> python -m pytest -p no:hypothesispytest --ignore=tests/test_binary_hdv_properties.py tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py benchmarks/test_agent_memory_baseline.py -q
> ```

---

## Optional Benchmark Runs

Benchmarks are deterministic, offline, and separate from the required PR test gate. They are synthetic tests, not real-world accuracy numbers; latencies are recorded in [PERFORMANCE.md](PERFORMANCE.md).

```bash
# Retrieval, scope isolation, bitemporal update, abstention, and context packing
PYTHONPATH=src python benchmarks/retrieval_eval.py

# Sleep-with-Ground-Truth synthetic consequence, poisoning, and cross-model benchmark
PYTHONPATH=src python benchmarks/consequence_eval.py

# Fresh-subprocess SQLite latency, WAL size, and memory baseline (fast smoke profile)
python -m benchmarks.agent_memory_baseline --smoke

# Offline pipeline check of the public-benchmark harnesses (no key, no network)
PYTHONPATH=src python benchmarks/longmemeval_eval.py --dry-run
PYTHONPATH=src python benchmarks/locomo_eval.py --dry-run
```

See [benchmarks/README.md](../benchmarks/README.md) for all benchmark options.
