# MnemoCore Benchmark Suite

Local-first, pure-stdlib, zero-network benchmarks for MnemoCore's SQLite agent-memory engine, hybrid retrieval stack, and Sleep-with-Ground-Truth counterfactual evaluation.

All benchmarks run directly from a source checkout (`PYTHONPATH=src`) or an editable install (`pip install -e .`) with zero external services, zero Docker containers, and zero telemetry.

## Available Benchmarks

| Script | What it measures | Quick command |
| --- | --- | --- |
| `benchmarks/retrieval_eval.py` | Recall@1, Recall@5, MRR, scope isolation against cross-scope decoys, bitemporal supersession accuracy, score-shape abstention, latency (p50/p95), `tracemalloc` peak RAM, `ScopedHDVCache` hit rate, and `pack_context` retention at 256 & 512 token budgets. | `PYTHONPATH=src python benchmarks/retrieval_eval.py` |
| `benchmarks/consequence_eval.py` | Offline synthetic Sleep-with-Ground-Truth benchmark across strictly disjoint train vs held-out splits (distinct `task_id`, `situation_key`, and `expected_answer`) at equal `context_size = 3`: consequence lift, poisoning retirement, and cross-model split-utility hiding. | `PYTHONPATH=src python benchmarks/consequence_eval.py` |
| `benchmarks/agent_memory_baseline.py` | Fresh-subprocess SQLite latency (`remember`, lexical hit/miss/selectivity, bitemporal before/after recall, `compile_context`), WAL checkpoint status, SQLite main/WAL/SHM file bytes, and sampled worker RSS with outbound network access denied. | `PYTHONPATH=src python -m benchmarks.agent_memory_baseline --smoke` |
| `benchmarks/test_agent_memory_baseline.py` | Pytest contract tests verifying `agent_memory_baseline.py` schema, manifest pinning, and network denial. | `PYTHONPATH=src python -m pytest benchmarks/test_agent_memory_baseline.py -q` |

## Usage

### 1. Retrieval & Abstention Benchmark (`benchmarks/retrieval_eval.py`)

```bash
# Run all supported retrieval modes (lexical, hdv, hybrid, hybrid_fts5)
PYTHONPATH=src python benchmarks/retrieval_eval.py

# Emit machine-readable JSON
PYTHONPATH=src python benchmarks/retrieval_eval.py --json

# Run specific modes with multiple timing repetitions
PYTHONPATH=src python benchmarks/retrieval_eval.py --modes lexical hdv hybrid_fts5 --repeat 3
```

### 2. Sleep-with-Ground-Truth Benchmark (`benchmarks/consequence_eval.py`)

```bash
# Emit Markdown summary table
PYTHONPATH=src python benchmarks/consequence_eval.py

# Emit deterministic JSON metrics
PYTHONPATH=src python benchmarks/consequence_eval.py --json
```

### 3. Reproducible AgentMemory SQLite Baseline (`benchmarks/agent_memory_baseline.py`)

Every repetition executes in a fresh Python subprocess against a fresh SQLite database with DNS and outbound socket connections denied. The subprocess automatically adds `src/` to `PYTHONPATH`.

```bash
# Fast smoke profile (1 small repetition)
python -m benchmarks.agent_memory_baseline --smoke \
  --output benchmark_results/agent_memory-smoke.json

# Full baseline profile (5 fresh-process repetitions by default)
python -m benchmarks.agent_memory_baseline \
  --output benchmark_results/agent_memory.json
```

The output JSON records every raw latency sample (`remember`, `lexical_hit`, `lexical_miss`, `lexical_selectivity`, `timeline_before`, `timeline_after`, `context_compile`), checkpointed SQLite main/WAL/SHM bytes, sampled worker RSS (`min`/`mean`/`median`/`max`), and a reproducibility manifest pinning corpus hash, seed, git SHA/dirty state, Python/platform/CPU, and SQLite PRAGMAs.

## Directory Layout

```text
benchmarks/
├── __init__.py
├── agent_memory_baseline.py
├── consequence_eval.py
├── retrieval_eval.py
├── test_agent_memory_baseline.py
└── README.md
```
