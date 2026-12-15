# MnemoCore Benchmark Suite

Local-first, pure-stdlib, zero-network benchmarks for MnemoCore's SQLite agent-memory engine, hybrid retrieval stack, and Sleep-with-Ground-Truth counterfactual evaluation.

All benchmarks run directly from a source checkout (`PYTHONPATH=src`) or an editable install (`pip install -e .`) with zero external services, zero Docker containers, and zero telemetry.

## Available Benchmarks

| Script | What it measures | Quick command |
| --- | --- | --- |
| `benchmarks/retrieval_eval.py` | Recall@1, Recall@5, MRR, scope isolation against cross-scope decoys, bitemporal supersession accuracy, score-shape abstention, latency (p50/p95), `tracemalloc` peak RAM, `ScopedHDVCache` hit rate, and `pack_context` retention at 256 & 512 token budgets. | `PYTHONPATH=src python benchmarks/retrieval_eval.py` |
| `benchmarks/consequence_eval.py` | Offline synthetic Sleep-with-Ground-Truth benchmark across strictly disjoint train vs held-out splits (distinct `task_id`, `situation_key`, and `expected_answer`) at equal `context_size = 3`: consequence lift, poisoning retirement, and cross-model split-utility hiding. | `PYTHONPATH=src python benchmarks/consequence_eval.py` |
| `benchmarks/agent_memory_baseline.py` | Fresh-subprocess SQLite latency (`remember`, lexical hit/miss/selectivity, bitemporal before/after recall, `compile_context`), WAL checkpoint status, SQLite main/WAL/SHM file bytes, and sampled worker RSS with outbound network access denied. | `PYTHONPATH=src python -m benchmarks.agent_memory_baseline --smoke` |
| `benchmarks/long_horizon_eval.py` | Long-horizon, four-competency memory benchmark (default 1,000 memories plus distractors): accurate retrieval incl. zero-overlap paraphrases (FTS5+HDV vs two-stage 1-bit quantized semantic retrieval and sidecar cold-start reload), multi-hop associative reasoning (`ScopedGraphIndex` + `bitemporal_ppr` vs flat retrieval), conflict resolution and bitemporal tracking (write-time contradiction detection, current-state and historical `valid_at` recall), and selective forgetting and abstention (zero leakage after `forget()`, `quarantine()`, and `erase()` across `memory.db` and `memory.db.hybrid.db`). | `PYTHONPATH=src python benchmarks/long_horizon_eval.py --scale 1000` |
| `benchmarks/production_bench.py` | Production-scale stdlib benchmark: real SQLite and FTS5/BinaryHDV hybrid retrieval at several corpus sizes, multi-threaded `SyncAgentMemory` write contention, physical GDPR `erase()` with hash-chain verification, portable bundle round-trip, and adversarial DoS latency guards. | `PYTHONPATH=src python benchmarks/production_bench.py --scales 100 1000` |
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

### 4. Long-Horizon Memory Benchmark (`benchmarks/long_horizon_eval.py`)

```bash
# Default scale (1,000 memories plus distractors), Markdown summary
PYTHONPATH=src python benchmarks/long_horizon_eval.py

# Larger corpus, machine-readable JSON
PYTHONPATH=src python benchmarks/long_horizon_eval.py --scale 2500 --json
```

The semantic lane uses a deterministic pure-stdlib mock embedder by default. `--fastembed` swaps in `FastEmbedAdapter`, which requires the optional `mnemocore[semantic]` extra and therefore leaves the zero-dependency path.

### 5. Production Scale, Concurrency & GDPR Benchmark (`benchmarks/production_bench.py`)

```bash
# Two corpus sizes with Markdown tables
PYTHONPATH=src python benchmarks/production_bench.py --scales 100 1000

# Larger sizes, 4 contention threads, JSON written to a file
PYTHONPATH=src python benchmarks/production_bench.py --scales 100 1000 5000 --threads 4 --json --output bench_report.json
```

`--threads` sets the number of concurrent `SyncAgentMemory` threads in the contention test (default `4`). `--output` writes JSON when `--json` is given or the path ends in `.json`, otherwise Markdown.

## Directory Layout

```text
benchmarks/
├── __init__.py
├── agent_memory_baseline.py
├── consequence_eval.py
├── long_horizon_eval.py
├── production_bench.py
├── retrieval_eval.py
├── test_agent_memory_baseline.py
└── README.md
```
