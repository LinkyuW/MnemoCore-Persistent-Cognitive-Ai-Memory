# MnemoCore Benchmark Suite

Local-first, pure-stdlib, zero-network benchmarks for MnemoCore's SQLite agent-memory engine, hybrid retrieval stack, and Sleep-with-Ground-Truth counterfactual evaluation.

All benchmarks run directly from a source checkout (`PYTHONPATH=src`) or an editable install (`pip install -e .`) with zero external services, zero Docker containers, and zero telemetry. The only exception is the pair of public-benchmark harnesses (`longmemeval_eval.py`, `locomo_eval.py`): outside `--dry-run` they call an OpenAI-compatible LLM endpoint that you configure, and nothing else.

## Available Benchmarks

| Script | What it measures | Quick command |
| --- | --- | --- |
| `benchmarks/retrieval_eval.py` | Recall@1, Recall@5, MRR, scope isolation against cross-scope decoys, bitemporal supersession accuracy, score-shape abstention, latency (p50/p95), `tracemalloc` peak RAM, `ScopedHDVCache` hit rate, and `pack_context` retention at 256 & 512 token budgets. | `PYTHONPATH=src python benchmarks/retrieval_eval.py` |
| `benchmarks/consequence_eval.py` | Offline synthetic Sleep-with-Ground-Truth benchmark across strictly disjoint train vs held-out splits (distinct `task_id`, `situation_key`, and `expected_answer`) at equal `context_size = 3`: consequence lift, poisoning retirement, and cross-model split-utility hiding. | `PYTHONPATH=src python benchmarks/consequence_eval.py` |
| `benchmarks/agent_memory_baseline.py` | Fresh-subprocess SQLite latency (`remember`, lexical hit/miss/selectivity, bitemporal before/after recall, `compile_context`), WAL checkpoint status, SQLite main/WAL/SHM file bytes, and sampled worker RSS with outbound network access denied. | `PYTHONPATH=src python -m benchmarks.agent_memory_baseline --smoke` |
| `benchmarks/long_horizon_eval.py` | Long-horizon, four-competency memory benchmark (default 1,000 memories plus distractors): accurate retrieval incl. zero-overlap paraphrases (FTS5+HDV vs two-stage 1-bit quantized semantic retrieval and sidecar cold-start reload), multi-hop associative reasoning (`ScopedGraphIndex` + `bitemporal_ppr` vs flat retrieval), conflict resolution and bitemporal tracking (write-time contradiction detection, current-state and historical `valid_at` recall), and selective forgetting and abstention (zero leakage after `forget()`, `quarantine()`, and `erase()` across `memory.db` and `memory.db.hybrid.db`). | `PYTHONPATH=src python benchmarks/long_horizon_eval.py --scale 1000` |
| `benchmarks/production_bench.py` | Production-scale stdlib benchmark: real SQLite and FTS5/BinaryHDV hybrid retrieval at several corpus sizes, multi-threaded `SyncAgentMemory` write contention, physical GDPR `erase()` with hash-chain verification, portable bundle round-trip, and adversarial DoS latency guards. | `PYTHONPATH=src python benchmarks/production_bench.py --scales 100 1000` |
| `benchmarks/longmemeval_eval.py` | End-to-end QA accuracy on LongMemEval (your local copy of the official dataset): per question type, abstention, context tokens, p50/p95 latency, LLM calls and estimated cost, laid out like the Mem0 paper tables. Needs an OpenAI-compatible API key unless `--dry-run`. | `PYTHONPATH=src python benchmarks/longmemeval_eval.py --dry-run` |
| `benchmarks/locomo_eval.py` | The same for LoCoMo (single-hop, multi-hop, open-domain, temporal; adversarial reported separately). | `PYTHONPATH=src python benchmarks/locomo_eval.py --dry-run` |
| `benchmarks/test_public_eval_harness.py` | Offline pytest suite for both harnesses (dry run, schema, budget guard, retry client, loaders). | `PYTHONPATH=src python -m pytest benchmarks/test_public_eval_harness.py -q` |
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

## Public benchmarks (LongMemEval, LoCoMo)

Reproducible harnesses so that MnemoCore numbers can be put next to Mem0-style reports. Everything is stdlib only (the LLM client is a small `urllib` OpenAI-compatible client in `benchmarks/_llm_eval.py`), nothing is downloaded, and no vendor prices are hard-coded.

> **No numbers are published from these harnesses until a real run exists.** `--dry-run` uses a tiny synthetic fixture and a deterministic `MockLLM`; its output is a pipeline check, not a result. The judge and answer prompts in `longmemeval_eval.py` and `locomo_eval.py` are marked `verify against the official repo prompt before publishing numbers` and must be compared with the official evaluation code before anything is quoted.

### Get the data (you must do this yourself)

Obtain the datasets from their official sources and keep them outside the repository:

- LongMemEval (Wu et al., ICLR 2025): the official release files `longmemeval_s_cleaned.json`, `longmemeval_m_cleaned.json` or `longmemeval_oracle.json`.
- LoCoMo (Maharana et al., 2024): the official release file `locomo10.json`.

Each module docstring documents the expected JSON structure, and the loaders fail with a clear message if a file does not match. The SHA-256 of the file you pass is recorded in every result JSON.

### Commands

```bash
# 1. Offline pipeline check: no key, no network, no cost
PYTHONPATH=src python benchmarks/longmemeval_eval.py --dry-run
PYTHONPATH=src python benchmarks/locomo_eval.py --dry-run --mode hybrid_fts5_extract

# 2. Small paid pilot first (key is read from the env var NAME you pass, never from a flag)
export OPENAI_API_KEY=...        # or any env var, then pass --api-key-env NAME
PYTHONPATH=src python benchmarks/locomo_eval.py --data /path/to/locomo10.json \
  --mode hybrid_fts5 --answer-model MODEL --judge-model JUDGE_MODEL \
  --answer-price-in 1.0 --answer-price-out 4.0 --judge-price-in 1.0 --judge-price-out 4.0 \
  --limit 50 --max-usd 2 --cache-dir benchmark_results/llm_cache --out benchmark_results/public

# 3. Full runs
PYTHONPATH=src python benchmarks/longmemeval_eval.py --data /path/to/longmemeval_s_cleaned.json \
  --mode hybrid_fts5 --answer-model MODEL --answer-price-in X --answer-price-out Y \
  --max-usd 25 --cache-dir benchmark_results/llm_cache
```

The prices above are placeholders: pass the current per-million-token prices of the models you use. Use `--base-url` (and `--judge-base-url`) for any OpenAI-compatible endpoint.

### Modes (`--mode`)

| Mode | What it does |
| --- | --- |
| `lexical` | `SyncAgentMemory.recall` (SQLite lexical retrieval). |
| `hybrid_fts5` | `SyncHybridMemoryRuntime.recall_with_plan` (FTS5 + HDV fusion + PPR). Refused if this SQLite build has no FTS5. |
| `hybrid_fts5_semantic` | Same plus a `SemanticEmbedder` (`fastembed`, `--embedder-model`, `--semantic-weight`). Exits with an install hint if `mnemocore[semantic]` is missing. |
| `hybrid_fts5_extract` | Write-time fact extraction: each session is summarized by the LLM into atomic facts stored with `remember_derived` (provenance back to the raw turns). Retrieval then uses the extracted facts only, like Mem0. The raw turns stay in the database as provenance sources. |

Other knobs: `--granularity turn|round|session` (ingest unit), `--token-budget` (default 2000, `pack_context`), `--top-k` (default 30), `--enable-planning` (temporal query planning, off by default because LongMemEval/LoCoMo phrases such as "last week" are relative to the question date, not today; report the setting you used), `--candidate-budget` (default 5000, runtime maximum 10000; the very large `longmemeval_m` haystacks will not fit at turn granularity, so use `--granularity round` or `session` there), `--types`, `--limit N --seed S` (seeded random sample).

### Cost control

- `--max-usd` aborts cleanly before a call whose worst case (conservative prompt estimate plus the full `max_tokens` allowance, at your prices) could exceed the budget. It refuses to start without prices. `--max-calls` caps billable calls. The partial result JSON is still written and the process exits with code 3.
- `--cache-dir` caches every LLM response by full request (model, prompts, seed, limits). Re-running after an abort, or comparing retrieval modes that produce identical judge or extraction prompts, costs nothing on a hit. Cached calls replay their original latency so p50/p95 stay honest.
- Ingestion is not free even without an LLM: each turn is one SQLite write with timestamps (roughly 7 ms per turn on a Windows laptop, about 3.5 s for a 500-turn LongMemEval-S haystack, so a full LongMemEval-S run spends on the order of half an hour just ingesting). Measure on your machine with a small `--limit`.
- `hybrid_fts5_extract` makes one extra call per session. LongMemEval haystacks contain dozens of sessions per question, so pilot with `--limit` first.
- Temperature is fixed at 0 and a `seed` is sent and recorded. `--no-temperature` omits the field for models that reject it, and `--token-param max_completion_tokens` supports newer reasoning models; neither silently changes anything else.
- Exit codes: 0 ok, 2 usage/config/dataset error, 3 budget abort, 4 LLM transport failure after retries, 130 interrupted.

### Output

One JSON per run under `--out`: config (mode, token budget, granularity, models, prices, budget; never the API key), seed, git commit and dirty flag, dataset SHA-256, per-question records (ids, type, retrieved and packed ids, context tokens, answer, verdict, evidence-session recall, latencies) and a summary: accuracy overall and per question type or category, task-averaged accuracy, mean context tokens, retrieval p50/p95, end-to-end p50/p95 (retrieval plus answer call, Mem0-style "total"), LLM calls, tokens and estimated cost. The same data is printed as two markdown tables (accuracy per category; tokens, latency, cost) in the layout of the Mem0 paper. Context tokens use MnemoCore's heuristic estimator, not a model tokenizer, and cost is an estimate from the prices you pass.

Headline conventions: LongMemEval reports all questions (abstention `_abs` questions are counted inside their type and also reported on their own); LoCoMo's headline excludes the adversarial category, which is reported separately.

## Directory Layout

```text
benchmarks/
├── __init__.py
├── _llm_eval.py
├── _public_eval.py
├── agent_memory_baseline.py
├── consequence_eval.py
├── long_horizon_eval.py
├── production_bench.py
├── locomo_eval.py
├── longmemeval_eval.py
├── retrieval_eval.py
├── test_agent_memory_baseline.py
├── test_public_eval_harness.py
└── README.md
```
