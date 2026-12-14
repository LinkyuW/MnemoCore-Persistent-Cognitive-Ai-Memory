# MnemoCore Performance — v6.0.0

MnemoCore v6.0.0 ships a pure-stdlib local SQLite + BinaryHDV + FTS5 benchmark suite with zero external services, zero Docker containers, and zero network dependencies. See [benchmarks/README.md](../benchmarks/README.md) for benchmark contracts and options.

---

## 1. Retrieval & Abstention Benchmark (`benchmarks/retrieval_eval.py`)

Run deterministically against the 66-record synthetic bitemporal corpus (`54` active target facts, `6` superseded bitemporal facts, `6` foreign-scope decoys; `24` queries across `literal`, `paraphrase`, `multi_hop`, `temporal_update`, `scope_isolation`, and `unanswerable`):

```bash
PYTHONPATH=src python benchmarks/retrieval_eval.py
```

### Measured Latency & Quality (Python 3.12, Windows)

| Mode | Recall@1 | Recall@5 | MRR | Scope Isolation | Abstention Acc | Cold Build (ms) | Warm p50 (ms) | Warm p95 (ms) | Cache Hit | Peak RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% | - | 0.68 | 0.91 | - | 0.004 |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% | 276.88 | 2.82 | 3.86 | 100.0% | 0.007 |
| `hybrid` | 100.0% | 100.0% | 1.000 | 100.0% | 75.0% | - | 12.66 | 14.14 | - | 0.114 |
| `hybrid_fts5` | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 233.20 | 3.96 | 5.48 | 100.0% | 0.014 |

> **v6.0.0 Cache Speedup**: Integrating per-scope `ScopedHDVCache` inside `HybridMemoryRuntime` lowered `hybrid` warm p50 latency from `259.62 ms` to `~12.66–12.75 ms` (**~20x speedup**) and `hybrid_fts5` warm p50 to `~3.96–3.99 ms` with `100.0%` cache hit rate.

### Submodular Context Packing Retention (`pack_context`)

Across `hybrid_fts5` + `pack_context` with IDF term weights at strict token budgets (`16` positive queries):

- **256-token budget**: **100.0%** pre-pack and post-pack all-evidence recall (avg `192.9` tokens / `9.3` items)
- **512-token budget**: **100.0%** pre-pack and post-pack all-evidence recall (avg `210.4` tokens / `10.1` items)

---

## 2. Sleep-with-Ground-Truth Consequence Benchmark (`benchmarks/consequence_eval.py`)

Measures counterfactual learning across strictly disjoint train vs. held-out splits (`task_id`, `situation_key`, `expected_answer`) at equal `context_size = 3`:

```bash
PYTHONPATH=src python benchmarks/consequence_eval.py
```

| Scenario | Held-Out Baseline | Held-Out Post-Sleep | Coverage | Mean Tokens / Task | False Retirements | Replays |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Consequence | 16.7% | 100.0% | 100.0% -> 100.0% | 58.8 -> 30.7 (-47.9%) | 0 (retired 2/2 wrong) | 336 |
| Poisoning Resistance | 0.0% | 100.0% | 100.0% -> 100.0% | 46.5 -> 32.0 | 0 (detected 2/2 poison) | 50 |
| Cross-Model Split Utility | Model B 0.0% | Model A 100.0% / Model B 100.0% | A 100.0% / B 100.0% | 17.0 | 0 (`global_retired=False`, `hidden_B=True`) | 40 |

---

## 3. SQLite Store & Process Baseline (`benchmarks/agent_memory_baseline.py`)

Runs each repetition in a fresh Python subprocess against a fresh SQLite database with outbound network sockets denied:

```bash
python -m benchmarks.agent_memory_baseline --smoke
python -m benchmarks.agent_memory_baseline --output benchmark_results/agent_memory.json
```

Typical v6.0.0 baseline characteristics on local NVMe / SSD storage:

- **Write latency (`remember`)**: `~12.8 ms` median per single-record write (`~3.6 KB/record` on disk)
- **Lexical hit**: `~11.9 ms` median end-to-end subprocess query
- **Context compilation (`compile_context`)**: `~61.7 ms` median
- **Worker RSS delta**: `~1.3 MB` (`~32 -> 78 MB` total RSS under 10k-record ingestion)

---

## 4. Honest Scaling Notes (1k–10k Records)

- **Cold `BinaryHDV.encode()` cost**: Pure-Python `BinaryHDV.encode()` takes `~13 ms` per uncached record (`~127 s` cold encode across 10k records). Keeping `ScopedHDVCache` warm across sessions amortizes encoding down to `< 4 ms` p50 on `hybrid_fts5`.
- **Linear recall vs. corpus size**: Within a single scope, `HybridRetriever` scores active candidates in Python (`O(n)` at `1k–10k` records, unless narrowed by FTS5 prefiltering). Use `hybrid_fts5` / `ScopedFTSIndex` and keep `candidate_budget` bounded for predictable latency on large scopes.
- **Co-entity graph scaling (`max_entity_df_ratio`)**: `graph_builder.py` pairs `max_entity_df` with `max_entity_df_ratio = 0.15` (effective ceiling `effective_max_df = min(500, max(max_entity_df, int(n_docs * max_entity_df_ratio)))`), preventing `co_entity` edge collapse at `1k–10k` records while bounding worst-case quadratic expansion.
- **Bitemporal PPR**: `bitemporal_ppr` scales sub-linearly with graph size.
- **ReDoS bounds**: Admission URI-credential regexes use bounded quantifiers so `256 KB` adversarial inputs scan cleanly in sub-second time (instead of quadratic backtracking).
