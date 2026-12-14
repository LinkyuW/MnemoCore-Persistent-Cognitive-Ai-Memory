# MnemoCore Performance — v6.2.0

MnemoCore v6.2.0 ships a pure-stdlib local SQLite + BinaryHDV + FTS5 benchmark suite with zero external services, zero Docker containers, and zero network dependencies. See [benchmarks/README.md](../benchmarks/README.md) for benchmark contracts and options.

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

## 4. Honest Scaling Notes (1k–10k+ Records, Updated in v6.1.0)

- **Bit-parallel `BinaryHDV.encode()` (`0.20 ms/record`)**: In v6.1.0, `BinaryHDV.encode()` replaces the 256-iteration Python bit loop with a pure-stdlib bit-parallel ripple counter and `@functools.lru_cache(maxsize=8192)` feature hashing—cutting 200-record encode time from `1257.56 ms` (`6.288 ms/record`) to `40.23 ms` cold (**31.3× faster**) and `39.90 ms` warm (**31.5× faster**) with 100% bit-for-bit parity.
- **2-stage FTS5 candidate prefiltering (`16.2×` cold / `5.9×` warm at 10k)**: For `len(scoped_records) > prefilter_threshold` (`1,000` by default on `HybridRetriever`; `1,500` via `DEFAULT_RUNTIME_PREFILTER_THRESHOLD` when built through `HybridMemoryRuntime`) when `fts_index` is supplied, `HybridRetriever` fetches top FTS5 matches in SQLite C-code (`prefilter_max_candidates=300`) unioned with the `prefilter_recent_fallback=64` most recently updated records (`heapq.nlargest`), reducing 10,000-record retrieval from `1165.79 ms -> 72.00 ms` cold and `248.69 ms -> 41.95 ms` warm while preserving honest `candidate_count` and exact v6.0.0 behavior at `<= 1,000` records (the `HybridRetriever` default; the `HybridMemoryRuntime` default threshold is `1,500`).
- **Co-entity graph scaling (`max_entity_df_ratio`)**: `graph_builder.py` pairs `max_entity_df` with `max_entity_df_ratio = 0.5` (effective ceiling `effective_max_df = max(max_entity_df, ceil(n_docs * max_entity_df_ratio))`, with no fixed upper cap; pair generation is bounded separately by a corpus-scaled pair budget), preventing `co_entity` edge collapse at `1k–10k` records while bounding worst-case quadratic expansion.
- **Bitemporal PPR**: `bitemporal_ppr` scales sub-linearly with graph size.
- **ReDoS bounds**: Admission URI-credential regexes use bounded quantifiers so `256 KB` adversarial inputs scan cleanly in sub-second time (instead of quadratic backtracking).
