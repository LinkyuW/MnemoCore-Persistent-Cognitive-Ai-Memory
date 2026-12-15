# MnemoCore Performance

**This is the single source of latency numbers for MnemoCore.** Other documents link here instead of repeating latencies. See [benchmarks/README.md](../benchmarks/README.md) for benchmark contracts and options.

Every benchmark here is a **deterministic synthetic test** on small generated corpora, run offline with no external service. The quality columns (recall, scope isolation, abstention) are reproducible. They check behavior and are **not real-world accuracy numbers**. The latency columns depend on the machine and vary from run to run (see below). No public LongMemEval or LoCoMo numbers exist yet; those harnesses are verified offline only (see [section 5](#5-public-benchmarks-pending)).

## Measurement environment

| Item | Value |
| --- | --- |
| Date | 2026-12-15 |
| Code | commit `c1f401a` (release/consolidation merge), package version string `6.2.0`; latencies were first measured from an uncommitted working tree and are not bit-reproducible |
| Python | CPython 3.12.10 |
| OS | Windows 11 Pro, `Windows-11-10.0.26300-SP0` |
| CPU | Intel64 Family 6 Model 197 (16 logical CPUs), local SSD |
| SQLite | 3.49.1, FTS5 available |

Each table below comes from one run on that machine unless it says otherwise. Latencies are not a service-level promise. Three consecutive `retrieval_eval.py` runs gave warm p50 between `1.87` and `2.55` ms for `hybrid` and between `0.58` and `0.80` ms for `hybrid_fts5`, so differences of roughly 2x between runs are noise. Numbers from older documents (for example `12.66 ms` warm p50 for `hybrid`) came from a different machine and load and are not comparable.

---

## 1. Retrieval & Abstention Benchmark (`benchmarks/retrieval_eval.py`)

Run against a 66-record synthetic bitemporal corpus (54 active target facts, 6 superseded bitemporal facts, 6 foreign-scope decoys) with 24 queries across `literal`, `paraphrase`, `multi_hop`, `temporal_update`, `scope_isolation` and `unanswerable`:

```bash
PYTHONPATH=src python benchmarks/retrieval_eval.py
```

| Mode | Recall@1 | Recall@5 | MRR | Scope Isolation | Abstention Acc | Cold Build (ms) | Warm p50 (ms) | Warm p95 (ms) | Cache Hit | Peak RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% | - | 0.45 | 0.70 | - | 0.004 |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% | 9.76 | 0.19 | 0.26 | 100.0% | 0.003 |
| `hybrid` | 100.0% | 100.0% | 1.000 | 100.0% | 75.0% | - | 2.16 | 4.57 | - | 0.024 |
| `hybrid_fts5` | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 8.62 | 0.76 | 1.58 | 100.0% | 0.016 |

Peak RAM is the Python `tracemalloc` peak of the retrieval step, not process RSS. A 66-record corpus says nothing about behavior on large or messy data. For scale, see section 4.

### Context packing retention (`pack_context`)

`hybrid_fts5` plus `pack_context` with IDF term weights at strict token budgets (16 positive queries):

| Token budget | Pre-pack all-evidence recall | Post-pack all-evidence recall | Avg packed tokens | Avg packed items |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 100.0% | 100.0% | 192.9 | 9.3 |
| 512 | 100.0% | 100.0% | 210.4 | 10.1 |

---

## 2. Sleep-with-Ground-Truth Consequence Benchmark (`benchmarks/consequence_eval.py`)

A synthetic, deterministic test of counterfactual learning across strictly disjoint train and held-out splits (`task_id`, `situation_key`, `expected_answer`) at equal `context_size = 3`. It has no latency component and its output was identical when re-run on 2026-12-15. It exercises `run_sleep_cycle`, which is an experimental feature (`mnemocore.experimental`).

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

Each repetition runs in a fresh Python subprocess against a fresh SQLite database with outbound network sockets denied. This run used the full profile: 5 repetitions, a 128-record corpus, 32 `remember` operations, 10 recall operations, 5 context compilations, 5 warmup operations, seed `1729`.

```bash
python -m benchmarks.agent_memory_baseline --output benchmark_results/agent_memory.json
```

| Operation | Median (ms) | p95 (ms) |
| --- | ---: | ---: |
| `remember` (single write) | 7.97 | 10.76 |
| `lexical_hit` (end-to-end query) | 4.59 | 8.13 |
| `lexical_miss` | 2.70 | 4.19 |
| `lexical_selectivity` | 14.85 | 22.85 |
| `timeline_before` (bitemporal recall) | 4.57 | 8.44 |
| `timeline_after` (bitemporal recall) | 6.37 | 9.86 |
| `context_compile` (`compile_context`) | 23.59 | 34.24 |

Storage after checkpoint: main database `397,312` bytes, WAL `0`, SHM `0`. On this machine the benchmark could not sample process RSS and fell back to `tracemalloc` (`rss_source: tracemalloc`), which reports a peak of about `0.36 MB` of Python allocations, not process memory. The output JSON records every raw sample and a manifest (corpus hash, seed, git SHA and dirty state, Python, platform, CPU, SQLite pragmas).

---

## 4. Scale curve (`benchmarks/production_bench.py`)

`AgentMemory` SQLite writes and `HybridRetriever` FTS5 plus `BinaryHDV` retrieval at three corpus sizes, plus the contention, erasure, bundle and DoS-guard checks. One run:

```bash
PYTHONPATH=src python benchmarks/production_bench.py --scales 100 1000 10000
```

| Scale | Prefilter (>1000) | Remember (ops/s) | Remember p50 / p95 (ms) | Recall p50 / p95 (ms) | Hybrid cold build (ms) | Hybrid warm p50 / p95 (ms) | DB (bytes/record) | Peak RAM (MB, `tracemalloc`) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | no | 135.7 | 7.22 / 10.18 | 3.70 / 5.88 | 94.23 | 7.10 / 9.77 | 6,554 | 0.28 |
| 1,000 | no | 130.7 | 7.43 / 10.91 | 4.48 / 6.68 | 1,363.19 | 75.00 / 87.74 | 4,399 | 1.15 |
| 10,000 | yes | 79.6 | 12.65 / 17.38 | 25.76 / 41.22 | 16,474.46 | 112.64 / 159.06 | 4,236 | 6.46 |

Reading the table honestly:

- **The hybrid columns are upper bounds.** `production_bench.py` starts `tracemalloc` before the cold build and keeps it on while the warm queries run (to report peak RAM), and tracing slows allocation-heavy Python code. `retrieval_eval.py`, by contrast, measures peak memory in a separate probe so its latencies are not distorted. The write, plain recall and DB-size columns are not affected.
- At 10,000 records a cold hybrid build (FTS index plus encoding every record) takes about 16 s on this machine, and warm hybrid retrieval is about 113 ms at p50. The 2-stage FTS5 candidate prefilter (`prefilter_threshold`, `prefilter_max_candidates`, `prefilter_recent_fallback`; see [V3_HYBRID_RUNTIME.md](V3_HYBRID_RUNTIME.md)) is active above 1,000 records.
- The v6.1.0 changelog cites `72.00 ms` cold and `41.95 ms` warm for 10,000-record retrieval with the prefilter, and a bit-parallel `BinaryHDV.encode()` that is 31x faster than the earlier bit loop. No script in this repository reproduces those figures, and `production_bench.py` measures a different quantity (its cold build includes index construction), so they were **not reproduced** here and should not be quoted as current numbers. A like-for-like re-measurement without tracing is open work (phase 1 of [ROADMAP.md](ROADMAP.md)).
- Concurrency (4 threads, 1 writer and 3 readers, 220 operations): `128.2` ops/s, overall p50 / p95 `25.87` / `62.99` ms, 0 errors.
- Physical `erase()` of 20 of 120 records took `119.56` ms with a valid hash chain afterward (121 entries, `4,570` entries/s verified).
- Portable bundle of 200 records and 2 blocks (`81.1` KB): export `36.31` ms, verify with HMAC `5.52` ms, import `90.42` ms.
- The adversarial DoS guards (`extract_entities`, `parse_temporal_query`, `AdmissionFilter` on 100 KB inputs) all finished in under `110` ms in the worst case.

---

## 5. Public benchmarks (pending)

`benchmarks/longmemeval_eval.py` and `benchmarks/locomo_eval.py` are end-to-end QA harnesses. Their offline pipeline check (`--dry-run`) and their unit tests (`benchmarks/test_public_eval_harness.py`) pass, but **no real run exists yet**, so there are no LongMemEval or LoCoMo numbers to report. The judge and answer prompts in both harnesses must be compared with the official evaluation repositories before any number is published. The roadmap lists this as the second v7 phase: [ROADMAP.md](ROADMAP.md).
