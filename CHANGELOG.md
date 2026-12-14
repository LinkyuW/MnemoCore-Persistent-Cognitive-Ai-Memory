# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [6.1.0] - 2026-12-14

### Added

- **Bit-Parallel `BinaryHDV.encode` + Feature Hash Cache (`hybrid/retrieval.py`)**: Replaced the 256-iteration inner Python bit-shift loop with a pure-stdlib bit-parallel ripple counter and `@functools.lru_cache(maxsize=8192)` feature hashing (`_hash_hdv_feature`), accelerating cold encoding from `6.288 ms/record` to `0.201 ms/record` (**31.3× faster** cold, `0.200 ms/record` / **31.5× faster** warm) while remaining 100% bit-for-bit identical across all inputs.
- **2-Stage FTS5 Candidate Prefiltering (`hybrid/retrieval.py`)**: Added `prefilter_threshold=1_000`, `prefilter_max_candidates=300`, and `prefilter_recent_fallback=64` (`heapq.nlargest` recency safety net) to `HybridRetriever`. On `10,000`-record scopes, retrieval speeds up from `1165.79 ms -> 72.00 ms` (**16.2× faster** cold) and `248.69 ms -> 41.95 ms` (**5.9× faster** warm) while keeping corpora `<= 1,000` records bit-identical and preserving honest `candidate_count`.
- **Pluggable `SemanticEmbedder` & Optional `mnemocore[semantic]` Extra (`hybrid/semantic.py`, `pyproject.toml`)**: Added pure-stdlib `SemanticEmbedder` protocol, `CallableEmbedder`, `cosine_similarity`, exact-scope `ScopedEmbeddingCache` (`EmbeddingCacheStats`), and lazy-imported `FastEmbedAdapter` (`pip install "mnemocore[semantic]"` -> `fastembed>=0.3.0`), plus `HybridRetriever` `embedder` / `embedding_cache` / `semantic_weight` blending strictly prior to abstention and utility reranking. Core `dependencies = []` remains zero-dependency.

## [6.0.0] - 2026-12-14

### Added

- **Prompt-Cache-Stable Context Compiler (`cache_context.py`)**: Added `CacheStableContextCompiler`, `compile_cache_stable_context()`, and `measure_prefix_stability()` combining `<25 KB / 200-line` pinned core boot blocks (`DEFAULT_MAX_PINNED_BYTES`, `DEFAULT_MAX_PINNED_LINES`) with an append-only active observation log (triple timestamps, provenance trust labels, escaped untrusted delimiters), `CACHE_BREAKPOINT_MARKER`, and a `pack_context()` dynamic per-turn tail—guaranteeing byte-for-byte append-only prefix stability.
- **OWASP ASI06 Provenance Anti-Laundering & Quarantine Forensics (`provenance.py`, `models.py`, `sqlite_store.py`, `client.py`)**: Added `SourceTrust`, `Provenance`, `derive_provenance()`, `extract_provenance()`, `extract_trust()`, `remember_derived()`, `trace_downstream()` (`DownstreamBlastRadius`), and reversible `quarantine()` / `restore()` (`MemoryStatus.QUARANTINED`) with monotonic taint propagation, caveat preservation, FTS/recall/export/review exclusion, deterministic `sqlite_rebuild` replay, and cycle-safe multi-hop blast-radius inspection.
- **Kind-Aware Decay & Single-Writer Core Blocks (`hybrid/retrieval.py`, `agent_memory/blocks.py`)**: Added `DecayConfig.kind_aware()` (`DEFAULT_KIND_HALF_LIVES_DAYS` from 14-day observations to non-decaying preferences) and optional `owner_agent_id` single-writer locks (`memory_block_owners`) on pinned core blocks with `MemoryConflictError` enforcement.
- **SQLite Schema v3 & Provable Forgetting**: Added canonical JSON serialization (`canonical.py`), per-scope immutable SHA-256 hash-chained audit journal (`hashchain.py`), 256-bit salted content commitments, self-hashing content-free `StoreManifest` (`manifest.py`), and `py.typed` (PEP 561). Physical `erase()` destroys salts and utility rows while keeping `verify_chain()` valid.
- **Counterfactual Utility Ledger & Check Receipts**: Added `UtilityLedger` (`utility.py`) tracking Beta posteriors across global, situation, and per-`(model, agent)` contexts with strict channel separation (online outcomes carry zero ranking/retirement weight), per-model `hidden_for()` isolation, reversible model-scoped `unretire()`, and deterministic `verdict_from_checks()` (`checks.py`).
- **Sleep with Ground Truth & Consequence Benchmark**: Added pure-stdlib counterfactual replay engine (`hybrid/sleep.py`) with leave-one-out, add-one, and promotion probes, plus the deterministic offline synthetic benchmark (`benchmarks/consequence_eval.py`) evaluating strictly disjoint train vs held-out splits at equal `context_size = 3`.
- **Pinned Core Memory Blocks & Portable Bundles (`mnemocore.portable/1`)**: Added always-in-context `memory_blocks` (`blocks.py`) with `char_limit`, `read_only` directives, and optimistic CAS `expected_version` concurrency, plus hash-verified portable bundles (`portable.py`) with atomic `AdmissionFilter` secret scanning, optional HMAC-SHA256 signing, scope enforcement, and `trust_ledger=False` defaults.
- **Zero-LLM Associative Graph Builder & Query Parser**: Added deterministic entity/identifier extraction and bounded `co_entity` / session `follows` / BinaryHDV `similar_to` edge inference (`hybrid/graph_builder.py`), plus signal-scored natural-language temporal query parsing, 5-mode tag matching, and parameterized SQLite `json_extract` metadata filtering (`hybrid/query_parser.py`).
- **Hybrid Ranking Extensions**: Added opt-in utility-aware ranking with evidence-sufficiency gating, soft access-aware memory decay (`DecayConfig`, 0.3x floor), and rank-space RRF strategy boosting (`HybridRetriever`), plus `ScopedHDVCache` reuse and pre-truncation hidden/kind filtering in `HybridMemoryRuntime`.
- **Assisted Memory Review Mode (Opt-In, Proposals-Only)**: Added read-only assisted review policy (`agent_memory/review.py`) with trusted out-of-band approval (`--review-approved-ids` / `--review-approved-file`), delimiter-framed untrusted payloads, revision checks, and token/batch/session budgets, exposed via `mnemocore-mcp --memory-review assisted` along with Claude Code / Codex templates and `examples/assisted_memory_review_demo.py`.
- **CLI & MCP Expansion**: Added `compile-context`, `quarantine`, `restore`, `trace-downstream`, `blocks`, `verify`, `manifest`, `export`, and `import` subcommands to `mnemocore-v3`, and `memory_compile_cache_context`, `memory_trace_downstream`, `memory_quarantine`, `memory_restore`, `memory_verify`, `memory_manifest`, `memory_export` (`--allow-export`), `memory_record_outcome` (strictly `online` over MCP), and `memory_blocks_*` tools to `mnemocore-mcp`.

### Fixed

- Unified `memory_utility` / `memory_utility_context` DDL between `schema.py` v3 and `utility.py`, bounded utility `delta` updates, and fixed global `unretire()` visibility across per-model summaries.
- Hardened `parse_temporal_query()` against out-of-range relative year offsets, reversed `between` ranges, and ISO timestamps with time components; added hex/ASCII pre-validation before `hmac.compare_digest` in `hashchain.py` and `manifest.py`.
- Fixed `README.md` `compute_idf_term_weights()` example, removed dead `benchmarks/memory_footprint.py`, updated `benchmarks/README.md`, added automatic `src/` `PYTHONPATH` propagation in `benchmarks/agent_memory_baseline.py`, strengthened `consequence_eval.py` and `retrieval_eval.py` probes, and guarded `.github/workflows/docker-publish.yml` when no `Dockerfile` is present.

## [5.0.0] — 2026-12-13

### Added

- **`ScopedHDVCache` & channel-specific abstention gates (v3.1)**: Bounded exact-scope LRU cache for precomputed 256-bit `BinaryHDV` vectors keyed by record ID, timestamp, content hash, and encoder version, paired with decoupled HDV-only vs lexical query-coverage abstention gates.
- **Order-invariant submodular context packing (v3.2)**: Monotone submodular coverage utility with `compute_idf_term_weights()` and `evaluate_packed_utility()`.
- **Conformal Risk Control (v3.3)**: `calibrate_conformal_threshold()` and `apply_conformal_gate()` with finite-sample upper-bound guarantees and small-sample `abstain_all` safety.
- **Bitemporal Personalized PageRank (v3.4)**: `bitemporal_ppr()` multi-hop associative discovery with `[valid_from, valid_to)` / `known_at` filtering, retroactive-supersession prior-interval replay (`superseded_at` / `previous_valid_to`), and `supersedes` / `contradicts` exclusion.
- **Public `erase()` & security hardening**: Async/sync/session `erase()` with `ErasureReceipt` SHA-256 digests and scope-filtered `DELETE`s, thread-safe `SyncAgentMemory`, POSIX `0600` database/lock permissions, NFKC + zero-width stripping + Shannon entropy secret detection in `AdmissionFilter`, trust-tagged stdio MCP (`mnemocore-mcp`), and lightweight CLI (`mnemocore-v3`).

### Changed

- Pure Python 3.10+ standard-library core (`dependencies = []` in `pyproject.toml`), with optional `[server]` (`create_v3_app`) and `[mcp]` (`mcp>=0.1.0,<2`) extras.
- Modularized `sqlite_store` into an acyclic 5-module DAG (`sqlite_writes`, `sqlite_rebuild`, `sqlite_explain`, `sqlite_recall`, `sqlite_store`).

### Removed

- Removed legacy v2 HAIM, Qdrant, Redis, Docker, Helm, and Kubernetes stacks, obsolete `requirements*.txt` files, and legacy v2 test suites.

## [3.0.0] — 2026-07-14

### Added

- **v3 hybrid-runtime milestone** — `HybridMemoryRuntime` and its explicit
  synchronous facade provide exact-scope lexical/BinaryHDV retrieval above
  AgentMemory, with a versioned scoring identifier and content-free retrieval
  observability.
- **Rebuildable cognitive derivatives** — tier and graph projections derive
  from AgentMemory records rather than creating another persistence path.
- **Validated cognitive plans** — plans and proposals carry provenance and
  confidence; the runtime marks each persisted cognitive output as synthetic.
  Invalid, cross-scope, low-confidence, or conflicting plans are rejected before
  an atomic AgentMemory write.
- **Scoped v3 API composition** — `create_v3_app()` accepts an injected
  `ScopeAuthorizer`; without one, memory routes fail closed.

### Changed

- `HAIMEngineAdapter` is the deprecated compatibility bridge for legacy
  store/query/delete flows. In the v3 migration path, `LiteEngine`
  and `Memory(profile="lite")` are removed and raise a migration error instead
  of creating unscoped memory.

### Security

- Replaced MD5-based duplicate detection in the legacy self-improvement worker
  with SHA-256.

## [2.0.0] — 2026-02-28

### Fixed

#### llm_integration.py (6 fixes)
- **Import paths**: Fixed incorrect import paths from `haim.src.core.engine` to `src.core.engine` and `haim.src.core.node` to `src.core.node`
- **Missing import**: Added `from datetime import datetime` for dynamic timestamps
- **Memory access API**: Changed `self.haim.memory_nodes.get()` to `self.haim.tier_manager.get_memory()` - using the correct API for memory access
- **Superposition query**: Replaced non-existent `superposition_query()` call with combined hypotheses retrieval path
- **Concept binding**: Replaced non-existent `bind_concepts()` with placeholder - engine has `bind_memories()` available
- **OR orchestration**: Integrated `orchestrate_orch_or()` from engine and removed workaround sorting path

#### api/main.py (1 fix)
- **Delete endpoint**: Fixed attribute reference from `engine.memory_nodes` to `engine.tier_manager.hot` - correct attribute for hot memory tier

#### engine.py (1 fix)
- **Synapse persistence**: Implemented `_save_synapses()` method that was previously an empty stub
  - Creates parent directory if it doesn't exist
  - Writes all synapses to disk in JSONL format
  - Includes all synapse attributes: `neuron_a_id`, `neuron_b_id`, `strength`, `fire_count`, `success_count`, `last_fired`
  - Handles errors gracefully with logging

### Security

#### Hardening improvements
- **Thread safety**: Added proper locking in MemoryScheduler `_execute_job()`, SAMEP `discover()`, and StrategyBank `distill_from_episode()`
- **Interrupted jobs list**: Capped at 100 entries to prevent unbounded growth
- **Docker security**: Non-root user execution, read-only root filesystem, dropped capabilities
- **Network security**: Docker compose ports bound to 127.0.0.1 only, network policies in Helm chart

### Changed

#### Phase 4.3 hardening
- **Chrono-weighting**: Uses batched node lookup instead of per-node await chain
- **include_neighbors**: Now preserves `top_k` result contract
- **Private access**: `_dream_sem._value` replaced by public `locked()` API
- **Episodic chaining**: Race reduced with serialized store path (`_store_lock`, `_last_stored_id`)
- **engine_version**: Updated to `4.3.0` in stats
- **HOT-tier time_range**: Filtering enforced in `TierManager.search()`
- **orchestrate_orch_or()**: Made async and lock-guarded

#### Config system improvements
- **Dynamic timestamps**: LLM integration now uses `datetime.now().isoformat()` instead of hardcoded timestamp
- **Config-service alignment**: All cognitive service config fields aligned to match service `getattr()` reads

### Added

#### Subconscious AI Worker (Phase 4.4+)
- **Multi-provider support**: Ollama, LM Studio, OpenAI, Anthropic integration
- **Resource guard**: CPU usage monitoring with configurable limits
- **Pulse integration**: Background cognitive processing with configurable intervals
- **aiohttp dependency**: Added for async HTTP requests to AI providers
- **psutil dependency**: Added for CPU monitoring in ResourceGuard

#### Testing improvements
- **136+ dedicated tests**: Added for Phase 4.3 regressions and new features
- **Comprehensive coverage**: Tests for all cognitive services, edge cases, and integration flows

#### Documentation
- **Ollama integration docs**: Complete setup guide for local AI model integration
- **Docker docs**: Environment variable configuration for subconscious AI

## [2.0.0] — 2026-03-01

### Added

#### Phase 5.0–5.4: Cognitive Memory Architecture
- **SemanticStoreService** — Full Qdrant persistence, CLS-style hippocampus→neocortex consolidation, reliability decay, `find_nearby_concepts_qdrant()` with local fallback
- **EpisodicStoreService** — Temporal chain verification/repair, LTP calculation (`outcome × events × reward × decay`), max active episode enforcement, agent-scoped history eviction
- **ProceduralStoreService** — JSON disk persistence, word-overlap semantic matching, `create_procedure_from_episode()` bridge, outcome recording with boost/penalty, reliability decay
- **SelfImprovementWorker** — Phase 0 dry-run worker with 5 validation gates (semantic drift, fact safety, structure, policy, resource), candidate selection, rule-based proposals, 7 metrics counters, decision audit logging, backpressure detection
- **Pulse Loop** — All 7 cognitive phases implemented: WM maintenance, episodic chaining, semantic refresh, gap detection, insight generation, procedure refinement, meta self-reflection
- **Cognitive Configuration** — 6 frozen config dataclasses (`WorkingMemoryConfig`, `EpisodicConfig`, `SemanticConfig`, `ProceduralConfig`, `MetaMemoryConfig`, `SelfImprovementConfig`) wired into `HAIMConfig`
- **Engine Integration** — `procedural_store` and `meta_memory` wired via DI container; lazy-loaded cognitive accessors (`get_context_prioritizer`, `get_future_simulator`, `get_forgetting_analytics`)
- **Cognitive Health** — `cognitive_services` section added to `health_check()` with stats from all stores

#### Phase 6: Research-Backed Cognitive Services
- **StrategyBank** (Reasoning Bank) — 5-phase closed loop for strategy distillation: Evaluate→Select→Apply→Distill→Store. Bayesian confidence tracking, 60/40 positive/negative exemplar balance, category/tag indexing, disk persistence, capacity enforcement
- **KnowledgeGraph** — Bidirectional semantic graph with spreading activation, edge weight decay, reciprocal linking, community detection (label propagation), subgraph extraction, activation snapshots, max 50k nodes
- **MemoryScheduler** (MemoryOS) — Priority-queue job scheduler for memory operations: consolidation, pruning, linking, decay, health checks. Memory interrupts for critical information, system load awareness with automatic load shedding, stale job expiry, health-based lifecycle scoring (STM→MTM→LTM)
- **SAMEP** (Shared Associative Memory Exchange Protocol) — Multi-agent memory sharing with HMAC integrity verification, access control (NONE/READ/WRITE/ADMIN), tier-based visibility, semantic search via word overlap, access auditing
- **Pulse Loop Extended** — 4 new research phases: strategy refinement (Phase 8), graph maintenance (Phase 9), scheduler tick (Phase 10), exchange sync (Phase 11)

#### Testing
- 200+ new tests across Phase 5 and Phase 6 covering all services, edge cases, integration flows, and regression guards
- Full test suite: **1291 tests passing**

### Changed

- **Config system** — 41 frozen dataclasses organized with §1–§9 section markers. All cognitive service config fields aligned to match service `getattr()` reads (eliminates silent fallback-to-default bugs)
- **Pulse loop** — Expanded from 7 to 11 cognitive phases
- **Container** — `build_container()` now wires all Phase 6 services with config injection
- **Engine** — Constructor accepts 4 new DI params: `strategy_bank`, `knowledge_graph`, `memory_scheduler`, `memory_exchange`

### Fixed

- **Config-service alignment** — 5 critical field-name mismatches fixed where YAML config values were silently ignored (services always fell back to hardcoded defaults)
- **Thread safety** — `_execute_job()` in MemoryScheduler now wraps `_active_job` and `_completed_count` mutations inside lock; `discover()` in SAMEP wraps `access_count` mutations inside lock; `distill_from_episode()` in StrategyBank moves ratio check inside lock
- **Pulse scheduler_tick** — Fixed bug where `process_tick()` dict return was logged as an integer; now extracts `result.get('processed', 0)`
- **Interrupted jobs list** — Capped at 100 entries to prevent unbounded growth
- **Unused imports** — Cleaned across 5 service files (hashlib, asdict, Literal, Callable, Iterable, Set, Tuple, traceback)

### Removed

- Obsolete debug/temp files: `error_log.txt`, `failed_*.txt`, `test_*.txt`, `coverage.json`, `phase 6.md.md`
- Leaked temp directories: `.tmp_phase43_tests/`, `.tmp_pytest/`, `pytest_base_temp/`, `MagicMock/`, `test_data_perf/`
- Debug scripts: `mnemocore_verify.py`, `test_qdrant_scores.py`
- Obsolete docs: `docs/Aggera som en innovatör och en senior arkitekt ino.md`

## [Unreleased]

### Deprecated

#### Float HDV deprecation (src/core/hdv.py)
- **HDV class**: All public methods now emit `DeprecationWarning` when called
- **Migration path**: Use `BinaryHDV` from `src.core.binary_hdv` instead
- **API mappings**:
  - `HDV(dimension=N)` -> `BinaryHDV.random(dimension=N)`
  - `hdv.bind(other)` -> `hdv.xor_bind(other)`
  - `hdv.unbind(other)` -> `hdv.xor_bind(other)` (XOR is self-inverse)
  - `hdv.cosine_similarity(other)` -> `hdv.similarity(other)`
  - `hdv.permute(shift)` -> `hdv.permute(shift)`
  - `hdv.normalize()` -> No-op (binary vectors are already normalized)
- **Removal timeline**: Float HDV will be removed in a future version

#### BinaryHDV compatibility shims added
- **bind()**: Alias for `xor_bind()` - for legacy API compatibility
- **unbind()**: Alias for `xor_bind()` - XOR is self-inverse
- **cosine_similarity()**: Alias for `similarity()` - returns Hamming-based similarity
- **normalize()**: No-op for binary vectors
- **__xor__()**: Enables `v1 ^ v2` syntax for binding

### Fixed

#### llm_integration.py (6 fixes)
- **Import paths**: Fixed incorrect import paths from `haim.src.core.engine` to `src.core.engine` and `haim.src.core.node` to `src.core.node`
- **Missing import**: Added `from datetime import datetime` for dynamic timestamps
- **Memory access API**: Changed `self.haim.memory_nodes.get()` to `self.haim.tier_manager.get_memory()` at lines 34, 114, 182, 244, 272 - using the correct API for memory access
- **Superposition query**: Replaced non-existent `superposition_query()` call with combined hypotheses retrieval path
- **Concept binding**: Replaced non-existent `bind_concepts()` with placeholder - engine has `bind_memories()` available
- **OR orchestration**: Integrated `orchestrate_orch_or()` from engine and removed workaround sorting path

#### api/main.py (1 fix)
- **Delete endpoint**: Fixed attribute reference from `engine.memory_nodes` to `engine.tier_manager.hot` at line 229 - correct attribute for hot memory tier

#### engine.py (1 fix)
- **Synapse persistence**: Implemented `_save_synapses()` method (lines 369-390) that was previously an empty stub
  - Creates parent directory if it doesn't exist
  - Writes all synapses to disk in JSONL format
  - Includes all synapse attributes: `neuron_a_id`, `neuron_b_id`, `strength`, `fire_count`, `success_count`, `last_fired`
  - Handles errors gracefully with logging

### Changed

- **Dynamic timestamps**: LLM integration now uses `datetime.now().isoformat()` instead of hardcoded timestamp `"2026-02-04"` for accurate temporal tracking
- **Phase 4.3 hardening**:
  - Chrono-weighting uses batched node lookup instead of per-node await chain
  - `include_neighbors` now preserves `top_k` result contract
  - `_dream_sem._value` private access replaced by public `locked()` API
  - Episodic chaining race reduced with serialized store path (`_store_lock`, `_last_stored_id`)
  - `engine_version` in stats updated to `4.3.0`
  - HOT-tier `time_range` filtering enforced in `TierManager.search()`
  - `orchestrate_orch_or()` made async and lock-guarded
