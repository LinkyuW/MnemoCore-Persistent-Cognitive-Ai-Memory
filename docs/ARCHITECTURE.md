# MnemoCore Architecture — v6.2.0

MnemoCore v6.2.0 is a **zero-dependency Python 3.10+ stdlib cognitive memory engine** backed by local SQLite (**Schema v3**). It provides exact multi-tenant scope isolation, bitemporal validity, hybrid lexical + hyperdimensional + associative retrieval, prompt-cache-stable context compilation, counterfactual utility learning, OWASP ASI06 provenance anti-laundering & quarantine forensics, and cryptographic GDPR erasure with zero external services required.

---

## System Overview

```mermaid
flowchart TD
    Client["AI Agent / Application"]
    Py["Python API<br/>AgentMemory / SyncAgentMemory / HybridMemoryRuntime"]
    MCP["MCP stdio Server<br/>mnemocore-mcp"]
    CLI["CLI<br/>mnemocore-v3"]
    HTTP["Optional FastAPI Adapter<br/>mnemocore[server]"]

    Client --> Py
    Client --> MCP
    Client --> CLI
    Client --> HTTP

    MCP --> Py
    CLI --> Py
    HTTP --> Py

    subgraph Engine["Pure-Stdlib Cognitive Engine (v6.2.0)"]
        Admission["Admission Control<br/>AdmissionFilter"]
        Store["SQLiteMemoryStore<br/>Schema v3 + WAL"]
        Hybrid["HybridRetriever<br/>FTS5 BM25 + ScopedHDVCache + Bitemporal PPR"]
        Compiler["Context Compiler<br/>pack_context + CacheStableContextCompiler"]
        Provenance["ASI06 Provenance & Quarantine<br/>SourceTrust + Blast Radius"]
        Utility["Counterfactual Utility & Sleep<br/>UtilityLedger + run_sleep_cycle (experimental)"]
        Review["Assisted Review<br/>MemoryReviewSession (Proposals-Only)"]
        Planner["Retrieval Planner<br/>plan_retrieval (intent-aware)"]
        Conflicts["Contradiction Detection (experimental)<br/>find_contradictions / detect_contradictions"]
        Dreamer["Dreamer<br/>plan stable, model execution experimental"]
        Onboarding["Onboarding<br/>plan_onboarding / apply_onboarding"]
        Sidecar[("Hybrid Sidecar<br/>rebuildable .hybrid.db file")]
    end

    Py --> Engine
```

---

## Storage Architecture (SQLite Schema v3)

All state is persisted in a single local SQLite database (`SCHEMA_VERSION = 3`) in WAL mode with strict schema-fingerprint validation on open.

### Core Tables

| Table | Purpose |
| --- | --- |
| `memories` | Current memory state (`id`, `scope_key`, `tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id`, `kind`, `content`, `metadata_json`, `status`, `confidence`, `observed_at`, `valid_from`, `valid_to`, `created_at`, `updated_at`). Supersession bookkeeping (`superseded_at`, `previous_valid_to`) lives on `MemoryRecord`, not in this table. |
| `memory_events` | Immutable append-only event log (`remembered`, `superseded`, `quarantined`, `forgotten`, `restored` are emitted; `reinforced` and `contradicted` are reserved and not emitted in 6.2.0) guarded by `UPDATE`/`DELETE` triggers. |
| `memory_lifecycle` | Bitemporal event-time and transaction-time intervals (`valid_from`, `valid_to`, `known_from`, `known_to`, `status`) enabling point-in-time (`known_at`, `as_of`) reconstruction. |
| `memory_fts` | Standalone FTS5 virtual table (`tokenize='unicode61'`, `memory_id UNINDEXED`) with shadow tables for fast BM25 lexical candidate retrieval. |
| `memory_relations` | Directed typed edges (`supersedes`, `derived_from`, `related`, etc.) scoped per `scope_key`. |
| `memory_evidence` | Source-memory evidence links tied to records and events. |
| `memory_history` | Per-memory chronological projection of lifecycle transitions. |
| `memory_commitments` | Per-memory 256-bit cryptographic salts (`content_salt`) and domain-separated SHA-256 commitments (`content_hash`), enabling content-free verification and cryptographic erasure. |
| `audit_journal` | Per-scope append-only SHA-256 (or optional HMAC-SHA256) hash-chained journal guarded by immutability triggers (`trg_audit_journal_immutable_update`, `trg_audit_journal_immutable_delete`). |
| `memory_utility` | Global Beta posterior counters (`alpha`, `beta`, `helped_count`, `harmed_count`, `neutral_count`, `distinct_harmful_tasks`, `retired`, `dormant`). |
| `memory_utility_context` | Hierarchical context posteriors keyed by `(memory_id, scope_key, situation_key, model_id, agent_id)` driving per-model hiding (`hidden`). |
| `memory_outcome_observations` | Verified (`counterfactual`, `verified_check`) and unverified (`online`) outcome observations with idempotency keys. |
| `memory_blocks` | Pinned core memory blocks (`label`, `value`, `description`, `char_limit`, `read_only`, `version`, `updated_at`) for agent directives/persona. |
| `memory_block_owners` | Optional single-writer ownership side table (`scope_key`, `label`, `owner_agent_id`, `updated_at`), allowlisted as an optional Schema v3 object. |

### Hybrid Projection Sidecar (`<db>.hybrid.db`)

Derived retrieval state is kept out of the authoritative database in a co-located, rebuildable SQLite sidecar (`mnemocore.hybrid.projection_store.ScopedProjectionStore`). It never holds the only copy of anything: `memory.db` remains the source of truth.

| Sidecar table | Purpose |
| --- | --- |
| `quantized_embeddings` | 1-bit sign-quantized binary vectors plus unit-norm `float32` vectors for optional two-stage semantic retrieval. |
| `graph_nodes` | Incremental per-memory entity / `BinaryHDV` / session state for `ScopedGraphIndex`. |
| `graph_edges` | Associative edges (`co_entity`, `follows`, `similar_to`) used by bitemporal PPR. |
| `projection_meta` | Exact-scope monotonic watermark (`watermark_event_seq`, `watermark_active_count`, `watermark_updated_at`) for incremental sync. |

Read-only callers (`mnemocore-mcp` without `--allow-write`) never mutate the sidecar and degrade cleanly when it does not exist. `erase()` also scrubs the sidecar, so cryptographically erased content does not survive in derived projections. See [DEPLOYMENT.md](DEPLOYMENT.md) for backup guidance.

### Generated Schema Reference

Authoritative table and column lists, generated from a freshly created database by `scripts/docs/gen_reference.py` and verified in CI:

<!-- BEGIN GENERATED: schema-tables -->
**Main database** (`SCHEMA_VERSION = 3`, FTS5 shadow tables omitted):

| Table | Kind | Columns |
| --- | --- | --- |
| `audit_journal` | table | `scope_key`, `seq`, `entry_id`, `event_type`, `memory_id`, `commitment`, `payload_json`, `prev_hash`, `entry_hash`, `created_at` |
| `memories` | table | `id`, `scope_key`, `tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id`, `kind`, `content`, `metadata_json`, `status`, `confidence`, `observed_at`, `valid_from`, `valid_to`, `created_at`, `updated_at` |
| `memory_block_owners` | table (optional, created on first use) | `scope_key`, `label`, `owner_agent_id`, `updated_at` |
| `memory_block_salts` | table (optional, created on first use) | `scope_key`, `label`, `salt` |
| `memory_blocks` | table | `scope_key`, `label`, `value`, `description`, `char_limit`, `read_only`, `version`, `updated_at` |
| `memory_commitments` | table | `memory_id`, `scope_key`, `content_salt`, `content_hash`, `metadata_hash`, `status`, `created_at` |
| `memory_events` | table | `id`, `memory_id`, `scope_key`, `tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id`, `event_type`, `payload_json`, `idempotency_key`, `occurred_at`, `created_at` |
| `memory_evidence` | table | `memory_id`, `source_memory_id`, `event_id`, `scope_key`, `relation`, `created_at` |
| `memory_fts` | FTS5 virtual table | `memory_id`, `content` |
| `memory_history` | table | `id`, `memory_id`, `event_id`, `action`, `status`, `details_json`, `created_at` |
| `memory_lifecycle` | table | `memory_id`, `scope_key`, `status`, `known_from`, `known_to`, `valid_from`, `valid_to`, `event_id`, `created_at` |
| `memory_outcome_observations` | table | `id`, `scope_key`, `memory_id`, `task_id`, `outcome`, `source`, `situation_key`, `model_id`, `agent_id`, `weight`, `verdict_json`, `idempotency_key`, `created_at` |
| `memory_relations` | table | `id`, `scope_key`, `source_id`, `target_id`, `relation_type`, `valid_from`, `valid_to`, `confidence`, `event_id`, `created_at` |
| `memory_utility` | table | `memory_id`, `scope_key`, `alpha`, `beta`, `neutral_count`, `helped_count`, `harmed_count`, `distinct_harmful_tasks`, `retrieval_count`, `last_outcome_at`, `retired`, `retired_reason`, `dormant`, `unretired_at`, `updated_at` |
| `memory_utility_context` | table | `memory_id`, `scope_key`, `situation_key`, `model_id`, `agent_id`, `alpha`, `beta`, `helped_count`, `harmed_count`, `neutral_count`, `distinct_harmful_tasks`, `hidden`, `unretired_at`, `updated_at` |

**Hybrid projection sidecar** (`<db>.hybrid.db`, rebuildable):

| Table | Kind | Columns |
| --- | --- | --- |
| `graph_edges` | table | `scope_key`, `source_id`, `target_id`, `relation_type`, `confidence`, `valid_from`, `valid_to`, `created_at` |
| `graph_nodes` | table | `scope_key`, `memory_id`, `updated_at`, `content_sha256`, `status`, `observed_at`, `created_at`, `valid_from`, `valid_to`, `session_id`, `entities_json`, `hdv_hex` |
| `projection_meta` | table | `scope_key`, `watermark_event_seq`, `watermark_active_count`, `watermark_updated_at` |
| `quantized_embeddings` | table | `scope_key`, `memory_id`, `updated_at`, `content_sha256`, `embedder_id`, `dim`, `is_zero_norm`, `binary_blob`, `float_blob` |
<!-- END GENERATED: schema-tables -->

### Exact `MemoryScope` Isolation

Every query, index, and trigger enforces exact `scope_key` boundaries (`tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id`):

- **SQL-level partitioning**: All reads (`get`, `recall`, `list`, `history`, `stats`, `compile-context`, `export`) filter explicitly by `scope_key`.
- **SQLite trigger guards**: `trg_memory_utility_scope_*`, `trg_memory_utility_context_scope_*`, and `trg_memory_outcome_scope_*` abort cross-scope inserts/updates with `sqlite3.IntegrityError`.
- **Scoped caches & indexes**: `ScopedFTSIndex` and `ScopedHDVCache` isolate both lexical postings and <!-- BEGIN GENERATED: hdv-bits -->256<!-- END GENERATED: hdv-bits -->-bit `BinaryHDV` vectors strictly per `scope_key` so foreign-scope content never leaks across tenant/user/agent/project boundaries.

---

## Retrieval & Context Compilation Pipeline

1. **Bitemporal Eligibility**: Each memory carries `[valid_from, valid_to)` (event-time validity) and transaction-time `known_from`/`known_to`. Queries default to current active facts while supporting historical point-in-time queries (`as_of`, `known_at`).
2. **Intent-Aware Planning (`plan_retrieval`)**: `HybridMemoryRuntime` runs a deterministic, zero-LLM planner first. It strips temporal phrases from the query, extracts entities, classifies the intent (`exact_lookup`, `temporal`, `associative_multihop`), decides whether PPR is worth running, and disables recency decay on explicit historical queries. The chosen intent is reported in `RetrievalObservability.intent`.
3. **Multi-Lane Hybrid Retrieval (`HybridRetriever`)**:
   - **Lexical BM25**: `ScopedFTSIndex` / SQLite `memory_fts` (`unicode61` tokenizer).
   - **Hyperdimensional Similarity**: Per-scope `ScopedHDVCache` encoding `BinaryHDV` signatures over normalized tokens/n-grams.
   - **Associative Bitemporal PPR**: Personalized PageRank over `graph_builder` co-entity and `memory_relations` graphs filtered by `is_retrievable(record, historical=...)`.
   - **Temporal Query Parsing**: `parse_temporal_query()` resolves relative phrases (`last 7 days`, `yesterday`) and `between ... and ...` clauses into valid half-open windows.
4. **Abstention Before Utility & Kind-Aware Decay**:
   - Score-shape & coverage abstention (`AbstentionConfig`) fires **before** counterfactual utility reranking so off-topic or unanswerable queries cannot be rescued by stale utility scores.
   - `DecayConfig.kind_aware()` applies Ebbinghaus decay differentiated by `MemoryKind` (fast decay for `observation` / `episode`, slow for `fact` / `decision` / `procedure`, zero decay for `preference`).
5. **Prompt-Cache-Stable Context Compilation**:
   - `pack_context()` performs token-budgeted submodular diversity packing (caller-supplied `token_budget`).
   - `CacheStableContextCompiler` lays out an append-only prefix (`memory_blocks` capped at `25 KiB` / `200` lines + append-only `ACTIVE` observations sorted by `(created_at, id)`) followed by a `CACHE_BREAKPOINT_MARKER` and dynamic per-turn recall tail, preserving 100% byte-for-byte prefix stability across turns.

---

## v6.2 Components

| Component | Module | What it does |
| --- | --- | --- |
| Retrieval planner | `mnemocore.hybrid.planner` | `plan_retrieval()` produces a `RetrievalPlan` (effective query, intent, entities, `use_ppr`, `use_decay`). Used by `HybridMemoryRuntime.recall_with_plan()`. |
| Contradiction detection (experimental) | `mnemocore.agent_memory.conflicts` | Import from `mnemocore.experimental`; no shipped surface calls it. `find_contradictions()` (pure) and `detect_contradictions()` (async, scope-checked) flag active stateful memories that a candidate write contradicts, with no LLM. Optional write-time use via `AdmissionConfig(detect_contradictions=True, auto_supersede=True)` in `admit_or_skip()`. |
| Dreamer | `mnemocore.hybrid.dream`, `dream_providers` | Opt-in, budget-bounded consolidation. Deterministic clustering and validation; an optional LLM only proposes. Never writes to storage. See [DREAM.md](DREAM.md). |
| Onboarding | `mnemocore.onboarding` | `plan_onboarding()` / `apply_onboarding()` turn guided answers into pinned core blocks and seed facts, idempotently. See [ONBOARDING.md](ONBOARDING.md). |
| Hybrid sidecar | `mnemocore.hybrid.projection_store` | Rebuildable `<db>.hybrid.db` projections (see above). |

---

## Integrity, Provenance & Learning Loops

- **OWASP ASI06 Provenance Anti-Laundering**: `Provenance` records (`source_trust`, `derived_from`, `origin`, `caveats`) enforce monotonic minimum trust (`derive_provenance` / `remember_derived`) so unverified `EXTERNAL_UNTRUSTED` inputs can never be laundered into `USER_DIRECT` or `VERIFIED_CODE` through summarization.
- **Quarantine & Blast Radius Forensics**: `quarantine()` partitions compromised memories out of default `get()`, `recall()`, `list()`, `export_bundle()`, `remember_derived()`, and `MemoryReviewSession`, while `trace_downstream()` runs cycle-safe BFS (`DownstreamBlastRadius`) over `derived_from` and `memory_relations`. `restore()` cleanly re-admits verified records.
- **Counterfactual Utility & Sleep-with-Ground-Truth** (sleep cycle is experimental): `UtilityLedger` maintains `ONLINE_RANK_WEIGHT == 0.0` so noisy online signals never mutate rank; verified `counterfactual` / `verified_check` outcomes require `>= 2` distinct harmful tasks before retiring or per-model hiding.
- **Portable Bundles & Assisted Review**: `export_bundle` / `import_bundle` produce canonical integer-milli JSON bundles (`mnemocore.portable/1`) with optional HMAC-SHA256 signatures and secret scanning; `--memory-review assisted` exposes 3 strictly read-only, budget-bounded proposal tools over out-of-band approved IDs.

---

## Further Reading

- [AGENT_MEMORY_QUICKSTART.md](AGENT_MEMORY_QUICKSTART.md) — Python quickstart and core usage patterns
- [V3_HYBRID_RUNTIME.md](V3_HYBRID_RUNTIME.md) — Hybrid retrieval, PPR, and Sleep-with-Ground-Truth details
- [CONFIGURATION.md](CONFIGURATION.md) — Typed dataclasses, CLI flags, and MCP flags
- [FORGETTING.md](FORGETTING.md) — Admission, decay, quarantine, and cryptographic erasure
- [EVENTS.md](EVENTS.md) — Immutable event log, rebuild, and hash-chained audit journal
- [PERFORMANCE.md](PERFORMANCE.md) — Measured benchmarks and scaling characteristics
