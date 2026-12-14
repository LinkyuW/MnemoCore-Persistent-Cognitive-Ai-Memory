# MnemoCore Roadmap

> **Current Release**: **v6.0.0** (Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents)

This document tracks MnemoCore's shipped milestones and planned next phases. All core capabilities run on Python 3.10+ standard library alone (`dependencies = []`) against a single local SQLite file.

---

## Shipped Milestones

### v3.0 – v5.0: Zero-Dependency Bitemporal SQLite Foundation

- **Exact-Scope SQLite Storage**: Fail-closed `MemoryScope(tenant_id, user_id, agent_id, project_id, session_id)` enforced at both SQL and trigger levels across an acyclic 5-module SQLite store DAG.
- **Bitemporal Truth & Audit History**: Half-open `[valid_from, valid_to)` validity windows, `known_at` knowledge-time cutoffs, non-destructive `supersede()` with retroactive prior-interval replay, and full event `history()`.
- **Hybrid FTS5 + BinaryHDV Retrieval**: Rebuildable `ScopedFTSIndex` (SQLite FTS5 BM25 with pure-Python Okapi BM25 fallback), bounded exact-scope `ScopedHDVCache`, convex/RRF fusion, and channel-specific score-shape abstention.
- **Submodular Packing, Conformal Risk Control & Bitemporal PPR**: Order-invariant `pack_context()` with IDF term weights, distribution-free `calibrate_conformal_threshold()` / `apply_conformal_gate()`, and multi-hop `bitemporal_ppr()` over active relation graphs.
- **Zero-Daemon Stdio MCP & Lightweight CLI**: Pure-stdlib `mnemocore-mcp` (read-only by default, `untrusted-stored-content` payload tagging) and `mnemocore-v3` CLI.

### v6.0.0: Merit Frontier, Prompt-Cache Stability, OWASP ASI06 Provenance & Assisted Review

- **SQLite Schema v3 & Provable Forgetting**: Canonical JSON serialization, per-scope immutable SHA-256 / optional HMAC-SHA256 `audit_journal`, 256-bit salted content commitments, self-hashing content-free `StoreManifest`, and cryptographic GDPR `erase()` (salt deletion, FTS5 `rebuild` + `optimize`, `VACUUM`, `0o600` atomic file swap, optional `erase_blocks=True`) preserving hash-chain continuity.
- **Counterfactual Utility Ledger & Sleep-with-Ground-Truth**: `UtilityLedger` tracking Beta posteriors across global, situation, and per-`(model, agent)` contexts (`online` outcomes carry zero ranking/retirement weight), deterministic `run_sleep_cycle()` with leave-one-out / add-one / promotion probes and `continue_on_error`, 2-distinct-harmful-tasks retirement, per-model `hidden_for()` isolation, and `verdict_from_checks()`.
- **Prompt-Cache-Stable Context Compiler**: `compile_cache_stable_context()` and `measure_prefix_stability()` producing a deterministic append-only prefix (`< 25 KiB / 200 lines` pinned budget + explicit cache breakpoint) separated from the dynamic per-turn query tail.
- **OWASP ASI06 Provenance, Monotonic Taint & Quarantine**: `SourceTrust` hierarchy, `remember_derived()` monotonic taint propagation, `quarantine()` / `restore()` excluding suspect records from recall/export/review, and `trace_downstream()` transitive blast-radius analysis.
- **Pinned Core Memory Blocks & Single-Writer Ownership**: Always-in-context `memory_blocks` with `char_limit`, `read_only` immutable directives, optimistic CAS `expected_version`, and optional `owner_agent_id` single-writer enforcement.
- **Kind-Aware Decay, Graph Builder & NL Temporal Query Parser**: `DecayConfig.kind_aware()` per-kind half-lives, rank-space RRF strategy boosting, zero-LLM `extract_entities()` (Unicode-aware) + `infer_associative_edges()` (`max_entity_df_ratio` scaling), signal-scored `parse_temporal_query()`, 5-mode `matches_tags()`, and parameterized SQLite `compile_metadata_filter()`.
- **Portable Signed Bundles (`mnemocore.portable/1`)**: Secret-scanned export/import (`AdmissionFilter`), scope enforcement (`allow_rescope=False` default), optional HMAC-SHA256 signing (`--signing-key-env`), depth/overflow guards, and `trust_ledger=False` anti-poisoning defaults.
- **Assisted Memory Review Mode (Opt-In, Proposals-Only)**: Read-only `mnemocore-mcp --memory-review assisted` exposing only `memory_maintenance_status`, `memory_review_next`, and `memory_review_submit` over out-of-band approved IDs (`--review-approved-ids` / `--review-approved-file`) with NFKC/zero-width-hardened delimiter framing and strict token/batch/session budgets.
- **Runtime Performance**: Attached per-scope `ScopedHDVCache` to `HybridMemoryRuntime` / `SyncHybridMemoryRuntime` (`hybrid` warm p50 reduced ~20× from ~260 ms to ~12.7 ms) with pre-truncation `hidden_memory_ids` and `kind` filtering.

---

## Planned Roadmap (v6.1+ / v7)

All future additions will preserve MnemoCore's **zero-dependency stdlib core** (`dependencies = []`); heavier accelerators or neural components will remain strictly opt-in extras.

### v6.1 — Optional Semantic & Scale Extras

- **Optional Semantic Embeddings & Quantized Index Extra (`mnemocore[semantic]`)**: Pluggable dense-embedding + binary/RaBitQ quantization adapters for large corpora (> 10k records) where lexical + BinaryHDV alone is insufficient, keeping exact-scope and bitemporal guarantees intact.
- **Optional Vectorized / Accelerated HDV Encoding**: Optional NumPy/C-accelerated `BinaryHDV.encode` backend behind the existing pure-stdlib interface to eliminate cold-start encoding cost on large rebuilds while remaining bit-identical to the stdlib encoder.
- **Persistent Reviewed-Proposal Queue with Scoped Erasure**: Durable storage and human-approval workflow for proposals submitted via `--memory-review assisted`, bound to exact `MemoryScope`, revision-checked on apply, and fully covered by `erase()` and `audit_journal`.

### v7.0 — Multi-Store Federation & Advanced Evaluation

- **External Audit Anchoring Helpers**: Standardized hooks for publishing periodic `StoreManifest` / `audit_journal` head hashes to external append-only logs or transparency anchors.
- **Expanded Multi-Session Evaluation Harness**: Larger synthetic and community-contributed multi-hop, temporal-shift, and taint-containment benchmarks runnable offline with zero API cost.
- **Typed Framework Adapters**: Lightweight, zero-overhead adapter packages for LangGraph, CrewAI, PydanticAI, and coding-agent ecosystems built directly on `SyncAgentMemory` / `AgentMemory` and `mnemocore-mcp`.

---

*For historical pre-v3 HAIM design notes, see [docs/archive/README.md](archive/README.md).*
