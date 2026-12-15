# MnemoCore Glossary

> Concise reference of core terms, data structures, and invariants in **MnemoCore v6.2.0**.

---

## Scope, Persistence & Bitemporal Model

| Term | Definition |
| --- | --- |
| **`MemoryScope`** | Frozen exact-isolation key `(tenant_id, user_id, agent_id, project_id, session_id)` compiled into a canonical `scope_key`. Enforced fail-closed across SQLite queries, triggers, FTS5/HDV caches, audit journals, blocks, and bundles. |
| **Bitemporal Truth (`[valid_from, valid_to)` & `known_at`)** | Two independent time axes on every record and relation: **valid time** (`[valid_from, valid_to)` half-open interval when a fact holds in the world) and **knowledge time** (`known_at` / `created_at` when the store learned it). Supports point-in-time replay and non-destructive `supersede()`. |
| **Supersession (`supersede()`)** | Non-destructive fact update that closes the prior record's `valid_to` at `effective_at`, marks it `superseded`, records `superseded_at` / `previous_valid_to` for retroactive time-travel replay, and links the new active record in `memory_events` and `memory_relations`. |
| **Immutable Event Ledger (`memory_events`)** | Append-only SQLite event table protected by `BEFORE UPDATE` and `BEFORE DELETE` abort triggers. Deterministic projections can be repaired from this ledger via `rebuild()`. |
| **Core Memory Block (`MemoryBlock`)** | Always-in-context named text block (`memory_blocks`) scoped to `(scope_key, label)` with `description`, `char_limit`, `read_only` immutable directive support, optimistic CAS `version` (`expected_version`), and optional single-writer `owner_agent_id`. |

---

## Hybrid Retrieval, Packing & Graph Inference

| Term | Definition |
| --- | --- |
| **`BinaryHDV`** | Pure-stdlib deterministic <!-- BEGIN GENERATED: hdv-bits -->256<!-- END GENERATED: hdv-bits -->-bit binary hypervector encoder hashing tokens and character trigrams via SHA-256 majority voting. Similarity is normalized Hamming similarity (`1 - (a ^ b).bit_count() / 256`). |
| **`ScopedHDVCache`** | Bounded per-scope LRU cache of precomputed `BinaryHDV` vectors keyed by `(record.id, record.updated_at, content_sha256, encoder_version)`. Used by both `HybridRetriever` and `HybridMemoryRuntime` with strict `ExactScopeError` isolation. |
| **`ScopedFTSIndex`** | Rebuildable per-scope SQLite FTS5 BM25 lexical index with an automatic pure-Python Okapi BM25 fallback when SQLite is built without `fts5`. |
| **Abstention Gate (`AbstentionConfig`)** | Channel-specific score-shape abstention that separates raw evidence sufficiency from utility reranking so weak or unanswerable queries abstain cleanly and weak candidates can never outrank valid ones. |
| **Conformal Risk Control** | Experimental (`mnemocore.experimental`). Finite-sample distribution-free abstention threshold calibration (`calibrate_conformal_threshold()`, `apply_conformal_gate()`) with small-sample `abstain_all` safety. |
| **Submodular `pack_context()`** | Order-invariant monotone submodular coverage packer with `compute_idf_term_weights()` and `evaluate_packed_utility()` that packs diverse, non-redundant hits into a strict token budget. |
| **Prompt-Cache-Stable Context Compiler (`CacheStableContextCompiler`)** | Deterministic context builder (`compile_cache_stable_context()`) that places pinned blocks (bounded by `max_pinned_bytes` / `max_pinned_lines`) and canonical active memories into an append-only prefix before a cache breakpoint, keeping dynamic per-turn retrieval hits in the tail to maximize LLM prompt-cache hit rates. |
| **Bitemporal PPR (`bitemporal_ppr()`)** | Scope-locked, time-bounded Personalized PageRank over memory relation graphs excluding invalidation edges (`supersedes`, `contradicts`) and reconstructing minimum-hop provenance paths. |
| **Zero-LLM Graph Builder (`graph_builder`)** | Pure-stdlib entity extractor (`extract_entities()`, Unicode-aware) and associative edge builder (`infer_associative_edges()`) emitting IDF-weighted `co_entity`, chronological session `follows`, and BinaryHDV `similar_to` edges bounded by `max_edges_per_node` and `max_entity_df_ratio`. |
| **Kind-Aware Decay (`DecayConfig.kind_aware()`)** | Opt-in soft recency and access-aware score multiplier floored at `0.3` with per-`MemoryKind` half-lives (<!-- BEGIN GENERATED: decay-half-lives-inline -->`observation` 14.0 days, `episode` 21.0 days, `summary` 45.0 days, `decision` 90.0 days, `fact` 90.0 days, `procedure` 180.0 days<!-- END GENERATED: decay-half-lives-inline -->). Only <!-- BEGIN GENERATED: zero-decay-kinds -->`preference`<!-- END GENERATED: zero-decay-kinds --> is non-decaying. See [CONFIGURATION.md](CONFIGURATION.md#2-kind-aware-ebbinghaus-decay-decayconfig). |

---

## Trust, Provenance, Quarantine & Security

| Term | Definition |
| --- | --- |
| **`SourceTrust`** | Ordered provenance trust tier attached to memories, from least to most trusted: <!-- BEGIN GENERATED: source-trust-order -->`EXTERNAL_UNTRUSTED` < `TOOL_OUTPUT` = `DERIVED_SUMMARY` < `VERIFIED_CODE` < `USER_DIRECT`<!-- END GENERATED: source-trust-order --> (`=` marks tiers that share a rank). Governs taint tracking and blast-radius auditing. |
| **Monotonic Taint Propagation** | Invariant enforced by `remember_derived()`: a derived memory's effective trust can never exceed the minimum `SourceTrust` of its source memories, preventing untrusted external content from being laundered into high-trust facts. |
| **Quarantine (`quarantine()` / `restore()`)** | Reversible containment status (`MemoryStatus.QUARANTINED`) that immediately excludes a suspect record from default recall, `HybridMemoryRuntime`, bundle export, and assisted review without erasing its audit history. |
| **`DownstreamBlastRadius` (`trace_downstream()`)** | Structured lineage report listing every memory transitively derived from a suspect root memory ID so operators can inspect and quarantine affected downstream summaries. |
| **`AdmissionFilter`** | Opt-in pre-write content guard screening secrets/API keys (including ReDoS-safe URI credential and whitespace-split token checks), high-entropy tokens, stack traces, bulk dumps, and BinaryHDV near-duplicates. |
| **Salted Hashchain & HMAC Audit Journal (`audit_journal`)** | Per-scope append-only SHA-256 (or optional HMAC-SHA256) hash chain recording content-free lifecycle events and 256-bit salted content commitments (`memory_commitments`). Supports `verify_chain(expected_head_hash=...)` anti-truncation verification and self-hashing `StoreManifest` (`manifest()`). |
| **Cryptographic Erasure (`erase()`)** | Scope-locked physical deletion under a cross-process sidecar lock that removes target memories, destroys their 256-bit salts and utility rows, compacts FTS5 (`rebuild` + `optimize`) and SQLite (`VACUUM`), atomically swaps the `0o600` file, and logs a content-free `erased` journal entry so `verify_chain()` remains valid. |
| **Portable Bundle (`mnemocore.portable/1`)** | Canonical JSON export/import format (`export_bundle()`, `verify_bundle()`, `import_bundle()`) with `body_sha256` integrity, optional `hmac_sha256` authenticity, atomic `AdmissionFilter` secret scanning, exact scope enforcement (`allow_rescope=False`), and `trust_ledger=False` defaults. |

---

## Counterfactual Merit & Assisted Review

| Term | Definition |
| --- | --- |
| **Counterfactual Utility (`UtilityLedger`)** | Per-scope ledger tracking Beta posteriors across global, situation, and per-`(model, agent)` contexts. Separates verified counterfactual channels from `online` observations (which carry `0.0` ranking/retirement weight). |
| **Sleep with Ground Truth (`run_sleep_cycle()`)** | Experimental (`mnemocore.experimental`). Offline deterministic verifier replay engine running leave-one-out, add-one, and promotion probes across tasks. Retires memories only after `>= 2` distinct harmful tasks (posterior `<= 0.3`) and hides model-specific harmful notes per model (`hidden_for()`) without globally retiring notes that help another model. |
| **Assisted Memory Review (`--memory-review assisted`)** | Opt-in, read-only, proposals-only MCP mode exposing only `memory_maintenance_status`, `memory_review_next`, and `memory_review_submit`. Requires an explicit out-of-band approval allowlist (`--review-approved-ids` / `--review-approved-file`), wraps untrusted text in NFKC/zero-width-hardened delimiters, verifies live revisions, and enforces strict token/batch/session budgets. |

---

*See [ARCHITECTURE.md](ARCHITECTURE.md) for system design, [API.md](API.md) for public interfaces, and [CONFIGURATION.md](CONFIGURATION.md) for all typed configuration dataclasses.*
