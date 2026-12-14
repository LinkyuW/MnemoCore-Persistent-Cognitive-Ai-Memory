# MnemoCore v6.0.0 API Reference

This reference covers the v6.0.0 public Python API, the `mnemocore-mcp` stdio JSON-RPC tool contract, and the optional `mnemocore[server]` FastAPI endpoints.

---

## 1. Python Core API (`mnemocore` / `mnemocore.agent_memory`)

### Scope & Models
- `MemoryScope(user_id, agent_id, tenant_id="local", project_id=None, session_id=None)` — immutable exact-scope key (`scope.scope_key`).
- `MemoryKind`: `OBSERVATION`, `FACT`, `EPISODE`, `PROCEDURE`, `PREFERENCE`, `DECISION`, `SUMMARY`.
- `MemoryStatus`: `ACTIVE`, `SUPERSEDED`, `CONTRADICTED`, `QUARANTINED`, `FORGOTTEN`.
- `MemoryEventType`: `REMEMBERED`, `REINFORCED`, `SUPERSEDED`, `CONTRADICTED`, `QUARANTINED`, `FORGOTTEN`, `RESTORED`.
- Errors (all inherit from `AgentMemoryError`): `ValidationError`, `ScopeError`, `MemoryNotFoundError`, `MemoryConflictError`, `ClosedStoreError`, `StorageError`, `BundleError`, `ReceiptError`.

### `AgentMemory` (async) & `SyncAgentMemory` (thread-safe sync)
Open via `await AgentMemory.open(path, scope=scope)` or `SyncAgentMemory.open(path, scope=scope)` (both support context managers and expose identical method signatures):

| Category | Methods |
| --- | --- |
| **Writes & Bitemporal** | `remember(content, *, kind=OBSERVATION, metadata=None, idempotency_key=None, confidence=1.0, observed_at=None, valid_from=None, valid_to=None)` · `remember_many(writes)` · `remember_many_with_active_sources(writes, *, source_memory_ids)` · `supersede(memory_id, content, *, effective_at, reason=None, metadata=None, confidence=1.0, idempotency_key=None)` |
| **Reads & Context** | `get(memory_id, *, include_forgotten=False, include_quarantined=False)` · `list(*, kind=None, status=ACTIVE, limit=100, offset=0)` · `recall(query, *, kinds=(), limit=10, as_of=None, use_hdv_rerank=False, include_ancestors=False, valid_at=None, known_at=None)` · `history(memory_id)` · `explain(memory_id, *, valid_at=None, known_at=None)` · `compile_context(query, *, token_budget=1200, include_ancestors=False)` · `start_session(goal=None, session_id=None)` |
| **Lifecycle & Erasure** | `forget(memory_id, *, reason=None)` · `quarantine(memory_id, *, reason)` · `restore(memory_id, *, reason=None)` · `erase(memory_ids, *, cascade=False) -> ErasureReceipt` · `rebuild() -> int` |
| **Provenance & Forensics** | `remember_derived(content, *, source_memory_ids, kind=SUMMARY, requested_trust=DERIVED_SUMMARY, origin=None, caveats=(), metadata=None, confidence=1.0, idempotency_key=None)` · `trace_downstream(memory_id) -> DownstreamBlastRadius` |
| **Core Memory Blocks** | `upsert_block(label, value, *, description="", char_limit=4000, read_only=False, owner_agent_id=None, caller_agent_id=None)` · `get_block(label)` · `list_blocks()` · `append_block(label, text, *, separator="\n", expected_version=None, caller_agent_id=None)` · `replace_block(label, old_text, new_text, *, expected_version=None, caller_agent_id=None)` · `delete_block(label, *, caller_agent_id=None)` |
| **Utility Ledger** | `record_outcome(memory_id, task_id, delta, *, source=COUNTERFACTUAL, situation_key="", model_id="", agent_id="", verdict=None, idempotency_key=None, policy=None)` · `utility_stats(memory_id) -> UtilityStats` · `hidden_for(model_id, memory_ids=None, *, policy=None) -> set[str]` · `unretire(memory_id, model_id=None)` |
| **Audit & Portability** | `verify_chain() -> ChainVerificationResult` · `verify_commitments() -> CommitmentVerificationResult` · `manifest() -> StoreManifest` · `export_bundle(*, include_blocks=True, include_utility=True, allow_secrets=False, signing_key=None)` · `import_bundle(bundle, *, admission_filter=None, trust_ledger=False, allow_rescope=False, overwrite_blocks=False, signing_key=None) -> ImportReport` |

### Prompt-Cache-Stable Context Compiler (`mnemocore.agent_memory.cache_context`)
- `CacheStableContextConfig(max_pinned_bytes=25_600, max_pinned_lines=200, observation_token_budget=4_000, tail_token_budget=1_000, include_triple_timestamps=True, compact_before=None, deduplicate_tail=True)`
- `compile_cache_stable_context(records, *, blocks=(), dynamic_hits=(), config=None, term_weights=None) -> CacheStableContextResult`
- `measure_prefix_stability(previous, current) -> dict[str, Any]`
- `CacheStableContextCompiler(config=None)`

### Provenance & Admission (`provenance.py`, `admission.py`)
- `SourceTrust`: `EXTERNAL_UNTRUSTED` < `TOOL_OUTPUT` / `DERIVED_SUMMARY` < `VERIFIED_CODE` < `USER_DIRECT`.
- `Provenance`, `derive_provenance`, `extract_provenance`, `extract_trust`, `compute_blast_radius`.
- `AdmissionConfig`, `AdmissionFilter`, `admit_or_skip`.

### Utility, Checks, and Assisted Review (`utility.py`, `checks.py`, `review.py`)
- `UtilityLedger`, `UtilityStats`, `PrunePolicy`, `OutcomeSource` (`COUNTERFACTUAL`, `VERIFIED_CHECK`, `ONLINE`).
- `CheckVerdict` (`ALLOW`, `REVIEW`, `BLOCK`), `verdict_from_checks`, `verdict_from_tests`.
- `ReviewBudget`, `ReviewPolicy(enabled=False, approved_scope=..., approved_ids=None, approval_verifier=None, allow_metadata_approval=False, ...)`, `MemoryReviewSession` (`maintenance_status()`, `next_batch()`, `submit_review()`).

### Hybrid Retrieval & Sleep (`mnemocore.hybrid`)
- `HybridMemoryRuntime` / `SyncHybridMemoryRuntime`: `.recall(scope, query, *, limit=10, hidden_memory_ids=None, kind=None)`, `.remember(...)`, `.get(...)`, `.forget(...)`, `.apply(plan)`.
- `HybridRetriever`: `.retrieve_with_abstention(...)`, `.retrieve(...)`, `AbstentionConfig`, `DecayConfig.kind_aware()`, `ScopedFTSIndex`, `ScopedHDVCache`.
- `pack_context`, `compute_idf_term_weights`, `evaluate_packed_utility`, `calibrate_conformal_threshold`, `apply_conformal_gate`.
- `bitemporal_ppr`, `extract_entities`, `infer_associative_edges`, `parse_temporal_query`, `matches_tags`, `compile_metadata_filter`, `matches_metadata`.
- `run_sleep_cycle`, `SleepTask`, `RunResult`, `CounterfactualObservation`, `SleepReport`.

---

## 2. Stdio MCP JSON-RPC Tools (`mnemocore-mcp`)

| Mode / Flag | Tool Name | Behavior |
| --- | --- | --- |
| **Read-only** *(default)* | `memory_search` | Hybrid recall in bound scope with pre-truncation `hidden_memory_ids` and optional `kind` filter. |
| **Read-only** | `memory_get` | Fetch one record by `memory_id` (supports `include_forgotten`, `include_quarantined`). |
| **Read-only** | `memory_history` | Return immutable audit history entries for `memory_id`. |
| **Read-only** | `memory_stats` | Return counts by status and active kind for the bound scope. |
| **Read-only** | `memory_blocks_list` | List pinned core memory blocks in the bound scope. |
| **Read-only** | `memory_compile_cache_context` | Compile prompt-cache-stable prefix + dynamic tail with `CACHE_BREAKPOINT_MARKER`. |
| **Read-only** | `memory_trace_downstream` | Trace transitive `derived_from` blast radius for a memory ID. |
| **Read-only** | `memory_verify` | Verify per-scope `audit_journal` hash chain integrity. |
| **Read-only** | `memory_manifest` | Return content-free self-hashing `StoreManifest` (`mnemocore-manifest-1`). |
| **`--allow-write`** | `memory_remember` | Persist a new memory (screened when `--admission content\|strict`). |
| **`--allow-write`** | `memory_forget` | Soft-forget an active memory record. |
| **`--allow-write`** | `memory_quarantine` | Quarantine an active memory record (removes from search/list/export/review). |
| **`--allow-write`** | `memory_restore` | Restore a quarantined memory back to active status. |
| **`--allow-write`** | `memory_record_outcome` | Record `source="online"` outcome telemetry (disallows `counterfactual`/`verified_check`). |
| **`--allow-write`** | `memory_block_append` | Append text to a mutable core block with optional optimistic CAS `expected_version`. |
| **`--allow-write`** | `memory_block_replace` | Replace target substring inside a mutable core block with optional CAS `expected_version`. |
| **`--allow-export`** | `memory_export` | Export a verified `mnemocore.portable/1` bundle for the bound scope (secret-scanned). |
| **`--memory-review assisted`** *(isolated)* | `memory_maintenance_status` | Content-free review eligibility, pending approved count, and session budget. |
| **`--memory-review assisted`** *(isolated)* | `memory_review_next` | Issue a bounded, expiring, delimiter-framed batch of out-of-band approved items. |
| **`--memory-review assisted`** *(isolated)* | `memory_review_submit` | Validate proposals-only findings with live revision re-checks and zero DB mutations. |

---

## 3. Optional FastAPI HTTP Endpoints (`mnemocore[server]`)

Built via `mnemocore.api.v3_app.create_v3_app(sqlite_path, scope_authorizer=...)`. Every request must supply an exact scope (`tenant_id`, `user_id`, `agent_id`, optional `project_id`/`session_id`) authorized by the injected `ScopeAuthorizer` (returns `503` if unconfigured, `403` if unauthorized):

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v3/memories` | Persist one scoped memory (`201 Created`; bounded JSON metadata validated). |
| `POST` | `/v3/memories/recall` | Run exact-scope hybrid recall (`query`, `limit` in `1..100`). |
| `GET` | `/v3/memories/{memory_id}` | Fetch one active scoped memory (`404` if missing or out-of-scope). |
| `DELETE` | `/v3/memories/{memory_id}` | Soft-forget one scoped memory (`reason` optional). |

See also: [Quickstart](AGENT_MEMORY_QUICKSTART.md) · [Hybrid Runtime](V3_HYBRID_RUNTIME.md) · [Integrations](AGENT_MEMORY_INTEGRATIONS.md) · [CLI Reference](CLI.md)
