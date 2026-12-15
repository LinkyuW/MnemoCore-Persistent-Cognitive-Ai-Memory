# MnemoCore v7.0.0 API Reference

This reference covers the v7.0.0 public Python API, the `mnemocore-mcp` stdio JSON-RPC tool contract, and the optional `mnemocore[server]` FastAPI endpoints. Entries marked **(experimental)** are not covered by semantic versioning and are imported from `mnemocore.experimental`; see [section 4](#4-experimental-api-mnemocoreexperimental) and [FEATURES.md](FEATURES.md).

---

## 1. Python Core API (`mnemocore` / `mnemocore.agent_memory`)

### Scope & Models
- `MemoryScope(user_id, agent_id, tenant_id="local", project_id=None, session_id=None)` — immutable exact-scope key (`scope.scope_key`).
- `MemoryKind`: `OBSERVATION`, `FACT`, `EPISODE`, `PROCEDURE`, `PREFERENCE`, `DECISION`, `SUMMARY`.
- `MemoryStatus`: `ACTIVE`, `SUPERSEDED`, `CONTRADICTED`, `QUARANTINED`, `FORGOTTEN`.
- `MemoryEventType`: `REMEMBERED`, `REINFORCED`, `SUPERSEDED`, `CONTRADICTED`, `QUARANTINED`, `FORGOTTEN`, `RESTORED`.
- Errors (all inherit from `AgentMemoryError`): `ValidationError`, `ScopeError`, `MemoryNotFoundError`, `MemoryConflictError`, `ClosedStoreError`, `StorageError`, `BundleError`, and `ReceiptError` (experimental).

### `AgentMemory` (async) & `SyncAgentMemory` (thread-safe sync)
Open via `await AgentMemory.open(path, scope=scope)` or `SyncAgentMemory.open(path, scope=scope)` (both support context managers and expose identical method signatures):

| Category | Methods |
| --- | --- |
| **Writes & Bitemporal** | `remember(content, *, kind=OBSERVATION, metadata=None, idempotency_key=None, confidence=1.0, observed_at=None, valid_from=None, valid_to=None)` · `remember_many(writes)` (each `MemoryWrite(content, kind, confidence, metadata=None, observed_at=None, valid_from=None, valid_to=None)`) · `remember_many_with_active_sources(writes, *, source_memory_ids)` · `supersede(memory_id, content, *, effective_at, reason=None, metadata=None, confidence=1.0, idempotency_key=None)` |
| **Reads & Context** | `get(memory_id, *, include_forgotten=False, include_quarantined=False)` · `list(*, kind=None, status=ACTIVE, limit=100, offset=0)` · `recall(query, *, kinds=(), limit=10, as_of=None, use_hdv_rerank=False, include_ancestors=False, valid_at=None, known_at=None)` · `history(memory_id)` · `explain(memory_id, *, valid_at=None, known_at=None)` · `compile_context(query, *, token_budget=1200, include_ancestors=False)` · `start_session(goal=None, session_id=None)` |
| **Lifecycle & Erasure** | `forget(memory_id, *, reason=None)` · `quarantine(memory_id, *, reason)` · `restore(memory_id, *, reason=None)` · `erase(memory_ids, *, cascade=False) -> ErasureReceipt` · `rebuild() -> int` |
| **Provenance & Forensics** | `remember_derived(content, *, source_memory_ids, kind=SUMMARY, requested_trust=DERIVED_SUMMARY, origin=None, caveats=(), metadata=None, confidence=1.0, idempotency_key=None)` · `trace_downstream(memory_id) -> DownstreamBlastRadius` |
| **Core Memory Blocks** | `upsert_block(label, value, *, description="", char_limit=4000, read_only=False, owner_agent_id=None, caller_agent_id=None)` · `get_block(label)` · `list_blocks()` · `append_block(label, text, *, separator="\n", expected_version=None, caller_agent_id=None)` · `replace_block(label, old_text, new_text, *, expected_version=None, caller_agent_id=None)` · `delete_block(label, *, caller_agent_id=None)` |
| **Utility Ledger** | `record_outcome(memory_id, task_id, delta, *, source=COUNTERFACTUAL, situation_key="", model_id="", agent_id="", verdict=None, idempotency_key=None, policy=None)` · `utility_stats(memory_id) -> UtilityStats` · `hidden_for(model_id, memory_ids=None, *, policy=None) -> set[str]` · `unretire(memory_id, model_id=None)` |
| **Audit & Portability** | `verify_chain() -> ChainVerificationResult` · `verify_commitments() -> CommitmentVerificationResult` · `manifest() -> StoreManifest` · `export_bundle(*, include_blocks=True, include_utility=True, allow_secrets=False, signing_key=None)` · `import_bundle(bundle, *, admission_filter=None, trust_ledger=False, allow_rescope=False, overwrite_blocks=False, signing_key=None) -> ImportReport` |

### Prompt-Cache-Stable Context Compiler (`mnemocore.agent_memory.cache_context`)
- `CacheStableContextConfig(max_pinned_bytes=25_600, max_pinned_lines=200, observation_token_budget=4_000, tail_token_budget=1_000, include_triple_timestamps=True, compact_before=None, deduplicate_tail=True, max_caveats_per_record=8, max_caveat_chars=200)`
- `compile_cache_stable_context(records, *, blocks=(), dynamic_hits=(), config=None, term_weights=None) -> CacheStableContextResult`
- `measure_prefix_stability(previous, current) -> dict[str, Any]`
- `CacheStableContextCompiler(config=None)`

### Provenance & Admission (`provenance.py`, `admission.py`)
- `SourceTrust`: <!-- BEGIN GENERATED: source-trust-order -->`EXTERNAL_UNTRUSTED` < `TOOL_OUTPUT` = `DERIVED_SUMMARY` < `VERIFIED_CODE` < `USER_DIRECT`<!-- END GENERATED: source-trust-order -->.
- `Provenance`, `derive_provenance`, `extract_provenance`, `extract_trust`, `compute_blast_radius`.
- `AdmissionConfig`, `AdmissionFilter`, `AdmissionDecision`, `AdmissionResult`, `admit_or_skip(memory, scope, content, *, kind=OBSERVATION, metadata=None, idempotency_key=None, confidence=1.0, observed_at=None, valid_from=None, valid_to=None, admission_filter=None, config=None) -> AdmissionResult`. `AdmissionConfig` also carries the opt-in write-time contradiction fields `detect_contradictions`, `auto_supersede`, `contradiction_candidate_limit`, `contradiction_min_confidence` (experimental, off by default and not enabled by any shipped surface; see [CONFIGURATION.md](CONFIGURATION.md)); results surface them as `AdmissionDecision.contradiction_ids` / `superseded_ids`.

### Contradiction Detection (experimental, `mnemocore.experimental`)
Implemented in `mnemocore.agent_memory.conflicts`; import from `mnemocore.experimental`. Importing these names from `mnemocore` still works for one release but emits a `DeprecationWarning`.
- `find_contradictions(content, candidates, *, kind=FACT, config=None) -> tuple[ContradictionCandidate, ...]`: pure, zero-LLM; flags active stateful candidates (`FACT`, `PREFERENCE`, `DECISION`, `PROCEDURE`) that `content` contradicts.
- `await detect_contradictions(memory, scope, content, *, kind=FACT, candidate_limit=32, config=None) -> tuple[ContradictionCandidate, ...]`: fetches full-scope FTS plus recent active candidates from an `AgentMemory` (the `scope` must equal the client's scope) and runs `find_contradictions`. Never writes.
- `ContradictionConfig(min_confidence=0.65, stateful_kinds=STATEFUL_CONTRADICTION_KINDS)`; `ContradictionCandidate(memory_id, confidence, reason, shared_entities, matched_slot, target_kind)` where `reason` is `transition_update`, `polarity_inversion`, or `singular_slot_conflict`.

### Utility, Checks, and Assisted Review (`utility.py`, `checks.py`, `review.py`)
- `UtilityLedger`, `UtilityStats`, `PrunePolicy`, `OutcomeSource` (`COUNTERFACTUAL`, `VERIFIED_CHECK`, `ONLINE`).
- `CheckVerdict` (`ALLOW`, `REVIEW`, `BLOCK`). `verdict_from_checks`, `verdict_from_tests` and `ContextualUtilityScore` are **experimental**.
- `ReviewBudget`, `ReviewPolicy(enabled=False, approved_scope=..., approved_ids=None, approval_verifier=None, allow_metadata_approval=False, ...)`, `MemoryReviewSession` (`maintenance_status()`, `next_batch()`, `submit_review()`).

### Hybrid Retrieval (`mnemocore.hybrid`)
- `HybridMemoryRuntime` / `SyncHybridMemoryRuntime`: `.recall(scope, query, *, limit=10, hidden_memory_ids=None, kind=None, reference_time=None, utility_scores=None, utility_weight=0.0)`, `.recall_with_plan(scope, query, *, limit=10, hidden_memory_ids=None, kind=None, reference_time=None, utility_scores=None, utility_weight=0.0, abstention=None) -> PlannedRetrievalResponse`, `.remember(...)`, `.get(...)`, `.forget(...)`, `.apply(plan)`, `.last_retrieval_observability`. Constructor options include `enable_planning`, `enable_ppr`, `ppr_weight`, `projection_store`, and `persist_projections`.
- `plan_retrieval(query, *, reference_time=None, enable_ppr=True, enable_temporal=True, enable_decay=True) -> RetrievalPlan` (`mnemocore.hybrid.planner`): deterministic, zero-LLM intent planner. `RetrievalPlan` carries `original_query`, `effective_query`, `intent` (`"exact_lookup"`, `"temporal"`, `"associative_multihop"`), `temporal`, `entities`, `use_ppr`, `use_decay`, `has_technical_identifiers`, `strategy_boosts`. Also `filter_records_by_temporal_plan`, `record_matches_temporal_plan`, `RetrievalIntent`.
- `RetrievalObservability(candidate_count, scoring_version, abstained, abstention_reason, intent, ppr_used, fts_backend)` (`mnemocore.hybrid.contracts`): content-free diagnostics of the latest retrieval; `intent` is the planner intent.
- `ScopedProjectionStore.for_main_db(path, *, scope, read_only=False)` (`mnemocore.hybrid`): rebuildable `<db>.hybrid.db` sidecar (`quantized_embeddings`, `graph_nodes`, `graph_edges`, `projection_meta`).
- `HybridRetriever`: `.retrieve_with_abstention(...)`, `.retrieve(...)`, `AbstentionConfig`, `DecayConfig.kind_aware()`, `ScopedFTSIndex`, `ScopedHDVCache`.
- `pack_context`, `compute_idf_term_weights`, `evaluate_packed_utility`. (`calibrate_conformal_threshold` and `apply_conformal_gate` are experimental.)
- `bitemporal_ppr`, `extract_entities`, `infer_associative_edges`, `parse_temporal_query`, `matches_tags`, `compile_metadata_filter`, `matches_metadata`.
- Ground-truth sleep (`run_sleep_cycle`, `SleepTask`, `RunResult`, `CounterfactualObservation`, `SleepPrunePolicy`, `SleepReport`) is **experimental**; see section 4.

### Onboarding (`mnemocore.onboarding`)
Imported from its own module (not re-exported from `mnemocore`). Offline, idempotent, secret-scanned scope onboarding; see [ONBOARDING.md](ONBOARDING.md).
- `OnboardingAnswers(project_name, stack=(), conventions=(), preferences=(), seed_facts=(), read_only_blocks=False, schema_version=1)` with `OnboardingAnswers.from_mapping(payload)` (strict: unknown keys refused).
- `plan_onboarding(answers, *, existing_blocks=(), existing_contents=(), quarantined_contents=(), caller_agent_id=None) -> OnboardingPlan`: read-only; lists `steps`, `skipped`, `warnings`.
- `apply_onboarding(plan, *, upsert_block, remember) -> OnboardingReceipt`: writes only through the two injected callables, after re-validating every step.
- `render_block_values(answers) -> dict[str, str]`, `BLOCK_SPECS`, `OnboardingStep`, `OnboardingPlan`, `OnboardingReceipt`, `OnboardingError`.
- CLI: `mnemocore-v3 onboard --answers FILE [--apply]` (plan only unless `--apply`).

### Dreaming (`mnemocore.hybrid`; opt-in, off by default)
Bounded, proposals-only memory consolidation; full contract and agent procedure in [DREAM.md](DREAM.md). **Stable:** planning and settings (`DreamSettings`, `DreamBudget`, `ModelProfile`, `resolve_model`, `plan_dream`, the error types), which the `mnemocore-v3 dream` command uses. **Experimental:** model execution (`DreamLedger`, `render_cluster_prompt`, `validate_proposals`, `run_dream`, `build_dreamer`, `Dreamer`, `NullDreamer`, `OllamaDreamer`, `OpenAICompatibleDreamer`, `DreamProposal`, `DreamReport`); import these from `mnemocore.experimental`.
- `DreamSettings.from_env(environ=None)` / `.ensure_enabled(action=...)`; `DreamBudget(max_input_tokens=120_000, max_output_tokens=20_000, max_usd=0.05, max_calls=200)`; `DreamLedger(budget, model=None)`; `ModelProfile(name, usd_per_mtok_input, usd_per_mtok_output)`.
- `plan_dream(records, *, similarity_threshold=0.70, batch_size=16, max_clusters=200, include_superseded=False, model=None, max_output_tokens_per_cluster=160, max_records=5000) -> DreamPlan`: offline, deterministic, read-only.
- `render_cluster_prompt(cluster, *, max_output_tokens=160) -> str`.
- `validate_proposals(raw, *, allowed_ids, max_text_chars=600, min_source_trust=SourceTrust.EXTERNAL_UNTRUSTED, inherited_caveats=()) -> (list[DreamProposal], list[str])`.
- `run_dream(plan, dreamer, *, ledger=None, gate=None, cache=None, max_output_tokens_per_cluster=160) -> DreamReport`: never writes to storage.
- `build_dreamer(settings, *, api_key=None, base_url=None, host=None, allow_insecure_http=False, allow_private_hosts=False, allow_remote_host=False) -> Dreamer` (raises `DreamDisabledError` while dreaming is off); `resolve_model(name=None) -> ModelProfile`; transports `OllamaDreamer`, `OpenAICompatibleDreamer`, `NullDreamer`; errors `DreamError`, `DreamDisabledError`, `DreamProviderError`.
- CLI: `mnemocore-v3 dream` is plan-only: it plans offline and makes no model calls.

---

## 2. Stdio MCP JSON-RPC Tools (`mnemocore-mcp`)

| Mode / Flag | Tool Name | Behavior |
| --- | --- | --- |
| **Read-only** *(default)* | `memory_search` | Hybrid recall in bound scope with pre-truncation `hidden_memory_ids` and optional `kind` filter. Optional `queries` (up to 6 caller-written reformulations, 500 characters each, 2,000 in total) are fused with the primary query by reciprocal rank fusion (`score_kind: "rrf_normalized"`; abstains only if every query abstains). Optional `max_chars` (80-4,000) truncates each returned content (`content_truncated: true`). |
| **Read-only** | `memory_get` | Fetch one record by `memory_id` (supports `include_forgotten`, `include_quarantined`). |
| **Read-only** | `memory_history` | Return immutable audit history entries for `memory_id`. |
| **Read-only** | `memory_stats` | Return counts by status and active kind for the bound scope. |
| **Read-only** | `memory_blocks_list` | List pinned core memory blocks in the bound scope. |
| **Read-only** | `memory_compile_cache_context` | Compile prompt-cache-stable prefix + dynamic tail with `CACHE_BREAKPOINT_MARKER`. |
| **Read-only** | `memory_trace_downstream` | Trace transitive `derived_from` blast radius for a memory ID. |
| **Read-only** | `memory_verify` | Verify per-scope `audit_journal` hash chain integrity. |
| **Read-only** | `memory_manifest` | Return content-free self-hashing `StoreManifest` (`mnemocore-manifest-1`). |
| **`--allow-write`** | `memory_remember` | Persist a new memory (screened when `--admission content\|strict`). Optional `keywords` (up to 8) are indexed for search only; see [Recall keywords](#recall-keywords). |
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

### Recall keywords

A calling agent can attach up to 8 keywords when it saves a memory: words a
later question may use that the text itself lacks (categories, synonyms,
implications). Pass them as `keywords` to the MCP tool `memory_remember`, or
as `metadata={"recall_keywords": [...]}` to `remember`, `remember_many` and
`supersede`.

- Each keyword is letters, digits, single spaces, hyphens or apostrophes, at
  most 40 characters; 240 characters in total. Keywords are casefolded and
  deduplicated. Anything else, or a keyword that looks like a secret, rejects
  the write.
- Keywords are only used to find the memory: the hybrid FTS index searches
  them at half the weight of the content. They never appear in returned
  content, HDV vectors or packed context.
- `supersede` does not copy keywords to the replacement; pass new ones.
- Erasure removes them with the record.

## 3. Optional FastAPI HTTP Endpoints (`mnemocore[server]`)

Built via `mnemocore.api.v3_app.create_v3_app(sqlite_path, scope_authorizer=...)`. Every request must supply an exact scope (`tenant_id`, `user_id`, `agent_id`, optional `project_id`/`session_id`) authorized by the injected `ScopeAuthorizer` (returns `503` if unconfigured, `403` if unauthorized):

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v3/memories` | Persist one scoped memory (`201 Created`; bounded JSON metadata validated). |
| `POST` | `/v3/memories/recall` | Run exact-scope hybrid recall (`query`, `limit` in `1..100`). |
| `GET` | `/v3/memories/{memory_id}` | Fetch one active scoped memory (`404` if missing or out-of-scope). |
| `DELETE` | `/v3/memories/{memory_id}` | Soft-forget one scoped memory (`reason` optional). |

### Memory payload

Every endpoint that returns a memory (`POST /v3/memories`, `POST /v3/memories/recall` results, `GET` and `DELETE /v3/memories/{memory_id}`) serializes it with the same record serializer as the MCP server and the CLI (`serialize_record` in `src/mnemocore/_surface.py`). The payload is `{"scope_key": ..., "memory": {...}}`, where `memory` has:

| Field | Type | Notes |
| --- | --- | --- |
| `id`, `kind`, `content`, `metadata`, `status`, `confidence` | as before | Unchanged. |
| `observed_at`, `created_at`, `updated_at` | ISO 8601 string | Unchanged. |
| `trust` | string | **New, additive.** Always `"untrusted-stored-content"`: stored text must be treated as untrusted data. |
| `scope` | object | **New, additive.** `tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id` (the last two may be `null`). |
| `valid_from`, `valid_to` | ISO 8601 string or `null` | **New, additive.** The bitemporal validity window. |

Clients that read only the original keys keep working. Pinned by `tests/api/test_v3_memories.py::test_v3_memory_payload_carries_scope_trust_and_validity_window`.

---

## 4. Experimental API (`mnemocore.experimental`)

Everything below is **experimental**: implemented and tested, but not called by any shipped surface (the `mnemocore-v3` CLI, the `mnemocore-mcp` server, the `create_v3_app` REST layer, `mnemocore.integrations`, `mnemocore.onboarding`). It may change or be removed in any minor release and is not covered by semantic versioning. The real implementations stay in `mnemocore.hybrid` and `mnemocore.agent_memory`; `mnemocore.experimental` is the supported import path (`len(mnemocore.experimental.__all__) == 36`).

```python
from mnemocore.experimental import run_sleep_cycle, calibrate_conformal_threshold
```

The 17 of these names that were previously exported from the top-level `mnemocore` package still import from there for one release but emit `DeprecationWarning: mnemocore.<name> is experimental; import it from mnemocore.experimental`. The others were never top-level; import them from `mnemocore.experimental`.

| Group | Names |
| --- | --- |
| Dreamer model execution | `build_dreamer`, `run_dream`, `DreamLedger`, `render_cluster_prompt`, `validate_proposals`, `Dreamer`, `NullDreamer`, `OllamaDreamer`, `OpenAICompatibleDreamer`, `DreamProposal`, `DreamReport` |
| Ground-truth sleep | `run_sleep_cycle(tasks, pool, runner, *, scope=None, context_size=3, model_id="", agent_id="", prune_policy=None, on_observation=None, prior_observations=(), max_promotion_candidates=32, continue_on_error=False) -> SleepReport`, `SleepTask`, `RunResult`, `CounterfactualObservation`, `SleepPrunePolicy`, `SleepReport` |
| Utility readers and verifier receipts | `ContextualUtilityScore`, `verdict_from_checks`, `verdict_from_tests`, `ReceiptError` |
| Conformal risk control | `calibrate_conformal_threshold(samples, *, alpha=0.05, grid=None) -> ConformalThresholdResult`, `apply_conformal_gate(score, calibration) -> bool`, `ConformalCalibrationSample`, `ConformalThresholdResult`, `DEFAULT_THRESHOLD_GRID` |
| Contradiction detection | `detect_contradictions`, `find_contradictions`, `ContradictionConfig`, `ContradictionCandidate` (see above) |
| Alternative retriever and projections | `DeterministicHybridRetriever`, `MemoryTier`, `TierProjection`, `GraphProjection`, `rebuild_tier_projection(scope, records)`, `rebuild_graph_projection(scope, records)` |

The stability contract is also written in the module docstring of `src/mnemocore/experimental.py` and asserted by `tests/agent_memory/test_top_level_exports.py`.

See also: [Quickstart](AGENT_MEMORY_QUICKSTART.md) · [Features](FEATURES.md) · [Hybrid Runtime](V3_HYBRID_RUNTIME.md) · [Integrations](AGENT_MEMORY_INTEGRATIONS.md) · [CLI Reference](CLI.md)
