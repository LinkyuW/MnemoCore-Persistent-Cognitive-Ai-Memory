# MnemoCore Features

This page lists what MnemoCore does, split by stability. The README is the short version; this is the full inventory. For exact signatures see [API.md](API.md), for performance numbers see [PERFORMANCE.md](PERFORMANCE.md).

## Stability contract

| Tier | Where it lives | Promise |
| --- | --- | --- |
| **Stable** | Names exported from `mnemocore` (`len(mnemocore.__all__) == 117`, pinned by `tests/agent_memory/test_top_level_exports.py`), the `mnemocore-v3` CLI, the `mnemocore-mcp` stdio server, the `create_v3_app` REST layer, `mnemocore.integrations` and `mnemocore.onboarding` | Semantic versioning. A shipped surface calls the feature at runtime, or it is core storage and retrieval. |
| **Experimental** | `mnemocore.experimental` (36 names) | No semver promise. Implemented and tested, but no shipped surface calls these at runtime. They may change or be removed in any minor release. Their continued existence is decided by benchmark evidence. |

The experimental contract is written in the module docstring of [`src/mnemocore/experimental.py`](../src/mnemocore/experimental.py). The real implementations stay in `mnemocore.hybrid` and `mnemocore.agent_memory`; `mnemocore.experimental` is the one supported place to import them from.

Importing an experimental name from the top-level package (for example `from mnemocore import run_sleep_cycle`) still works for one release but emits a `DeprecationWarning` that points to `mnemocore.experimental`. `dir(mnemocore)` still equals `mnemocore.__all__`. Both behaviors are asserted in `tests/agent_memory/test_top_level_exports.py`.

The whole project is also covered by the [Beta Policy](BETA_POLICY.md).

---

## Stable features

### Storage and scope

- **Zero-dependency core.** `AgentMemory`, `SyncAgentMemory`, the hybrid retrieval stack, `mnemocore-mcp` and `mnemocore-v3` run on the Python 3.10+ standard library alone (`dependencies = []` in `pyproject.toml`). The package ships `py.typed` (PEP 561).
- **Exact-scope isolation.** Every record, block, journal entry and utility observation is bound to `MemoryScope(tenant_id, user_id, agent_id, project_id, session_id)`. Scoping fails closed; requesting a scope other than the bound one raises `ExactScopeError` in the hybrid runtime.
- **Bitemporal truth.** Records carry valid time (`valid_from`, `valid_to`) and knowledge time. `supersede()` keeps full history; `history()`, `explain()`, `recall(valid_at=..., known_at=...)` and `rebuild()` query and rebuild it.
- **Pinned core memory blocks.** Always-in-context named blocks (`upsert_block`, `append_block`, `replace_block`) with `char_limit`, `read_only` directives, optional `owner_agent_id` single-writer locks and optimistic `expected_version` compare-and-swap.

### Context

- **Prompt-cache-stable context compiler.** `compile_cache_stable_context()` and `CacheStableContextCompiler` pair a size-bounded pinned prefix (25 KiB and 200 lines by default) with an append-only observation log, an explicit `CACHE_BREAKPOINT_MARKER` and a per-turn dynamic tail. `measure_prefix_stability()` checks that a prefix only grew between turns.
- **Submodular context packing.** `pack_context()` with `compute_idf_term_weights()` and `evaluate_packed_utility()` selects diverse, non-redundant memories within a strict token budget, independent of input order.

### Retrieval

- **Hybrid lexical plus vector retrieval, no LLM.** `HybridRetriever` fuses SQLite FTS5 BM25 (`ScopedFTSIndex`) with 256-bit `BinaryHDV` vectors (`ScopedHDVCache`, a bounded per-scope LRU) using `convex` or `rrf` fusion, then applies score-shape abstention. Above a candidate threshold it prefilters through FTS5 (see [V3_HYBRID_RUNTIME.md](V3_HYBRID_RUNTIME.md)).
- **FTS5 availability.** Core SQLite `AgentMemory` recall requires a SQLite build compiled with `fts5`. The standalone `hybrid.ScopedFTSIndex` falls back to a pure-Python BM25 scorer when `fts5` is missing. The fallback keeps the same scope isolation, but its scores differ from FTS5 (different IDF formula, stopword removal, no diacritic folding).
- **Optional local embeddings.** `SemanticEmbedder`, `ScopedEmbeddingCache` and `FastEmbedAdapter` (`pip install "mnemocore[semantic]"`) blend semantic similarity before abstention. Off by default.
- **Kind-aware decay.** `DecayConfig.kind_aware()` gives each `MemoryKind` its own half-life (for example observations decay faster than preferences).
- **Intent-aware planning.** `plan_retrieval` is a deterministic, zero-LLM planner that detects exact-lookup, temporal and associative multi-hop intent. The hybrid runtime uses it through `recall_with_plan()`.
- **Associative graph and temporal parsing.** `extract_entities()` and `infer_associative_edges()` link `co_entity`, session `follows` and `similar_to` edges for `bitemporal_ppr()`. `parse_temporal_query()`, `matches_tags()` and `compile_metadata_filter()` handle natural-language time and structured filters.
- **1-bit semantic quantization sidecar.** A rebuildable `<db>.hybrid.db` sidecar stores quantized embeddings and the incremental graph; physical erasure scrubs it.

### Integrity, provenance and forgetting

- **Provenance anti-laundering.** `remember_derived()` applies monotonic taint through `SourceTrust` and `derive_provenance()`, and preserves caveats. Plain `remember()` is stored as `external_untrusted`.
- **Quarantine forensics.** `quarantine()`, `restore()` and `trace_downstream()` (blast radius) are reversible and journaled (`MemoryStatus.QUARANTINED`).
- **Hash-chained audit journal.** Each scope keeps a content-free SHA-256 chain (`verify_chain()`) and a self-hashing `StoreManifest` (`manifest()`). `verify_commitments()` recomputes every salted 256-bit content commitment against the stored rows and, where they exist, per-memory journal anchors.
- **Provable forgetting.** `erase()` physically destroys content, salts and utility rows while `verify_chain()` stays valid. Details and limits are in [FORGETTING.md](FORGETTING.md).
- **Portable bundles (`mnemocore.portable/1`).** `export_bundle` / `verify_bundle` / `import_bundle` use canonical JSON with optional HMAC signing, atomic `AdmissionFilter` secret scanning and `trust_ledger=False` by default. Unsigned bundles cannot overwrite existing pinned blocks (`overwrite_blocks=False`) or backdate knowledge time. The CLI writes bundle files owner-only (`0600` on POSIX, a current-user-only ACL on Windows).
- **Admission guard.** The opt-in `AdmissionFilter` screens secrets, high-entropy tokens, stack traces and near-duplicates before a write.

### Utility ledger

- **Counterfactual `UtilityLedger`.** Tracks Beta posteriors per memory across global, situation and `(model, agent)` contexts. Online outcomes carry zero ranking weight. `hidden_for(model_id)` hides memories that harmed a given model, which `mnemocore-mcp --model` and `clientInfo` use.

### Surfaces

- **`mnemocore-mcp` stdio server.** JSON-RPC 2.0 over stdio, read-only by default, every payload tagged `untrusted-stored-content`. `--allow-write` enables mutations, `--allow-export` enables bundle export, `--model` pins per-model hiding and `--memory-review assisted` exposes an isolated proposals-only review endpoint.
- **`mnemocore-v3` CLI.** Remember, recall, history, stats, blocks, compile-context, quarantine, restore, trace-downstream, verify, manifest, export, import, onboard, dream (plan only) and `mcp`. See [CLI.md](CLI.md).
- **Optional REST API.** `mnemocore.api.create_v3_app(...)` (extra `mnemocore[server]`) with a caller-supplied `ScopeAuthorizer`.
- **Integrations.** Framework-neutral adapters in `src/mnemocore/integrations/` (the top-level `integrations/` directory holds client templates only). See [AGENT_MEMORY_INTEGRATIONS.md](AGENT_MEMORY_INTEGRATIONS.md).
- **Guided onboarding.** `plan_onboarding` / `apply_onboarding` and `mnemocore-v3 onboard`: dry-run first, secret-scanned, idempotent. See [ONBOARDING.md](ONBOARDING.md).
- **Dream planning.** `plan_dream`, `DreamSettings`, `DreamBudget`, `resolve_model` and `ModelProfile` build an offline, read-only consolidation plan with a token and cost estimate (`mnemocore-v3 dream`). No model is called. See [DREAM.md](DREAM.md).

---

## Experimental features (`mnemocore.experimental`)

Import from `mnemocore.experimental`. None of these names is called by a shipped surface at runtime.

| Group | Names | What it does |
| --- | --- | --- |
| Dreamer model execution | `build_dreamer`, `run_dream`, `DreamLedger`, `render_cluster_prompt`, `validate_proposals`, `Dreamer`, `NullDreamer`, `OllamaDreamer`, `OpenAICompatibleDreamer`, `DreamProposal`, `DreamReport` | Opt-in, off by default (`MNEMOCORE_DREAM=1`). A model proposes consolidations under hard call, token and USD ceilings; it never writes to storage. The CLI `dream` command is plan-only and does not use this group. |
| Ground-truth sleep | `run_sleep_cycle`, `SleepTask`, `RunResult`, `CounterfactualObservation`, `SleepPrunePolicy`, `SleepReport` | Deterministic leave-one-out, add-one and promotion probes that retire poisoned memories and hide model-harmful notes per model. Exercised by `benchmarks/consequence_eval.py`. |
| Utility readers and verifier receipts | `ContextualUtilityScore`, `verdict_from_checks`, `verdict_from_tests`, `ReceiptError` | `ContextualUtilityScore` is a hierarchical Bayesian shrinkage score for a memory in a context. `verdict_from_checks` and `verdict_from_tests` map verifier results to `CheckVerdict` values (`ALLOW`, `REVIEW`, `BLOCK`). |
| Conformal risk control | `calibrate_conformal_threshold`, `apply_conformal_gate`, `ConformalCalibrationSample`, `ConformalThresholdResult`, `DEFAULT_THRESHOLD_GRID` | Distribution-free abstention threshold calibration with a finite-sample bound. |
| Contradiction detection | `detect_contradictions`, `find_contradictions`, `ContradictionConfig`, `ContradictionCandidate` | Zero-LLM write-time detection of stateful facts that a new write contradicts, with optional `auto_supersede` through `AdmissionConfig`. |
| Alternative retriever and projections | `DeterministicHybridRetriever`, `MemoryTier`, `TierProjection`, `GraphProjection`, `rebuild_tier_projection`, `rebuild_graph_projection` | A second retriever implementation and rebuildable tier and graph projections. |

Experimental features are kept only while benchmark evidence supports them. The v7 plan ([ROADMAP.md](ROADMAP.md)) freezes new features until a baseline and public benchmark numbers exist, so these groups will be either wired into a shipped surface with evidence or removed.
