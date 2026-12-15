# MnemoCore v6.2.0 Hybrid Runtime & Retrieval Reference

MnemoCore's hybrid retrieval layer (`mnemocore.hybrid`) runs 100% offline using only the Python standard library over SQLite `AgentMemory`. It combines lexical BM25 (`ScopedFTSIndex`), cached <!-- BEGIN GENERATED: hdv-bits -->256<!-- END GENERATED: hdv-bits -->-bit `BinaryHDV` vectors (`ScopedHDVCache`), bitemporal associative graph traversal (`bitemporal_ppr`), temporal/metadata query parsing, and kind-aware decay. Ground-truth sleep, conformal risk control and contradiction detection also live in this package but are **experimental** (see sections 5 to 7 and [FEATURES.md](FEATURES.md)).

---

## 1. `HybridMemoryRuntime` & `SyncHybridMemoryRuntime`

`HybridMemoryRuntime` (async) and `SyncHybridMemoryRuntime` (sync) wrap a single scope-bound `AgentMemory` / `SyncAgentMemory` client with exact-scope fail-closed enforcement (`ExactScopeError`) and a per-scope `ScopedHDVCache`.

`SyncHybridMemoryRuntime` is a thin wrapper, not a second implementation: it constructs one `HybridMemoryRuntime` around the `SyncAgentMemory`'s async client and drives every call on that `SyncAgentMemory`'s private event loop (`src/mnemocore/hybrid/runtime.py`). Its public methods and signatures are unchanged, and the retrieval contract (planning, PPR, abstention, caching, exact-scope checks) is the async runtime's, by construction.

```python
from mnemocore import MemoryKind, MemoryScope, SyncHybridMemoryRuntime

scope = MemoryScope(user_id="alice", agent_id="coding-agent", project_id="api")

with SyncHybridMemoryRuntime.open("memory.db", scope=scope, candidate_budget=5000) as rt:
    rt.remember("Development Postgres runs on port 5432.", kind=MemoryKind.FACT)
    hits = rt.recall(
        scope,
        "Postgres port",
        limit=5,
        hidden_memory_ids=frozenset(),
        kind=MemoryKind.FACT,
    )
    print(hits[0].memory.content, rt.last_retrieval_observability)
```

Key runtime guarantees:

- **Pre-truncation visibility & kind filtering**: `hidden_memory_ids` (for per-model utility hiding) and `kind` filters are applied across the full `candidate_budget` **before** ranking and slicing to `limit` — never via a fixed overfetch multiplier.
- **Per-scope `ScopedHDVCache`**: Records are encoded once per `(id, updated_at, content_sha256, encoder_version)` and cached in a bounded LRU, so repeated recalls skip re-encoding. Latency figures are in [PERFORMANCE.md](PERFORMANCE.md).
- **Exact-scope isolation**: Requesting any scope other than the bound scope raises `ExactScopeError`.

---

## 2. `HybridRetriever`: Fusion, 2-Stage FTS5 Scaling, Optional Semantic Embeddings, and Decay

`HybridRetriever` combines `ScopedFTSIndex` (SQLite FTS5 BM25 with automatic pure-Python Okapi BM25 fallback) and bit-parallel `BinaryHDV` (encoding cost is measured in [PERFORMANCE.md](PERFORMANCE.md)) via calibrated `"convex"` (recommended default) or `"rrf"` fusion, followed by channel-specific score-shape abstention (`evaluate_abstention`).

- **2-Stage FTS5 Candidate Prefiltering (1k–10k+ scale)**: Controlled via `prefilter_threshold=1_000` (the `HybridRetriever` default; `HybridMemoryRuntime` uses `DEFAULT_RUNTIME_PREFILTER_THRESHOLD = 1_500`), `prefilter_max_candidates=300`, and `prefilter_recent_fallback=64`. Corpora at or below `1,000` records evaluate every scoped candidate identically to v6.0.0; larger scopes narrow scoring to top FTS5 matches plus the most recently updated records while reporting exact `candidate_count`.
- **Optional Pluggable Semantic Embeddings (`mnemocore.hybrid.semantic`)**: Pass any `SemanticEmbedder` (or `CallableEmbedder` / lazy `FastEmbedAdapter` via `pip install "mnemocore[semantic]"`) and optional `ScopedEmbeddingCache` with `semantic_weight in (0.0, 1.0]` on `HybridRetriever` or per-call `retrieve_with_abstention(...)` / `retrieve(...)`. When `embedder is None` or `semantic_weight == 0.0`, behavior is 100% stdlib and zero-overhead. Semantic cosine similarity blends strictly **before** abstention and utility reranking.

```python
from mnemocore import (
    AbstentionConfig,
    DecayConfig,
    HybridRetriever,
    ScopedFTSIndex,
    ScopedHDVCache,
)
from mnemocore.hybrid import RetrievalRequest

retriever = HybridRetriever(
    fusion_mode="convex",
    fts_weight=0.50,
    lexical_weight=0.20,
    hdv_weight=0.30,
    abstention=AbstentionConfig(),
)
response = retriever.retrieve_with_abstention(
    RetrievalRequest(scope=scope, query="deploy checklist", limit=5),
    records,
    fts_index=fts,
    vector_cache=hdv_cache,
    utility_scores=utility_map,
    hidden_memory_ids=hidden_ids,
    utility_weight=0.2,
    decay=DecayConfig.kind_aware(),
    strategy_boosts={"lexical": "normal", "hdv": "normal"},
)
```

### Per-Candidate Abstention-Before-Utility
- Raw evidence sufficiency (lexical/FTS coverage + HDV threshold/spread) is evaluated **strictly before** applying `utility_scores`.
- A weak candidate that fails raw evidence checks on its own can **never** be boosted into a confident winner by a high utility score, nor inherit another candidate's confident abstention decision.
- `response.abstention` always describes the actual winning candidate's raw evidence.
- When `utility_weight == 0.0` (default), ranking is bit-identical to pure evidence ranking; when `utility_weight > 0.0`, unclamped utility-adjusted ordering prevents `1.0`-clamp tie saturation among strong candidates.

### Kind-Aware Ebbinghaus Decay (`DecayConfig.kind_aware()`)
`DecayConfig` is opt-in (`enabled=False` by default for deterministic benchmarks). Calling `DecayConfig.kind_aware()` activates per-kind half-lives (`DEFAULT_KIND_HALF_LIVES_DAYS`) floored at `min_factor=0.3`:

| `MemoryKind` | Default Half-Life |
| --- | --- |
| `observation` | `14.0` days |
| `episode` | `21.0` days |
| `summary` | `45.0` days |
| `fact` | `90.0` days |
| `decision` | `90.0` days |
| `procedure` | `180.0` days |
| `preference` | `None` (no decay — stays `1.0`) |

### Rank-Space RRF Strategy Boosting
In `"rrf"` mode, `strategy_boosts` (`"low"` / `"normal"` / `"high"`) adjusts effective rank via rank-space division (each arm contributes `divisor / (rrf_k + rank)`, with divisors `low = 0.5`, `normal = 1.0`, `high = 2.0`) rather than naive weight multiplication, preventing recall collapse under `k = 60` compression.

---

## 3. Bitemporal Associative Graph (`graph_builder` & `bitemporal_ppr`)

Discover multi-hop supporting facts with zero LLM calls:

1. **`extract_entities(text)`** (`mnemocore.hybrid.graph_builder`): Extracts Unicode identifiers (`CamelCase`, `snake_case`, `kebab-case`), file paths, backticked symbols, issue/PR/CVE tokens, and proper-noun spans.
2. **`infer_associative_edges(records, *, hdv_cache=None, synonymy_threshold=0.78, duplicate_ceiling=0.95, max_edges_per_node=8, min_shared_entities=1, max_entity_df=50, max_entity_df_ratio=0.5, max_hdv_candidates=256)`**:
   - Builds IDF-weighted `co_entity` edges (skipping hub entities exceeding `max(max_entity_df, ceil(n_docs * max_entity_df_ratio))`; there is no fixed upper cap), same-session chronological `follows` edges, and `BinaryHDV` `similar_to` synonymy edges.
   - Bounds pairwise HDV comparisons via `max_hdv_candidates` and caps outgoing edges per node at `max_edges_per_node`.
3. **`bitemporal_ppr(scope, records, relations, seed_ids, *, valid_at=None, known_at=None, ...)`** (`mnemocore.hybrid.associative`):
   - Filters nodes and edges by exact scope, half-open valid-time `[valid_from, valid_to)`, and knowledge-time `created_at <= known_at` (using `superseded_at` / `previous_valid_to` for retroactive supersession time-travel) **before** propagation.
   - Excludes invalidation edges (`supersedes`, `contradicts`), conserves total probability mass (`sum(p) == 1.0`), and returns minimum-hop evidence paths (`AssociativeHit`).

---

## 4. Temporal Query Parsing, Tags, and Safe Metadata Filters (`query_parser`)

- **`parse_temporal_query(query, *, reference_time=None) -> ParsedTemporalQuery`**:
  - Parses natural-language time expressions (`today`, `yesterday`, `last week`, `last N days/weeks/months/years`, `in March 2026`, `since 2026-01-01`, `before 2026-06-01`, `between A and B`) and ISO datetimes with time components (`YYYY-MM-DDTHH:MM:SSZ`, `YYYY-MM-DD HH:MM:SS`).
  - Clamps huge relative periods safely to UTC year 1 (`0001-01-01T00:00:00Z`) without raising `ValueError`, swaps reversed `between B and A` bounds automatically, and strips matched temporal clauses cleanly into `cleaned_query`.
- **`matches_tags(record_tags, required_tags, mode="any")`**: Supports all 5 tag visibility modes (`"any"`, `"all"`, `"any_strict"`, `"all_strict"`, `"exact"`).
- **`compile_metadata_filter(filter_spec)` & `matches_metadata(metadata, filter_spec)`**: Compiles `$eq`, `$ne`, `$in`, `$gt`, `$gte`, `$lt`, `$lte`, `$exists`, `$and`, `$or` into parameterized SQLite `json_extract(metadata_json, '$.path')` with strict identifier regex validation (`^[A-Za-z_][A-Za-z0-9_.]*$`) and matching pure-Python evaluation.

---

## 5. Submodular Context Packing (stable) & Conformal Risk Control (experimental)

- **`pack_context(hits, *, token_budget, term_weights=None, ...)`** (`mnemocore.hybrid.context_packer`): Maximizes the order-invariant monotone submodular objective `F(S) = sum(r_i) + lambda * sum(w_t * sqrt(c_t(S)))` under a strict token budget with best-singleton fallback. Pair with `compute_idf_term_weights(response.results, query=...)`.
- **Experimental: `calibrate_conformal_threshold(samples, *, alpha=0.05, grid=None)` & `apply_conformal_gate(score, calibration)`** (`mnemocore.hybrid.conformal`, import from `mnemocore.experimental`): Split-conformal risk control over a fixed threshold grid providing finite-sample false-acceptance guarantees.

---

## 6. Counterfactual Sleep with Ground Truth (`sleep.py`, experimental)

Experimental: no shipped surface calls this. Import it from `mnemocore.experimental`; it is not covered by semantic versioning (see [FEATURES.md](FEATURES.md)).

`run_sleep_cycle(tasks, pool, runner, *, context_size=3, model_id="", agent_id="", prune_policy=None, on_observation=None, prior_observations=(), max_promotion_candidates=32, continue_on_error=False)` evaluates memories offline using a pluggable deterministic `Runner = Callable[[SleepTask, Sequence[MemoryRecord]], RunResult]` (never LLM-as-judge):

- **Three probes**: leave-one-out (`C` vs `C \ {m}`), add-one (`[m, *C]` vs `C`), and capped promotion probe (`max_promotion_candidates=32`) to catch misleading notes that degrade outcomes when competing with accurate notes.
- **Fault tolerance**: Set `continue_on_error=True` to record runner exceptions cleanly and continue remaining tasks without aborting the cycle.
- **Retirement & per-model hiding**: Requires `>= 2` distinct harmful tasks and Beta posterior `<= 0.3` (`PrunePolicy`). If a memory helps Model A while harming Model B, global retirement is blocked and the memory is hidden **only** for Model B (`hidden_for`).
- **Online vs. counterfactual separation**: Unverified online feedback (`OutcomeSource.ONLINE`) has zero ranking, hiding, or retirement weight.

## 7. v6.2 Additions

### Intent-Aware Retrieval Planner (`plan_retrieval`)
`HybridMemoryRuntime.recall_with_plan()` (and the sync equivalent) runs a deterministic, zero-LLM planner before scoring. `plan_retrieval(query, *, reference_time=None, enable_ppr=True, enable_temporal=True, enable_decay=True) -> RetrievalPlan` (`mnemocore.hybrid.planner`):

- Strips temporal phrases into `effective_query` so FTS5/HDV scoring is not diluted by calendar words, and keeps the parsed window in `plan.temporal`.
- Classifies `plan.intent` as `"exact_lookup"`, `"temporal"`, or `"associative_multihop"` (two or more entities or a relational cue such as `why` / `caused` / `depends` activates PPR via `plan.use_ppr`).
- Turns recency decay off for explicit historical queries (`plan.use_decay`) and requests a lexical boost for technical identifiers (`plan.strategy_boosts`, effective in `"rrf"` mode).
- The chosen intent is surfaced as `RetrievalObservability.intent` (alongside `ppr_used` and `fts_backend`) on `runtime.last_retrieval_observability`, and the full plan is on `PlannedRetrievalResponse.plan`. Disable planning with `HybridMemoryRuntime(..., enable_planning=False)`.

### Warm FTS5 / PPR Runtime Cache
`HybridMemoryRuntime` keeps the scope's active records, the `ScopedFTSIndex`, the `ScopedHDVCache`, and the `ScopedGraphIndex` warm between calls. They are refreshed only when the exact-scope watermark (`scope_watermark`) changes, and `remember()` patches the cache in place when the watermark advances by exactly one write. Repeated recalls therefore skip FTS5 and graph rebuilds. Reads go through a pooled SQLite connection.

### Hybrid Sidecar & 1-Bit Quantization
With `persist_projections=True` (or an explicit `ScopedProjectionStore`), the runtime persists derived state to the co-located `<db>.hybrid.db` instead of the authoritative `memory.db`: `quantized_embeddings` (1-bit sign-quantized vectors plus unit-norm `float32` vectors, used for the optional semantic lane), `graph_nodes`, `graph_edges`, and `projection_meta` (monotonic watermark). When an embedder is configured over a larger corpus, retrieval first screens candidates by Hamming similarity on the binary vectors, then reranks the survivors with exact cosine similarity. `mnemocore-mcp` opens the sidecar automatically (read-only unless `--allow-write`). The sidecar is rebuildable and is scrubbed by `erase()`; see [DEPLOYMENT.md](DEPLOYMENT.md).

### Contradiction Detection (experimental)
`find_contradictions(content, candidates, *, kind=FACT, config=None)` (pure) and `await detect_contradictions(memory, scope, content, *, kind=FACT, candidate_limit=32, config=None)` (`mnemocore.agent_memory.conflicts`, import from `mnemocore.experimental`) flag active `FACT` / `PREFERENCE` / `DECISION` / `PROCEDURE` records that a candidate write contradicts, using three explicit signals: `transition_update`, `polarity_inversion`, and `singular_slot_conflict`. Detection never writes. Opt in at write time with `AdmissionConfig(detect_contradictions=True, auto_supersede=True)` in `admit_or_skip()`; see [CONFIGURATION.md](CONFIGURATION.md) and [API.md](API.md).

---

See also: [Quickstart](AGENT_MEMORY_QUICKSTART.md) · [API Reference](API.md) · [Performance](PERFORMANCE.md)
