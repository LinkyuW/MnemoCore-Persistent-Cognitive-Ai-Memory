# MnemoCore Configuration — v6.2.0

MnemoCore v6.2.0 uses **typed Python dataclasses** and **explicit CLI / MCP flags**—there is no required external daemon config file, Redis/Qdrant connection string, or external API key.

---

## Python Configuration Dataclasses

### 1. Admission Control (`AdmissionConfig`)

`mnemocore.agent_memory.admission.AdmissionConfig`:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `min_length` | `int` | `8` | Minimum stripped character length before rejection. |
| `max_length` | `int` | `8000` | Maximum content length for admission filter (`SQLiteMemoryStore` stores up to `MAX_CONTENT_LENGTH = 100_000`; portable bundle secret scan uses `MAX_CONTENT_LENGTH`). |
| `reject_secrets` | `bool` | `True` | Reject provider API tokens, private key headers, URI credentials, high-entropy strings, and whitespace-split provider secrets. |
| `reject_stack_traces` | `bool` | `True` | Reject raw multi-frame tracebacks. |
| `reject_code_dumps` | `bool` | `True` | Reject multi-line raw code dumps based on symbol density and line count. |
| `reject_chitchat` | `bool` | `True` | Reject empty acknowledgements and conversational filler. |
| `dedup_enabled` | `bool` | `True` | Check recent scope records for near-duplicate content. |
| `dedup_threshold` | `float` | `0.88` | Similarity threshold for near-duplicate rejection. |
| `max_code_symbol_ratio` | `float` | `0.22` | Symbol density threshold for `reject_code_dumps`. |
| `min_code_dump_lines` | `int` | `6` | Minimum line count before code-dump heuristics apply. |
| `dedup_candidate_limit` | `int` | `200` | Maximum recent candidates inspected during near-dup checks. |

---

### 2. Kind-Aware Ebbinghaus Decay (`DecayConfig`)

`mnemocore.hybrid.retrieval.DecayConfig` and `DEFAULT_KIND_HALF_LIVES_DAYS`:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | Enable temporal recency decay in `HybridRetriever`. |
| `half_life_days` | `float` | `30.0` | Fallback half-life in days when `kind` is omitted or unmapped. |
| `floor` | `float` | `0.3` | Minimum multiplicative decay factor (`[0.0, 1.0]`). |
| `access_boost` | `float` | `0.1` | Half-life boost per recorded retrieval hit. |
| `kind_half_lives_days` | `Mapping[str, float \| None] \| None` | `None` | Optional per-`MemoryKind` overrides (`None` = immortal / zero decay). |

Use `DecayConfig.kind_aware(...)` for recommended production defaults:

```python
from mnemocore.hybrid.retrieval import DecayConfig

decay = DecayConfig.kind_aware(
    enabled=True,
    half_life_days=30.0,
    min_factor=0.3,
    access_boost_per_hit=0.05,
)
```

`DEFAULT_KIND_HALF_LIVES_DAYS`:

| `MemoryKind` | Half-Life (days) | Behavior |
| --- | ---: | --- |
| `observation` | `14.0` | Rapid decay for transient observations |
| `episode` | `21.0` | Short-to-medium episodic half-life |
| `summary` | `45.0` | Moderate retention for distilled summaries |
| `fact` | `90.0` | Durable factual knowledge |
| `decision` | `90.0` | Durable architectural/policy decisions |
| `procedure` | `180.0` | Long-lived operational runbooks |
| `preference` | `None` | Zero decay (`1.0` multiplier regardless of age) |

---

### 3. Score-Shape Abstention (`AbstentionConfig`)

`mnemocore.hybrid.retrieval.AbstentionConfig` runs **before** counterfactual utility reranking so off-topic queries cannot be rescued by prior utility scores:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | `bool` | `True` | Enable pre-utility abstention gating. |
| `min_top_score` | `float` | `0.25` | Minimum combined relevance score required to answer. |
| `min_hdv_only_score` | `float` | `0.68` | Minimum HDV similarity when lexical term overlap is absent. |
| `min_query_term_coverage` | `float` | `0.3` | Minimum fraction of query terms covered by top hit. |
| `require_multi_term_match` | `bool` | `True` | Require >1 matched query term for multi-term queries when lexical support is weak. |
| `min_flat_candidates` | `int` | `3` | Minimum candidate count before flat-distribution spread check triggers. |
| `min_spread` | `float` | `0.03` | Minimum top-vs-tail score spread across flat candidate distributions. |

---

### 4. Prompt-Cache-Stable Context Compilation (`CacheStableContextConfig`)

`mnemocore.agent_memory.cache_context.CacheStableContextConfig`:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `max_pinned_bytes` | `int` | `25600` | UTF-8 byte cap for pinned `memory_blocks` prefix (`DEFAULT_MAX_PINNED_BYTES`). |
| `max_pinned_lines` | `int` | `200` | Line cap for pinned `memory_blocks` prefix (`DEFAULT_MAX_PINNED_LINES`). |
| `observation_token_budget` | `int` | `4000` | Token budget allocated to the append-only `ACTIVE` observation log. |
| `tail_token_budget` | `int` | `1000` | Token budget for dynamic per-turn recall items after `CACHE_BREAKPOINT_MARKER`. |
| `include_triple_timestamps` | `bool` | `True` | Include `created_at`, `observed_at`, and `valid_from` on observation entries. |
| `compact_before` | `datetime \| None` | `None` | Explicit compaction cutoff watermark; keeping it fixed preserves byte-for-byte prefix stability. |
| `deduplicate_tail` | `bool` | `True` | Skip dynamic tail hits already present in the append-only observation log. |

---

### 5. Counterfactual Retirement & Sleep Policies (`PrunePolicy` / `SleepPrunePolicy`)

`mnemocore.agent_memory.utility.PrunePolicy` and `mnemocore.hybrid.sleep.SleepPrunePolicy`:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `min_harm` | `float` | `2.0` | Minimum cumulative harmful weight before retirement eligibility. |
| `max_score_to_retire` | `float` | `0.3` | Maximum Beta posterior mean allowed to trigger retirement/hiding. |
| `min_neutral_for_dormant` | `int` | `30` | Neutral verified trials with zero helps/hurts before flagging `dormant = 1`. |
| `min_harmful_tasks` | `int` | `2` | Minimum distinct harmful `task_id`s required before global retirement or per-model hiding. |

---

### 6. Opt-In Assisted Memory Review (`ReviewPolicy` / `ReviewBudget`)

`mnemocore.agent_memory.review.ReviewPolicy` and `ReviewBudget`:

| Policy Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | Disabled by default; opt-in only. |
| `approved_scope` | `MemoryScope \| None` | `None` | Exact scope bound to the review session. |
| `approved_kinds` | `tuple[MemoryKind, ...]` | `(FACT, PREFERENCE, DECISION, PROCEDURE)` | Kinds eligible for review export. |
| `required_metadata_flag` | `str` | `'review_approved'` | Metadata key checked only when `allow_metadata_approval=True`. |
| `approved_ids` | `frozenset[str] \| None` | `None` | Out-of-band allowlist of approved memory IDs (hard upper bound). |
| `approval_verifier` | `Callable[[MemoryRecord], bool] \| None` | `None` | Optional programmatic approval predicate. |
| `allow_metadata_approval` | `bool` | `False` | Self-approval inside stored metadata is ignored unless explicitly enabled. |
| `forbidden_metadata_keys` | `frozenset[str]` | `{'attachments', 'credentials', 'logs', 'contains_pii', 'secrets', 'phi', 'raw_logs', 'patient_data', 'attachment', 'secret', 'pii'}` | Keys stripped before building review payloads. |

`ReviewBudget` defaults: `max_notes = 30`, `max_input_tokens = 6000`, `max_output_tokens = 1200`, `max_reviews_per_session = 2`, `batch_ttl_seconds = 300`.

---

## CLI (`mnemocore-v3`) & MCP (`mnemocore-mcp`) Flags

### Global Scope & Output Flags (`mnemocore-v3`)

- `--db DB` — Path to SQLite database (default: `mnemocore_v3.db`)
- `--tenant TENANT` — Exact tenant scope ID (default: `local`)
- `--user USER` — Exact user scope ID (default: `default`)
- `--agent AGENT` — Exact agent scope ID (default: `default`)
- `--workspace WORKSPACE` — Optional project/workspace scope ID
- `--json` — Emit machine-readable JSON output
- `--version` — Print CLI version (`6.2.0`) and exit

Key subcommand flags:

- `recall --limit <N> --kind <kind>` — Pre-truncation `MemoryKind` filter
- `compile-context [--query <text>] [--limit <N>]` — Compile prompt-cache-stable context
- `quarantine <memory_id> --reason <text>` / `restore <memory_id> [--reason <text>]` / `trace-downstream <memory_id>`
- `export [--output <path>] [--no-blocks] [--no-utility] [--allow-secrets] [--signing-key-env <VAR>]`
- `import <bundle_path> [--trust-ledger] [--allow-rescope] [--signing-key-env <VAR>]`

### Stdio MCP Server Flags (`mnemocore-mcp`)

| Flag | Default | Purpose |
| --- | --- | --- |
| `--db`, `--tenant`, `--user`, `--agent`, `--workspace` | `mnemocore_v3.db` / exact scope | Bind single exact `MemoryScope` for the stdio session. |
| `--allow-write` | `False` | Unlock write tools (`memory_remember`, `memory_forget`, `memory_quarantine`, `memory_restore`, `memory_record_outcome`, `memory_block_append`, `memory_block_replace`). |
| `--allow-export` | `False` | Unlock `memory_export` (bundle export). |
| `--model` | `None` | Optional caller model ID for per-model utility hiding and outcomes. |
| `--admission {off,content,strict}` | `off` | Pre-write admission filter mode. |
| `--memory-review {off,assisted}` | `off` | Isolate server strictly to the 3 read-only review tools (`assisted` requires `--workspace`). |
| `--review-approved-ids`, `--review-approved-file` | `None` | Out-of-band approved ID allowlist (hard upper bound). |
| `--review-max-notes`, `--review-max-input-tokens`, `--review-max-output-tokens`, `--review-max-per-session` | `30`, `6000`, `1200`, `2` | Hard resource budgets for assisted review. |
| `--candidate-budget` | `5000` | Maximum candidate records scanned by `HybridMemoryRuntime`. |
| `--max-payload-bytes` | `1048576` | Maximum JSON-RPC message payload size in bytes (1 MiB). |

See [CLI.md](CLI.md) and [AGENT_MEMORY_INTEGRATIONS.md](AGENT_MEMORY_INTEGRATIONS.md) for usage examples.
