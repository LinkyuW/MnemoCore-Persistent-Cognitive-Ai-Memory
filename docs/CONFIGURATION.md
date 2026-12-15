# MnemoCore Configuration — v6.2.0

MnemoCore v6.2.0 uses **typed Python dataclasses** and **explicit CLI / MCP flags**. There is no required external daemon config file, Redis/Qdrant connection string, or external API key. The one optional exception is the opt-in dreamer (see [DREAM.md](DREAM.md)), which is off by default and can call an LLM provider (a local Ollama daemon, or a hosted OpenAI-compatible endpoint that needs `OPENAI_API_KEY`) only when you explicitly enable it. See [Environment variables](#environment-variables) for everything the code reads from the environment.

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
| `detect_contradictions` | `bool` | `False` | Experimental. In `admit_or_skip()`, run zero-LLM contradiction detection (`detect_contradictions()`) against active same-scope records. The write still happens; candidate IDs are reported in `AdmissionDecision.contradiction_ids` with reason `admitted_with_contradictions`. |
| `auto_supersede` | `bool` | `False` | Experimental. In `admit_or_skip()`, when a new `FACT` contradicts an active `FACT` (and no `valid_to` is given), call `supersede()` on it instead of a plain write (reason `admitted_superseded`). Implies the contradiction check even if `detect_contradictions` is `False`. |
| `contradiction_candidate_limit` | `int` | `32` | Maximum candidate records fetched (FTS recall plus recent active records) per contradiction check. |
| `contradiction_min_confidence` | `float` | `0.65` | Minimum detector confidence in `[0.0, 1.0]` for a record to be flagged as contradicted. |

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

<!-- BEGIN GENERATED: decay-half-lives -->
| `MemoryKind` | Half-life (days) |
| --- | --- |
| `observation` | 14.0 |
| `episode` | 21.0 |
| `summary` | 45.0 |
| `decision` | 90.0 |
| `fact` | 90.0 |
| `procedure` | 180.0 |
| `preference` | none (zero decay) |
<!-- END GENERATED: decay-half-lives -->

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
| `max_caveats_per_record` | `int` | `8` | Maximum provenance caveats rendered per record; the remainder is summarized as `+N more`. |
| `max_caveat_chars` | `int` | `200` | Maximum characters per rendered caveat; longer caveats are cut and suffixed with `...(cut)`. |

---

### 5. Counterfactual Retirement & Sleep Policies (`PrunePolicy` / `SleepPrunePolicy`, experimental)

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

## Environment variables

There is **no `.env` loader**: nothing under `src/mnemocore` reads a `.env` file. Export variables in your shell, service manager, or MCP client config. These are the only environment variables the code reads:

| Variable | Read by | Default / behavior |
| --- | --- | --- |
| `MNEMOCORE_DREAM` | `DreamSettings.from_env()` (also `mnemocore-v3 dream`) | Master dream switch. Unset means disabled. `1`/`true`/`yes`/`on`/`enabled` enable it; `0`/`false`/`no`/`off`/`disabled`/empty disable it; any other value raises `DreamError`. |
| `MNEMOCORE_DREAM_PROVIDER` | `DreamSettings.from_env()` | `none` (default), `ollama`, or `openai-compat`. |
| `MNEMOCORE_DREAM_MODEL` | `DreamSettings.from_env()` | Model ID passed to the provider. Unset uses the provider default (`llama3.1:8b` for `ollama`, `gpt-4.1-nano` for `openai-compat`); the `dream` CLI cost estimate falls back to `gpt-4.1-nano`. |
| `MNEMOCORE_DREAM_MAX_USD` | `DreamSettings.from_env()` | Hard USD ceiling per run (default `0.05`). |
| `MNEMOCORE_DREAM_MAX_CALLS` | `DreamSettings.from_env()` | Hard model-call ceiling (default `200`). |
| `MNEMOCORE_DREAM_MAX_INPUT_TOKENS` | `DreamSettings.from_env()` | Hard input-token ceiling (default `120000`). |
| `MNEMOCORE_DREAM_MAX_OUTPUT_TOKENS` | `DreamSettings.from_env()` | Hard output-token ceiling (default `20000`). |
| `MNEMOCORE_DREAM_SIMILARITY` | `DreamSettings.from_env()` | Clustering threshold (default `0.70`). |
| `MNEMOCORE_DREAM_MAX_CLUSTERS` | `DreamSettings.from_env()` | Maximum clusters per plan (default `200`). |
| `MNEMOCORE_DREAM_BATCH_SIZE` | `DreamSettings.from_env()` | Clusters per batch (default `16`). |
| `MNEMOCORE_DREAM_INCLUDE_SUPERSEDED` | `DreamSettings.from_env()` | Also consider `SUPERSEDED` records as candidates (default off). |
| `MNEMOCORE_DREAM_ALLOW_WRITE` | `DreamSettings.from_env()` | Parsed into `DreamSettings.allow_write` (default off). Reserved: nothing in 6.2.0 writes consolidated memories. |
| `OPENAI_API_KEY` | `OpenAICompatibleDreamer` | API key for the `openai-compat` dream provider, read when a request is made and no `api_key` was passed to `build_dreamer()` / `OpenAICompatibleDreamer`. Never read unless that provider is actually used. |
| *(name you choose)* | `mnemocore-v3 export` / `import --signing-key-env VAR` | Holds the HMAC-SHA256 bundle signing key. The docs use `MNEMOCORE_BUNDLE_KEY` by convention; the CLI fails if the named variable is unset or empty. |

On Windows, `SystemRoot` is also read to locate system tools when restricting file permissions. It is an OS variable, not a MnemoCore setting. See [DREAM.md](DREAM.md) for the dream switch matrix and [CLI.md](CLI.md) for bundle signing.

---

## Reference Constants

User-visible defaults and limits, read from code by `scripts/docs/gen_reference.py` and verified in CI:

<!-- BEGIN GENERATED: constants -->
| Constant | Value | Source |
| --- | --- | --- |
| `BinaryHDV` width | 256 bits | `BinaryHDV.bits` |
| SQLite schema version | 3 | `agent_memory.schema.SCHEMA_VERSION` |
| Default database path (`mnemocore-v3`, `mnemocore-mcp`) | `mnemocore_v3.db` | `mcp.v3_stdio.DEFAULT_DB_PATH` |
| Candidate budget (default / maximum) | 5000 / 10000 | `hybrid.runtime.DEFAULT_CANDIDATE_BUDGET`, `MAX_CANDIDATE_BUDGET` |
| Maximum JSON-RPC payload (default) | 1048576 bytes | `mcp.v3_stdio.MAX_PAYLOAD_BYTES` |
| `compile_context` token budget (default) | 1200 | `AgentMemory.compile_context(token_budget=...)` |
| Cache-stable context defaults | `max_pinned_bytes=25600`, `max_pinned_lines=200`, `observation_token_budget=4000`, `tail_token_budget=1000` | `CacheStableContextConfig` |
| Assisted review budget defaults | `max_notes=30`, `max_input_tokens=6000`, `max_output_tokens=1200`, `max_reviews_per_session=2`, `batch_ttl_seconds=300` | `ReviewBudget` |
| Decay defaults (fallback half-life in days, floor, access boost) | `half_life_days=30.0`, `floor=0.3`, `access_boost=0.1` | `DecayConfig` |
| Kind-aware decay half-lives in days (`DecayConfig.kind_aware()`) | `observation=14.0`, `episode=21.0`, `summary=45.0`, `decision=90.0`, `fact=90.0`, `procedure=180.0`, `preference=none` | `DEFAULT_KIND_HALF_LIVES_DAYS` |
| `SourceTrust` order (lowest to highest) | `EXTERNAL_UNTRUSTED` < `TOOL_OUTPUT` = `DERIVED_SUMMARY` < `VERIFIED_CODE` < `USER_DIRECT` | `SourceTrust.rank` |
<!-- END GENERATED: constants -->

---

## CLI (`mnemocore-v3`) & MCP (`mnemocore-mcp`) Flags

### Global Scope & Output Flags (`mnemocore-v3`)

- `--db DB` — Path to SQLite database (default: `mnemocore_v3.db`)
- `--tenant TENANT` — Exact tenant scope ID (default: `local`)
- `--user USER` — Exact user scope ID (default: `default`)
- `--agent AGENT` — Exact agent scope ID (default: `default`)
- `--workspace WORKSPACE` — Optional project/workspace scope ID
- `--json` — Emit machine-readable JSON output
- `--version` - Print the installed CLI version and exit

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
