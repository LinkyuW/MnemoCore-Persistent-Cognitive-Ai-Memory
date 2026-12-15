# MnemoCore CLI Reference

> **Version**: 6.2.0 &nbsp;|&nbsp; **Entry Points**: `mnemocore-v3`, `mnemocore-cli`, or `python -m mnemocore.cli.v3_cli` &nbsp;|&nbsp; **Dependencies**: Zero (Python 3.10+ stdlib)

`mnemocore-v3` is MnemoCore's local-first, zero-daemon command-line interface for exact-scope bitemporal SQLite memory, pinned core blocks, cache-stable context compilation, quarantine and lineage inspection, audit-journal verification, portable bundles, and stdio MCP hosting.

---

## Installation & Invocation

```bash
pip install mnemocore

# Show CLI version or help
mnemocore-v3 --version
mnemocore-v3 --help

# Equivalent entry points
mnemocore-cli --help
python -m mnemocore.cli.v3_cli --help
```

---

## Command Overview

<!-- BEGIN GENERATED: cli-commands -->
| Command | Arguments and options | Description |
| --- | --- | --- |
| `mnemocore-v3 remember` | `<content>` `--kind` `--confidence` `--metadata` `--idempotency-key` | Persist a new memory. |
| `mnemocore-v3 recall` | `<query>` `--limit` `--kind` | Search memories using hybrid lexical + HDV retrieval. |
| `mnemocore-v3 history` | `<memory_id>` | Show audit/event history for a memory ID. |
| `mnemocore-v3 stats` | - | Show memory counts by status and kind for the bound scope. |
| `mnemocore-v3 mcp` | `--allow-write` `--allow-export` `--model` `--admission` `--memory-review` `--review-approved-ids` `--review-approved-file` `--review-max-notes` `--review-max-input-tokens` `--review-max-output-tokens` `--review-max-per-session` `--candidate-budget` `--max-payload-bytes` | Run the zero-daemon v3 stdio MCP server. |
| `mnemocore-v3 verify` | - | Verify the SHA-256 hash-chained audit journal for the scope. |
| `mnemocore-v3 manifest` | - | Emit the content-free self-hashing store manifest. |
| `mnemocore-v3 dream` | `--similarity` `--batch-size` `--max-clusters` `--max-usd` `--model` `--include-superseded` | Plan a bounded, offline memory-dreaming pass (no model calls). |
| `mnemocore-v3 onboard` | `--answers` `--apply` | Plan or apply guided scope onboarding (dry-run by default). |
| `mnemocore-v3 export` | `--output` `--no-blocks` `--no-utility` `--allow-secrets` `--signing-key-env` | Export a portable hash-verified memory bundle. |
| `mnemocore-v3 import` | `<bundle_path>` `--trust-ledger` `--allow-rescope` `--signing-key-env` | Verify and import a portable memory bundle into the scope. |
| `mnemocore-v3 blocks` | - | Manage pinned core memory blocks in the bound scope. |
| `mnemocore-v3 blocks list` | - | List pinned memory blocks. |
| `mnemocore-v3 blocks set` | `<label>` `<value>` `--description` `--char-limit` `--read-only` | Create or replace a pinned block. |
| `mnemocore-v3 blocks append` | `<label>` `<text>` `--expected-version` | Append text to an existing mutable pinned block. |
| `mnemocore-v3 compile-context` | `--query` `--limit` `--model` `--max-pinned-bytes` `--max-pinned-lines` `--observation-token-budget` `--tail-token-budget` | Compile a prompt-cache-stable context from blocks, active records, and optional query. |
| `mnemocore-v3 quarantine` | `<memory_id>` `--reason` | Quarantine an active memory record from default recall, export, and review. |
| `mnemocore-v3 restore` | `<memory_id>` `--reason` | Restore a quarantined memory record back to active status. |
| `mnemocore-v3 trace-downstream` | `<memory_id>` | Trace all memories transitively derived from a root memory ID. |

Scope and output options (`--db`, `--tenant`, `--user`, `--agent`, `--workspace`, `--json`) apply to every command and are omitted from the options column.
<!-- END GENERATED: cli-commands -->

---

## Global & Scope Options

All scope and output flags may be placed before or after the subcommand. `mnemocore-v3` and `mnemocore-mcp` share the same defaults so CLI and MCP invocations operate on the exact same `MemoryScope`.

| Flag | Default | Description |
| --- | --- | --- |
| `--db PATH` | `mnemocore_v3.db` | Path to local SQLite memory database. |
| `--tenant ID` | `local` | Exact tenant scope identifier. |
| `--user ID` | `default` | Exact user scope identifier. |
| `--agent ID` | `default` | Exact agent scope identifier. |
| `--workspace ID` | *(none)* | Optional project/workspace scope identifier (`project_id`). |
| `--json` | `false` | Emit machine-readable JSON output. |
| `--version` | — | Print the installed MnemoCore version and exit. |

> **Exit codes**: Handled errors (`AgentMemoryError`, `ValueError`, `BundleError`, `FileNotFoundError`) write a diagnostic message to `stderr` and exit with status `1`.

---

## Memory Operations

### `remember`

Persist a new memory record in the bound scope.

```bash
mnemocore-v3 --db ./memory.db remember "Use WAL mode for SQLite." \
  --kind decision \
  --confidence 0.95 \
  --metadata '{"component": "storage"}' \
  --idempotency-key "adr-sqlite-wal"
```

| Option | Default | Description |
| --- | --- | --- |
| `content` | *(required)* | Memory text content. |
| `--kind` | `observation` | One of `observation`, `fact`, `episode`, `procedure`, `preference`, `decision`, `summary`. |
| `--confidence` | `1.0` | Confidence score in `[0.0, 1.0]`. |
| `--metadata` | *(none)* | Optional JSON object string attached to the record. |
| `--idempotency-key` | *(none)* | Optional scope-unique key to deduplicate retried writes. |

### `recall`

Search active, non-quarantined memories in the bound scope via `SyncHybridMemoryRuntime` (lexical + cached BinaryHDV).

```bash
mnemocore-v3 --db ./memory.db recall "SQLite journal mode" --limit 5 --kind decision --json
```

| Option | Default | Description |
| --- | --- | --- |
| `query` | *(required)* | Natural-language or keyword search query. |
| `--limit` | `10` | Maximum number of hits to return. |
| `--kind` | *(none)* | Optional `MemoryKind` filter applied before ranking and truncation. |

> **Single-record lookup**: Use `history <memory_id>` for full event history on the CLI, `memory.get(memory_id)` in Python, or `memory_get` over MCP.

### `history`

Display the immutable event and status audit trail for a single memory ID.

```bash
mnemocore-v3 --db ./memory.db history <memory_id> --json
```

### `stats`

Report record counts broken down by `MemoryStatus` (`active`, `superseded`, `contradicted`, `forgotten`, `quarantined`) and active counts by `MemoryKind`.

```bash
mnemocore-v3 --db ./memory.db stats --json
```

---

## Pinned Core Memory Blocks (`blocks`)

Manage always-in-context named blocks (`MemoryBlock`) with character budgets, read-only directives, and optimistic compare-and-swap (`expected_version`) protection.

### `blocks list`

```bash
mnemocore-v3 --db ./memory.db blocks list --json
```

### `blocks set`

Create or update a pinned block.

```bash
mnemocore-v3 --db ./memory.db blocks set rules \
  "Always run pytest before merge." \
  --description "Repository verification rule" \
  --char-limit 2000 \
  --read-only
```

| Option | Default | Description |
| --- | --- | --- |
| `label` | *(required)* | Unique block label within the scope. |
| `value` | *(required)* | Block text content. |
| `--description` | `""` | Guidance describing how agents should use the block. |
| `--char-limit` | `4000` | Maximum allowed character length. |
| `--read-only` | `false` | Mark the block immutable (directive). |

### `blocks append`

Append text to an existing mutable block, optionally guarded by optimistic CAS versioning.

```bash
mnemocore-v3 --db ./memory.db blocks append notes "Switched primary region to eu-central-1." --expected-version 1
```

---

## Prompt-Cache-Stable Context Compilation

### `compile-context`

Compile a deterministic, append-only prefix (pinned blocks + canonical active memories) plus an optional dynamic query tail for maximum LLM prompt-cache hit rates. The command uses the same `compile_context` and `build_context_config` code as the `memory_compile_cache_context` MCP tool, so the two surfaces apply the same options, model hiding and bounds.

```bash
mnemocore-v3 --db ./memory.db compile-context --query "SQLite journal mode" --limit 10 --json

# Hide records that are hidden for a model, and tighten the budgets
mnemocore-v3 --db ./memory.db compile-context --query "SQLite" --model claude-sonnet \
  --max-pinned-bytes 8192 --max-pinned-lines 80 \
  --observation-token-budget 2000 --tail-token-budget 500
```

| Option | Default | Description |
| --- | --- | --- |
| `--query` | *(none)* | Optional query used to populate the dynamic tail via hybrid recall. |
| `--limit` | `10` | Maximum dynamic tail hits when `--query` is supplied (`1` to the CLI maximum). |
| `--model ID` | *(none)* | Caller model ID. Records hidden for that model (`hidden_for`) are excluded from the compiled context. |
| `--max-pinned-bytes N` | library default | Maximum UTF-8 bytes for pinned core blocks. |
| `--max-pinned-lines N` | library default | Maximum lines for pinned core blocks. |
| `--observation-token-budget N` | library default | Token budget for the observation prefix. |
| `--tail-token-budget N` | library default | Token budget for the dynamic tail. |

Budget flags that are omitted fall back to the `CacheStableContextConfig` defaults, so output without them is unchanged. Each budget flag must be an integer from `1` up to a per-flag maximum (`build_context_config` in `src/mnemocore/_surface.py`); anything else is rejected with a message on `stderr` and exit status `1`. Covered by `tests/integrations/test_v3_cli.py::test_cli_compile_context_shares_mcp_options_and_output`.

---

## Trust, Quarantine & Lineage Operations

### `quarantine`

Exclude a suspect active memory from default recall, bundle export, and assisted review without physically deleting its history.

```bash
mnemocore-v3 --db ./memory.db quarantine <memory_id> --reason "unverified_external_source"
```

### `restore`

Restore a quarantined memory back to `active` status.

```bash
mnemocore-v3 --db ./memory.db restore <memory_id> --reason "verified_clean"
```

### `trace-downstream`

Traverse provenance links to inspect all memories transitively derived from a root memory ID (blast-radius analysis).

```bash
mnemocore-v3 --db ./memory.db trace-downstream <memory_id> --json
```

---

## Guided Onboarding (`onboard`)

Sets up one exact scope: three pinned core blocks (`project-profile`,
`engineering-conventions`, `assistant-preferences`) plus optional seed facts.
Dry-run by default; writes only with `--apply`.

```bash
mnemocore-v3 onboard --db ./memory.db --answers answers.json          # plan
mnemocore-v3 onboard --db ./memory.db --answers answers.json --apply  # write
cat answers.json | mnemocore-v3 onboard --db ./memory.db --answers -  # stdin
```

JSON answers are strict (unknown keys refused) and scanned for credentials.
Re-running is idempotent: unchanged blocks and already-remembered facts are
reported as `skipped`. See [`docs/ONBOARDING.md`](ONBOARDING.md) for the schema,
the agent procedure and the checklist.

## Bounded Memory Dreaming (`dream`)

Plans a consolidation pass offline: it inspects the scope, clusters
near-duplicates, routes value/negation conflicts to a review bucket, and reports
the token/cost estimate for a budget. **No model calls are made and nothing is
written.**

```bash
# Plan with defaults (0.70 similarity, $0.05 budget, gpt-4.1-nano pricing)
mnemocore-v3 dream --db ./memory.db --json

# Stricter clustering, smaller plan, custom budget and model profile
mnemocore-v3 dream --db ./memory.db --similarity 0.8 --max-clusters 50 --max-usd 0.02 --model mistral-small-latest

# Also consider SUPERSEDED records as consolidation candidates
mnemocore-v3 dream --db ./memory.db --include-superseded --json
```

| Option | Default | Description |
| --- | --- | --- |
| `--similarity FLOAT` | `0.70` (or `MNEMOCORE_DREAM_SIMILARITY`) | Clustering threshold in `(0, 1]`. |
| `--batch-size N` | `16` (or `MNEMOCORE_DREAM_BATCH_SIZE`) | Clusters per dream batch, recorded in the plan. |
| `--max-clusters N` | `200` (or `MNEMOCORE_DREAM_MAX_CLUSTERS`) | Maximum consolidated clusters per plan. |
| `--max-usd FLOAT` | `0.05` (or `MNEMOCORE_DREAM_MAX_USD`) | Budget ceiling for one dream run, used for `budget.within_budget`. |
| `--model NAME` | `gpt-4.1-nano` (or `MNEMOCORE_DREAM_MODEL`) | Model profile used for cost estimation only. |
| `--include-superseded` | off (or `MNEMOCORE_DREAM_INCLUDE_SUPERSEDED`) | Include `SUPERSEDED` records, not only `ACTIVE` ones, as consolidation candidates. |

**On/off:** `dream` planning is always offline and read-only. Model-backed
runs are disabled by default and require an explicit opt-in switch
(`MNEMOCORE_DREAM=1`, plus `MNEMOCORE_DREAM_PROVIDER`); see
[`docs/DREAM.md`](DREAM.md) for the full switch matrix, budgets and agent
operating procedure. The JSON output reports the current state under
`dreaming.enabled`.

Fields in `--json` output: `clusters`, `conflicts`, `skipped_exact_duplicates`,
`estimated_input_tokens`, `estimated_output_tokens`, `estimated_usd`,
`budget.within_budget` (true only if USD, input tokens, output tokens and call
count all fit the run's ceilings; `budget.within_limits` shows each), plus
per-cluster and per-conflict summaries. `--similarity` is a conjunctive
threshold: BinaryHDV similarity and content-token Jaccard must both reach it.

Model execution (`run_dream`, the providers `OllamaDreamer` and
`OpenAICompatibleDreamer`, and the gated proposer) is experimental: it is
imported from `mnemocore.experimental`, has no CLI or MCP caller and is not
covered by semantic versioning. See
[`docs/specs/2026-12-14-bounded-dreamer.md`](specs/2026-12-14-bounded-dreamer.md).

---

## Integrity, Manifests & Portable Bundles

### `verify`

Verify the per-scope SHA-256 hash-chained `audit_journal` for tamper detection and sequence continuity, and recompute every memory's salted content commitment (`verify_commitments`).

```bash
mnemocore-v3 --db ./memory.db verify --json
```

`--json` prints `{"chain": <ChainVerificationResult>, "commitments": <CommitmentVerificationResult>}`. The text output adds a `Commitments valid=... checked=... mismatched=... missing=... unanchored=...` line. `commitments.mismatched_ids` lists memories whose content or metadata no longer match their commitment or journal anchor, `missing_ids` lists memories with no commitment row, and `unanchored_ids` lists memories with no per-memory journal entry (migrated from schema v2, or imported from a bundle); unanchored memories are reported but do not make the result invalid. The exit code is `0` only when both the chain and the commitments are valid, otherwise `1`.

### `manifest`

Emit the content-free, self-hashing `StoreManifest` (`mnemocore-manifest-1`) for the bound scope.

```bash
mnemocore-v3 --db ./memory.db manifest --json
```

### `export`

Export a canonical, hash-verified `mnemocore.portable/1` bundle. Secrets are scanned and rejected by default (`--allow-secrets` required to override). Bundle files written with `--output` are created atomically and restricted to the current user: `0600` on POSIX, and on Windows a current-user-only ACL applied through `icacls` (inherited permissions removed). Both paths use `restrict_bundle_file_permissions` from `mnemocore.agent_memory.portable`. On Windows the export fails closed with `BundleError` (exit status `1`) if the ACL cannot be applied, and symlink targets are rejected on every platform. Covered by `tests/integrations/test_v3_cli.py::test_cli_export_restricts_bundle_with_portable_helper` and `test_cli_export_fails_closed_when_acl_cannot_be_applied`.

```bash
export MNEMOCORE_BUNDLE_KEY="replace-with-strong-secret"
mnemocore-v3 --db ./memory.db export \
  --output backup.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY
```

| Option | Default | Description |
| --- | --- | --- |
| `--output PATH` | stdout | Write bundle atomically to `PATH`, owner-only (`0600` on POSIX, current-user ACL on Windows). |
| `--no-blocks` | `false` | Exclude pinned memory blocks from the bundle. |
| `--no-utility` | `false` | Exclude utility ledger statistics from the bundle. |
| `--allow-secrets` | `false` | Permit exporting records flagged by `AdmissionFilter` secret checks. |
| `--signing-key-env VAR` | *(none)* | Environment variable holding an HMAC-SHA256 signing key for bundle authenticity. |

### `import`

Verify and atomically import a `mnemocore.portable/1` bundle into the bound scope. By default, imports verify `body_sha256`, enforce exact scope matching, reject any secret-bearing string atomically, and ignore incoming utility ledgers (`trust_ledger=False`).

```bash
mnemocore-v3 --db ./memory.db import backup.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY \
  --trust-ledger \
  --allow-rescope \
  --json
```

| Option | Default | Description |
| --- | --- | --- |
| `bundle_path` | *(required)* | Path to the portable bundle JSON file. |
| `--trust-ledger` | `false` | Restore utility ledger stats and per-model hiding decisions from the bundle. |
| `--allow-rescope` | `false` | Permit importing a bundle exported from a different `MemoryScope`. |
| `--signing-key-env VAR` | *(none)* | Environment variable holding the HMAC-SHA256 key required to verify `hmac_sha256`. |

---

## Zero-Daemon Stdio MCP Server

### `mcp`

Launch the pure-stdlib JSON-RPC 2.0 stdio MCP server (`mnemocore-mcp`) directly from `mnemocore-v3`. Read-only by default.

```bash
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default \
  mcp --allow-write --allow-export --model claude-sonnet

# Every stdio flag is forwarded, including the assisted review and admission flags
mnemocore-v3 --db ./memory.db mcp --admission content \
  --memory-review assisted --review-approved-file approved-ids.txt
```

`mnemocore-v3 mcp` keeps the shared scope and `--db` options (`--db`, `--tenant`, `--user`, `--agent`, `--workspace`) and forwards **every other argument unchanged** to the stdio server's own parser, so the stdio server stays the single source of truth for its flags. `mnemocore-v3 mcp --help` prints the stdio server's full option list. Other commands still reject unknown flags. Covered by `tests/integrations/test_v3_cli.py::test_cli_mcp_subcommand_forwards_every_stdio_flag`.

The options column of the generated command table above lists the forwarded flags. The most common ones:

| Option | Default | Description |
| --- | --- | --- |
| `--allow-write` | `false` | Enable write tools (`memory_remember`, `memory_forget`, `memory_record_outcome`, block edits, quarantine/restore). |
| `--allow-export` | `false` | Enable `memory_export`. |
| `--model ID` | *(none)* | Pin caller model ID for per-model utility hiding (`hidden_for`). |
| `--admission MODE` | off | Screen `memory_remember` writes with the `AdmissionFilter` (`content` or `strict`). |
| `--memory-review assisted` | off | Expose only the isolated, proposals-only review endpoint (`memory_maintenance_status`, `memory_review_next`, `memory_review_submit`). |
| `--candidate-budget N` | `5000` | Maximum candidate records scanned by `HybridMemoryRuntime`. |
