# MnemoCore Integrations

Connect MnemoCore's persistent bitemporal memory to your AI coding tools.

MnemoCore v6 ships **zero-daemon** surfaces that run directly against a local
SQLite file — no REST server, no API key, no Docker required:

| Surface | Where it lives | What it is |
| --- | --- | --- |
| **Stdio MCP server** | `mnemocore.mcp` (`mnemocore-mcp` / `python -m mnemocore.mcp.v3_stdio`) | JSON-RPC 2.0 over stdio, read-only by default |
| **v3 CLI** | `mnemocore.cli` (`mnemocore-v3`, also aliased as `mnemocore-cli`) | <!-- BEGIN GENERATED: cli-command-names -->`remember` / `recall` / `history` / `stats` / `mcp` / `verify` / `manifest` / `dream` / `onboard` / `export` / `import` / `blocks` / `compile-context` / `quarantine` / `restore` / `trace-downstream`<!-- END GENERATED: cli-command-names --> |
| **Framework adapters** | `mnemocore.integrations` (`src/mnemocore/integrations/`) | `AgentMemoryBridge`, `LangGraphMemory`, `CrewAIMemoryTools`, `OpenClawMemory`, `MCPMemoryTools` |
| **Optional HTTP API** | `mnemocore.api.v3_app.create_v3_app` (`mnemocore[server]`) | Scoped FastAPI `/v3/memories` routes with an injected `ScopeAuthorizer` |
| **Client templates** | `integrations/claude_code/`, `integrations/codex/` (this directory) | Assisted memory-review subagent templates |
| **Dreamer template** | `integrations/dreamer/memory-dreamer.md` | Opt-in, proposal-only consolidation planner (planning only, never writes) |
| **Onboarding template** | `integrations/onboarding/memory-onboarding.md` | Dry-run-first project memory setup (pinned blocks + approved seed facts) |

The full guide with flags and safety invariants is
[docs/AGENT_MEMORY_INTEGRATIONS.md](../docs/AGENT_MEMORY_INTEGRATIONS.md).

---

## 1. Stdio MCP server (`mnemocore-mcp`) — recommended for coding agents

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "mnemocore-mcp",
      "args": [
        "--db", "./memory.db",
        "--tenant", "local",
        "--user", "default",
        "--agent", "default"
      ]
    }
  }
}
```

Read-only by default. Tools served and the flag that enables each:

<!-- BEGIN GENERATED: mcp-tools -->
| Tool | Mode | Enabled by | Description |
| --- | --- | --- | --- |
| `memory_blocks_list` | read-only | none (default) | List pinned core memory blocks in the bound scope. |
| `memory_compile_cache_context` | read-only | none (default) | Compile a prompt-cache-stable context payload from pinned core blocks, append-only ACTIVE scope observations, and optional dynamic recall hits. |
| `memory_get` | read-only | none (default) | Fetch a single memory record by ID from the bound scope. |
| `memory_history` | read-only | none (default) | Retrieve the audit/event history for a memory record in the bound scope. |
| `memory_manifest` | read-only | none (default) | Return the content-free self-hashing store manifest for the bound scope. |
| `memory_search` | read-only | none (default) | Search active memories in the bound scope using intent-planned FTS5 BM25 + BinaryHDV + bitemporal PPR hybrid retrieval. |
| `memory_stats` | read-only | none (default) | Return record counts by status and kind for the bound scope. |
| `memory_trace_downstream` | read-only | none (default) | Trace all memories in the bound scope transitively derived from a root memory ID. |
| `memory_verify` | read-only | none (default) | Verify the append-only SHA-256 hash-chained audit journal for the bound scope. |
| `memory_block_append` | write | `--allow-write` | Append text to an existing mutable pinned core memory block. |
| `memory_block_replace` | write | `--allow-write` | Replace a substring in an existing mutable pinned core memory block. |
| `memory_forget` | write | `--allow-write` | Soft-forget an active memory record by ID in the bound scope. |
| `memory_quarantine` | write | `--allow-write` | Quarantine an active memory record in the bound scope, excluding it from default recall, search, export, and review. |
| `memory_record_outcome` | write | `--allow-write` | Record an outcome observation for a memory in the bound scope. |
| `memory_remember` | write | `--allow-write` | Persist a new memory record in the bound scope. |
| `memory_restore` | write | `--allow-write` | Restore a previously quarantined memory record back to active status. |
| `memory_export` | export | `--allow-export` | Export a portable hash-verified JSON memory bundle for the bound scope. |
| `memory_maintenance_status` | review (proposals only) | `--memory-review assisted` (requires `--workspace`) | Return metadata-only assisted memory review eligibility, pending approved count, and session budget limits without exposing any stored note text. |
| `memory_review_next` | review (proposals only) | `--memory-review assisted` (requires `--workspace`) | Fetch the next bounded, expiring batch of explicitly approved memories for proposals-only review. |
| `memory_review_submit` | review (proposals only) | `--memory-review assisted` (requires `--workspace`) | Submit validated proposals-only review findings for an issued review batch. |

In `--memory-review assisted` mode only the review tools are served; every other tool is disabled.
<!-- END GENERATED: mcp-tools -->

Add `--admission strict` for the pre-write admission gate. Without
`mnemocore-mcp` on `PATH`, invoke `python -m mnemocore.mcp.v3_stdio` with
`PYTHONPATH=src`.

## 2. v3 CLI (`mnemocore-v3`)

```bash
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default remember "Use WAL mode for SQLite."
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default recall "SQLite journal mode"
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default stats --json
```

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

See [docs/CLI.md](../docs/CLI.md) for the full command reference.

## 3. Framework adapters (`mnemocore.integrations`)

Pure-Python adapters built on the public `AgentMemory` API, all sharing the
policy-controlled `AgentMemoryBridge`:

```python
import asyncio
from mnemocore.agent_memory import AgentMemory, MemoryScope
from mnemocore.integrations import AgentMemoryBridge, IntegrationPolicy


async def main() -> None:
    scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")
    async with await AgentMemory.open("./memory.db", scope=scope) as memory:
        bridge = AgentMemoryBridge(memory, policy=IntegrationPolicy(allow_writes=True))
        await bridge.remember("Use WAL mode for SQLite.", kind="fact")
        context = await bridge.context("SQLite journal mode")
        print(context)


asyncio.run(main())
```

`LangGraphMemory`, `CrewAIMemoryTools`, `OpenClawMemory`, and `MCPMemoryTools`
wrap the same bridge for their respective frameworks. See
`src/mnemocore/integrations/` and
[docs/AGENT_MEMORY_INTEGRATIONS.md](../docs/AGENT_MEMORY_INTEGRATIONS.md).

## 4. Optional scoped HTTP API (`mnemocore[server]`)

```bash
pip install "mnemocore[server]"
```

```python
import hmac
from fastapi import Request
from mnemocore.agent_memory import MemoryScope
from mnemocore.api.scope_authorization import ScopeAuthorizer
from mnemocore.api.v3_app import create_v3_app


class ScopeTokenAuthorizer(ScopeAuthorizer):
    def __init__(self, tokens_by_scope_key: dict[str, str]) -> None:
        self._tokens_by_scope_key = dict(tokens_by_scope_key)

    async def authorize(self, request: Request, scope: MemoryScope) -> bool:
        expected = self._tokens_by_scope_key.get(scope.scope_key)
        provided = request.headers.get("X-Scope-Token")
        if expected is None or provided is None:
            return False
        return bool(hmac.compare_digest(provided, expected))


allowed_scope = MemoryScope(
    tenant_id="acme", user_id="alice", agent_id="ops-bot", project_id="proj-a"
)
app = create_v3_app(
    "memory.db",
    scope_authorizer=ScopeTokenAuthorizer(
        {allowed_scope.scope_key: "replace-with-random-secret"}
    ),
)
```

Without a configured `scope_authorizer`, all `/v3/memories` routes fail closed
with `HTTP 503`. Serve it with any ASGI server, e.g.
`uvicorn mymodule:app --port 8100` — the app factory is `create_v3_app`, not a
module-level `app`. See [docs/API.md](../docs/API.md) for route schemas.

## 5. Client templates in this directory

- **Claude Code**: [claude_code/README.md](claude_code/README.md) — project-scoped
  stdio config (`mcp_config.json`) and assisted-review subagent
  (`memory-reviewer.md`, `mcp.review.example.json`)
- **OpenAI Codex**: [codex/README.md](codex/README.md) — `memory-reviewer.toml`
