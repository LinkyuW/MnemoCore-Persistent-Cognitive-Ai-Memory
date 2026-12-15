# MnemoCore Integrations

Connect MnemoCore's persistent bitemporal memory to your AI coding tools.

MnemoCore v6 ships **zero-daemon** surfaces that run directly against a local
SQLite file — no REST server, no API key, no Docker required:

| Surface | Where it lives | What it is |
| --- | --- | --- |
| **Stdio MCP server** | `mnemocore.mcp` (`mnemocore-mcp` / `python -m mnemocore.mcp.v3_stdio`) | JSON-RPC 2.0 over stdio, read-only by default |
| **v3 CLI** | `mnemocore.cli` (`mnemocore-v3`, also aliased as `mnemocore-cli`) | `remember` / `recall` / `history` / `stats` / `blocks` (`list` / `set` / `append`) / `compile-context` / `quarantine` / `restore` / `trace-downstream` / `verify` / `manifest` / `export` / `import` / `dream` / `onboard` / `mcp` |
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

Read-only by default (`memory_search`, `memory_get`, `memory_history`,
`memory_stats`, `memory_verify`, `memory_manifest`, `memory_blocks_list`,
`memory_compile_cache_context`, `memory_trace_downstream`). Add `--allow-write`
for `memory_remember`, `memory_forget`, `memory_quarantine`, `memory_restore`,
`memory_record_outcome`, `memory_block_append` / `memory_block_replace`,
`--allow-export` for `memory_export`, `--admission strict` for the pre-write
admission gate, and `--memory-review assisted --workspace <project>` for the
proposals-only assisted review mode. Without `mnemocore-mcp` on `PATH`, invoke
`python -m mnemocore.mcp.v3_stdio` with `PYTHONPATH=src`.

## 2. v3 CLI (`mnemocore-v3`)

```bash
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default remember "Use WAL mode for SQLite."
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default recall "SQLite journal mode"
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default stats --json
```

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
