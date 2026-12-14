# MnemoCore Integrations

Connect MnemoCore's persistent bitemporal memory to your AI coding tools.

MnemoCore v6 ships **zero-daemon** surfaces that run directly against a local
SQLite file — no REST server, no API key, no Docker required:

| Surface | Where it lives | What it is |
| --- | --- | --- |
| **Stdio MCP server** | `mnemocore.mcp` (`mnemocore-mcp` / `python -m mnemocore.mcp.v3_stdio`) | JSON-RPC 2.0 over stdio, read-only by default |
| **v3 CLI** | `mnemocore.cli` (`mnemocore-v3`, also aliased as `mnemocore-cli`) | `remember` / `recall` / `history` / `stats` / `blocks` / `verify` / `export` / `import` |
| **Framework adapters** | `mnemocore.integrations` (`src/mnemocore/integrations/`) | `AgentMemoryBridge`, `LangGraphMemory`, `CrewAIMemoryTools`, `OpenClawMemory`, `MCPMemoryTools` |
| **Optional HTTP API** | `mnemocore.api.v3_app.create_v3_app` (`mnemocore[server]`) | Scoped FastAPI `/v3/memories` routes with an injected `ScopeAuthorizer` |
| **Client templates** | `integrations/claude_code/`, `integrations/codex/` (this directory) | Assisted memory-review subagent templates |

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
`memory_stats`). Add `--allow-write` for `memory_remember` / `memory_forget`,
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
from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
from mnemocore.integrations import AgentMemoryBridge, IntegrationPolicy

scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")
with SyncAgentMemory.open("./memory.db", scope=scope) as memory:
    bridge = AgentMemoryBridge(memory, scope, policy=IntegrationPolicy(allow_writes=True))
    ...  # async context()/remember()/finish() helpers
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
from fastapi import Request
from mnemocore.agent_memory import MemoryScope
from mnemocore.api.scope_authorization import ScopeAuthorizer
from mnemocore.api.v3_app import create_v3_app


class StaticTokenAuthorizer(ScopeAuthorizer):
    async def authorize(self, request: Request, scope: MemoryScope) -> bool:
        return request.headers.get("X-Scope-Token") == f"{scope.tenant_id}:{scope.user_id}"


app = create_v3_app("memory.db", scope_authorizer=StaticTokenAuthorizer())
```

Without a configured `scope_authorizer`, all `/v3/memories` routes fail closed
with `HTTP 503`. Serve it with any ASGI server, e.g.
`uvicorn mymodule:app --port 8100` — the app factory is `create_v3_app`, not a
module-level `app`. See [docs/API.md](../docs/API.md) for route schemas.

## 5. Client templates in this directory

- **Claude Code**: [claude_code/README.md](claude_code/README.md) — project-scoped
  assisted-review subagent (`memory-reviewer.md`, `mcp.review.example.json`)
- **OpenAI Codex**: [codex/README.md](codex/README.md) — `memory-reviewer.toml`

> **Legacy note:** `claude_code/mcp_config.json` targets the removed pre-v3
> HTTP/REST module and is kept only for historical reference — do not use it.
> Use the stdio `mnemocore-mcp` configuration in section 1 instead.
