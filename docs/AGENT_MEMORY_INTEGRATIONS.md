# MnemoCore v7.0.0 Integrations Guide

MnemoCore integrates cleanly with coding agents and web services through a **zero-daemon stdio MCP server** (`mnemocore-mcp`), project-scoped **Claude Code** and **OpenAI Codex** templates, and an optional **scoped FastAPI** HTTP layer (`mnemocore[server]`).

---

## 1. Zero-Daemon Stdio MCP Server (`mnemocore-mcp`)

`mnemocore-mcp` speaks JSON-RPC 2.0 over stdin/stdout (supporting both `Content-Length` and NDJSON framing with 1 MiB payload and 16 KiB header caps) directly against a local SQLite file.

### Security Modes & CLI Flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--db <path>` | `mnemocore_v3.db` | Local SQLite database file (rejects directories cleanly). |
| `--tenant`, `--user`, `--agent` | `local`, `default`, `default` | Fixed server-side `MemoryScope` identity. |
| `--workspace <id>` | `None` | Project/workspace scope ID (required for `--memory-review assisted`). |
| `--allow-write` | off | Enables write tools (`memory_remember`, `memory_forget`, `memory_quarantine`, `memory_restore`, `memory_record_outcome`, `memory_block_append`, `memory_block_replace`). |
| `--allow-export` | off | Enables `memory_export` (portable bundle export). |
| `--admission off\|content\|strict` | `off` | Pre-write `AdmissionFilter` secret/noise gate (`strict` also deduplicates). |
| `--model <id>` | `None` | Pins caller model ID for per-model `hidden_for` filtering (falls back to MCP `clientInfo.name`). |
| `--memory-review off\|assisted` | `off` | Dedicated proposals-only assisted review mode. |
| `--review-approved-ids <csv>` | `None` | Out-of-band comma-separated allowlist of memory IDs eligible for assisted review. |
| `--review-approved-file <path>` | `None` | Out-of-band newline or JSON-array file of approved memory IDs. |
| `--review-max-notes` / `--review-max-input-tokens` / `--review-max-output-tokens` / `--review-max-per-session` | `30` / `6000` / `1200` / `2` | Server-side assisted review budget ceilings. |
| `--candidate-budget <int>` | `5000` | Maximum active records scanned per hybrid search. |
| `--max-payload-bytes <int>` | `1048576` | Maximum JSON-RPC message body size. |

### Safety Invariants in MCP
- **Read-only by default**: Without `--allow-write` or `--allow-export`, only read-only tools are advertised and dispatchable.
- **Untrusted content framing**: Every returned record, recall hit, history entry, and review item carries `"trust": "untrusted-stored-content"` (and delimiter-wrapped `framed_text` in assisted review).
- **Online-only MCP outcomes**: `memory_record_outcome` accepts only `source="online"` (explicitly rejecting `counterfactual` or `verified_check` without recording) so untrusted MCP calls can never manipulate utility rankings, hiding, or retirement.
- **Isolated assisted review mode (`--memory-review assisted`)**:
  - Exposes **only** the 3 review tools (`memory_maintenance_status`, `memory_review_next`, `memory_review_submit`) — general memory, write, and export tools are completely hidden and rejected on direct JSON-RPC calls.
  - Requires `--workspace` and out-of-band approval via `--review-approved-ids` or `--review-approved-file` (0 records are approved by default; ordinary writers setting `metadata["review_approved"]=True` cannot self-approve).
  - Strictly proposals-only: zero mutations to `memories`, `memory_utility`, retirement state, or `audit_journal`.

---

## 2. Claude Code Integration

Project-scoped Claude Code templates live in [`integrations/claude_code/`](../integrations/claude_code/README.md):

- **Setup & Usage Guide**: [`integrations/claude_code/README.md`](../integrations/claude_code/README.md)
- **Standard MCP config**: [`integrations/claude_code/mcp_config.json`](../integrations/claude_code/mcp_config.json)
- **Dedicated Assisted-Review MCP config**: [`integrations/claude_code/mcp.review.example.json`](../integrations/claude_code/mcp.review.example.json)
- **Project-scoped reviewer subagent**: [`integrations/claude_code/memory-reviewer.md`](../integrations/claude_code/memory-reviewer.md)

Minimal read-only `.mcp.json` example:

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "mnemocore-mcp",
      "args": [
        "--db", ".mnemocore/memory.db",
        "--tenant", "local",
        "--user", "default",
        "--agent", "default",
        "--workspace", "my-project"
      ]
    }
  }
}
```

Add `--allow-write --admission strict` only when you want the agent to persist new memories. For explicit, on-demand, proposals-only review, use a **separate** MCP entry pointing at `mnemocore-mcp --memory-review assisted --workspace my-project --review-approved-file .mnemocore/review-approved-ids.txt`.

---

## 3. OpenAI Codex Integration

Project-scoped OpenAI Codex templates live in [`integrations/codex/`](../integrations/codex/README.md):

- **Setup & Host Tool-Inheritance Notes**: [`integrations/codex/README.md`](../integrations/codex/README.md)
- **Subagent & MCP TOML example**: [`integrations/codex/memory-reviewer.toml`](../integrations/codex/memory-reviewer.toml)

Because some hosts inherit parent MCP server tools into subagents, keep the assisted-review server on a dedicated `--memory-review assisted` endpoint and follow the isolation checklist in [`integrations/codex/README.md`](../integrations/codex/README.md).

You can test the full stdio assisted-review flow locally with zero API keys:

```bash
PYTHONPATH=src python examples/assisted_memory_review_demo.py
```

---

## 4. Optional FastAPI HTTP Surface (`mnemocore[server]`)

For deployments that need a scoped HTTP API rather than local stdio MCP, install `pip install "mnemocore[server]"` and wire `create_v3_app` with an explicit `ScopeAuthorizer`:

```python
from fastapi import Request
from mnemocore.agent_memory import MemoryScope
from mnemocore.api.scope_authorization import ScopeAuthorizer
from mnemocore.api.v3_app import create_v3_app


class StaticTokenAuthorizer(ScopeAuthorizer):
    async def authorize(self, request: Request, scope: MemoryScope) -> bool:
        token = request.headers.get("X-Scope-Token")
        return token == f"{scope.tenant_id}:{scope.user_id}"


app = create_v3_app("memory.db", scope_authorizer=StaticTokenAuthorizer())
```

Without a configured `scope_authorizer`, all `/v3/memories` routes fail closed with `HTTP 503 Service Unavailable`. See [API Reference](API.md) for route schemas.
