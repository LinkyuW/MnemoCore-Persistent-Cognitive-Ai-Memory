# MnemoCore Deployment Guide

MnemoCore v6 is a **local-first, zero-dependency, single-file SQLite memory engine** for Python 3.10+. There is no mandatory daemon, no Docker container, no Redis, and no external vector database required for the core engine, CLI, or stdio MCP server.

---

## 1. Local Embedded Python Library (Recommended Default)

Install the zero-dependency core package and point `AgentMemory` or `SyncAgentMemory` at a local SQLite file:

```bash
pip install mnemocore
```

```python
from mnemocore import MemoryScope, SyncAgentMemory

scope = MemoryScope(
    tenant_id="acme",
    user_id="alice",
    agent_id="assistant",
    project_id="backend",
)

with SyncAgentMemory.open("./data/memory.db", scope=scope) as memory:
    memory.remember("Release branches freeze on Thursdays at 16:00 UTC.")
    hits = memory.recall("When is the release freeze?")
```

### Persistence & Permissions

- MnemoCore opens SQLite in WAL mode with foreign keys enforced and restricts database and lock file permissions to owner-only (`0600`) on POSIX platforms.
- Every record, block, audit-journal entry, and utility observation is bound to an exact `MemoryScope` with fail-closed isolation.
- Keep database files on durable local filesystems that support POSIX advisory locking (avoid uncoordinated network filesystems such as NFS for concurrent SQLite writers).

---

## 2. Zero-Daemon Stdio MCP Server (`mnemocore-mcp`)

For coding agents and desktop AI clients (Claude Code, Cursor, Codex, Windsurf), run `mnemocore-mcp` over stdio directly against the local SQLite database. No background HTTP server or port binding is needed.

### Read-Only Default Configuration

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "mnemocore-mcp",
      "args": [
        "--db", "/path/to/memory.db",
        "--tenant", "local",
        "--user", "default",
        "--agent", "default"
      ]
    }
  }
}
```

### Security & Opt-In Flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--allow-write` | `false` | Opt in to write tools (`memory_remember`, `memory_forget`, `memory_record_outcome`, block edits, quarantine/restore). |
| `--allow-export` | `false` | Opt in to `memory_export`. |
| `--admission {off,content,strict}` | `off` | Pre-write secret, high-entropy token, and near-duplicate screening via `AdmissionFilter`. |
| `--model ID` | *(none)* | Bind caller model ID for per-model counterfactual utility hiding (`hidden_for`). |
| `--candidate-budget N` | `5000` | Upper bound on records scanned per retrieval call. |
| `--max-payload-bytes N` | `1048576` | Hard JSON-RPC frame size limit (1 MiB default). |

- All stored content returned over MCP is tagged `untrusted-stored-content` to separate recalled data from executable instructions.
- `memory_record_outcome` over MCP is strictly restricted to `source="online"` (which carries zero ranking or retirement weight), preventing untrusted clients from forging counterfactual or verified check outcomes.

### Opt-In Assisted Memory Review Mode (Proposals-Only)

Run a dedicated read-only review endpoint that exposes only `memory_maintenance_status`, `memory_review_next`, and `memory_review_submit` over an explicit out-of-band allowlist of approved IDs:

```bash
mnemocore-mcp \
  --db ./memory.db \
  --tenant local --user default --agent default \
  --workspace my-project \
  --memory-review assisted \
  --review-approved-file ./approved_ids.txt \
  --review-max-notes 30 \
  --review-max-input-tokens 6000 \
  --review-max-output-tokens 1200 \
  --review-max-per-session 2
```

Without `--review-approved-ids` or `--review-approved-file`, assisted review defaults to **0 approved records** so ordinary writers cannot self-approve memories. See [integrations/claude_code/README.md](../integrations/claude_code/README.md) and [integrations/codex/README.md](../integrations/codex/README.md) for client templates.

---

## 3. Optional Scoped FastAPI HTTP Service (`mnemocore[server]`)

When you need an HTTP service boundary, install the optional `[server]` extra (`fastapi`, `pydantic`, `uvicorn`) and compose the standalone v3 FastAPI app with a mandatory `ScopeAuthorizer`:

```bash
pip install "mnemocore[server]"
```

```python
from mnemocore.api import create_v3_app
from mnemocore.api.scope_authorization import ScopeAuthorizer

# Implement a ScopeAuthorizer that maps authenticated caller credentials
# (JWT, mTLS, API gateway headers) to the exact authorized MemoryScope.
app = create_v3_app(
    sqlite_path="/var/lib/mnemocore/memory.db",
    scope_authorizer=my_scope_authorizer,
)
```

Serve behind a TLS-terminating reverse proxy bound to loopback:

```bash
uvicorn my_app.server:app --host 127.0.0.1 --port 8100 --workers 1
```

### HTTP Deployment Requirements

- **Fail-closed authorization**: If `scope_authorizer` is omitted, all memory routes reject requests. Never rely on a single shared global API key for multi-tenant scope isolation.
- **Single-writer discipline**: SQLite is single-writer; run a single Uvicorn worker per SQLite file (or partition tenants across separate SQLite files).
- **Network perimeter**: Bind Uvicorn to `127.0.0.1` and enforce TLS, authentication, rate limiting, and request-size limits at your reverse proxy or ingress.

---

## 4. Backup, Portable Bundles & Physical Erasure

### Portable Bundle Backups (`mnemocore.portable/1`)

For logical, verifiable, scope-isolated backups or cross-machine transfers, use `mnemocore-v3 export` and `import` with an HMAC-SHA256 signing key:

```bash
export MNEMOCORE_BUNDLE_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"

# Export (secret-scanned by default, written atomically with 0600 permissions on POSIX)
mnemocore-v3 --db ./memory.db export \
  --output ./backups/scope-bundle.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY

# Verify & import on destination (pass --trust-ledger only for your own trusted backups)
mnemocore-v3 --db ./restored.db import ./backups/scope-bundle.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY \
  --trust-ledger
```

### Raw SQLite Backups

If taking file-level SQLite backups instead of portable bundles, always use SQLite's online backup API or `VACUUM INTO` so WAL state is captured consistently; copying only the `.db` file while a `-wal` file is active can produce a corrupted or stale snapshot.

### Hybrid Sidecar (`<db>.hybrid.db`) Is Rebuildable

`mnemocore-mcp` and `HybridMemoryRuntime(persist_projections=True)` keep derived retrieval projections (associative graph state, a sync watermark, and, when a semantic embedder is configured, 1-bit quantized embeddings) in a co-located `<db>.hybrid.db` file, with `-wal` / `-shm` companions while it is open. It is a cache, not a source of truth: everything in it is derived from `memory.db`, and portable bundles never contain it.

- **Backups**: you can omit it. Include it only if you also back up `memory.db` at the same point in time, and delete any existing sidecar before restoring an older `memory.db`.
- **Rebuild**: there is no dedicated rebuild command. Stop the server, delete the `.hybrid.db` file (and its `-wal` / `-shm`), and it is created again on first use by a write-enabled runtime (`mnemocore-mcp --allow-write`, or `persist_projections=True`), then repopulated incrementally from `memory.db` via its stored watermark.
- **Read-only servers** (`mnemocore-mcp` without `--allow-write`) never create or modify the sidecar and fall back to in-memory indexes when it is absent.
- **Erasure**: `erase()` also scrubs the sidecar (it refuses to scrub a symlinked sidecar), so erased content does not linger in derived projections.

### Provable Forgetting (`erase()`) & Audit Verification

- `memory.erase(memory_ids, cascade=...)` executes under a cooperative cross-process sidecar lock, verifies exact scope ownership, deletes target memories, salts, and utility rows, appends a content-free `erased` entry to `audit_journal`, compacts via `VACUUM`, verifies integrity/foreign keys, and returns a content-free `ErasureReceipt`.
- All processes accessing the database must coordinate through `SQLiteMemoryStore` / `AgentMemory` during physical erasure.
- Periodically run `mnemocore-v3 --db ./memory.db verify` and `manifest --json` to verify per-scope SHA-256 journal continuity.
