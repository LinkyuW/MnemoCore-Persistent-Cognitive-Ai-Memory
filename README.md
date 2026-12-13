# MnemoCore

**Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.**

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Core%20Dependencies-Zero%20(stdlib)-2ea44f?style=flat-square" alt="Zero Core Dependencies" />
  <img src="https://img.shields.io/badge/Persistence-SQLite%20Bitemporal-003B57?style=flat-square" alt="SQLite Bitemporal" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" />
</p>

MnemoCore gives AI agents durable, exact-scope memory in a single SQLite file—no Docker, no Redis, no Qdrant, and zero runtime pip dependencies for the core engine.

## Why MnemoCore

- **Zero-dependency core**: `AgentMemory`, `SyncAgentMemory`, `HybridRetriever`, `ScopedFTSIndex`, `AdmissionFilter`, `pack_context`, `mnemocore-mcp`, and `mnemocore-v3` run on Python 3.10+ standard library alone.
- **Exact-scope isolation**: Every record is bound to a `MemoryScope(tenant_id, user_id, agent_id, project_id, session_id)` with fail-closed scoping and zero cross-tenant leakage.
- **Bitemporal truth & audit trail**: Track `[valid_from, valid_to)` and `known_at`, `supersede()` outdated facts without losing `history()`, and issue auditable `forget()` or physical erasure receipts.
- **Hybrid FTS5 + BinaryHDV retrieval with abstention**: Combine SQLite FTS5 BM25 (with automatic pure-Python fallback) and 256-bit BinaryHDV Hamming similarity, calibrated RRF/convex fusion, score-shape abstention, and greedy submodular token-budget packing (`pack_context`).
- **Pre-write admission guard**: Opt-in `AdmissionFilter` screens out accidental secrets/API keys, stack traces, bulk code dumps, trivial chitchat, and BinaryHDV near-duplicates before persistence.
- **Zero-daemon stdio MCP**: Plug straight into Claude Code, Cursor, Codex, or Windsurf over stdio—read-only by default, with explicit `--allow-write` opt-in.

---

## Install

```bash
# Core v3 engine + FTS5/HDV hybrid retrieval + stdio MCP + v3 CLI (zero dependencies)
pip install mnemocore

# Optional extras
pip install "mnemocore[server]"   # FastAPI REST server & vector/cache backends
pip install "mnemocore[legacy]"   # Legacy v2 HAIM engine dependencies
pip install "mnemocore[all]"      # Full stack (server + cli + legacy + viz + llm)
pip install "mnemocore[dev]"      # Development & test suite dependencies
```

---

## 5-Line Quickstart

```python
from mnemocore import SyncAgentMemory, MemoryScope

scope = MemoryScope(tenant_id="local", user_id="dev", agent_id="assistant")
with SyncAgentMemory.open("./memory.db", scope=scope) as memory:
    memory.remember("Release branches freeze on Thursdays at 16:00 UTC.")
    hits = memory.recall("When is the release freeze?")
    print(hits[0].memory.content)
```

---

## Bitemporal Updates, Admission Guard, Hybrid FTS5 & Context Packing

```python
from mnemocore import (
    AdmissionFilter,
    HybridRetriever,
    MemoryKind,
    MemoryScope,
    ScopedFTSIndex,
    SyncAgentMemory,
    pack_context,
)
from mnemocore.hybrid import RetrievalRequest

scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")

with SyncAgentMemory.open("./memory.db", scope=scope) as memory:
    # 1. Screen candidate writes before persistence
    guard = AdmissionFilter()
    decision = guard.evaluate("Primary region migrated from us-east-1 to eu-central-1.")
    if decision.admitted:
        old = memory.remember(
            "Primary region is us-east-1.",
            kind=MemoryKind.FACT,
            valid_from="2026-01-01T00:00:00Z",
        )
        # 2. Bitemporal supersession preserves full history
        memory.supersede(
            old.id,
            "Primary region migrated to eu-central-1.",
            effective_at="2026-06-01T00:00:00Z",
            reason="eu_failover",
        )

    # 3. Rebuildable FTS5 BM25 + BinaryHDV hybrid recall with abstention
    records = memory.list(limit=500)
    fts = ScopedFTSIndex(scope)
    fts.rebuild(records)

    retriever = HybridRetriever(fusion_mode="rrf")
    response = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="Which region is primary now?", limit=5),
        records,
        fts_index=fts,
    )

    # 4. Pack diverse, non-redundant hits into a strict token budget
    if not response.abstained:
        packed = pack_context(response.results, token_budget=256)
        for item in packed.items:
            print(f"[{item.score:.3f}] {item.content}")
```

---

## Zero-Daemon Stdio MCP Server (Claude Code / Cursor / Codex)

`mnemocore-mcp` speaks JSON-RPC 2.0 (`Content-Length` or newline-delimited JSON) directly over stdio against your local SQLite file—**read-only by default** (`memory_search`, `memory_get`, `memory_history`, `memory_stats`). Pass `--allow-write` to enable `memory_remember` and `memory_forget`.

Add to `.mcp.json`, Claude Code, Cursor, or Codex MCP settings:

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "mnemocore-mcp",
      "args": [
        "--db", "./memory.db",
        "--tenant", "local",
        "--user", "default",
        "--agent", "coding-agent"
      ]
    }
  }
}
```

### Lightweight v3 CLI (`mnemocore-v3`)

```bash
mnemocore-v3 --db ./memory.db --tenant local --user default remember "Use WAL mode for SQLite."
mnemocore-v3 --db ./memory.db --tenant local --user default recall "SQLite journal mode"
mnemocore-v3 --db ./memory.db --tenant local --user default history <memory_id>
mnemocore-v3 --db ./memory.db --tenant local --user default stats --json
mnemocore-v3 --db ./memory.db --tenant local --user default mcp --allow-write
```

---

## Reproducible Retrieval & Abstention Benchmark

Run the pure-stdlib synthetic benchmark locally in under 30 seconds (no external services required):

```bash
PYTHONPATH=src python benchmarks/retrieval_eval.py
```

Measured on the 66-record English synthetic corpus (54 active target facts, 6 superseded bitemporal pairs, 6 foreign-scope decoys; 24 queries across `literal`, `paraphrase`, `multi_hop`, `temporal_update`, `scope_isolation`, `unanswerable`):

| Mode | Recall@1 | Recall@5 | MRR | Scope Isolation | Abstention Acc | p50 (ms) | p95 (ms) | Peak RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 87.5% | 100.0% | 0.938 | 100.0% | 100.0% | 1.02 | 1.10 | 0.004 |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% | 4.13 | 5.22 | 0.007 |
| `hybrid` | 100.0% | 100.0% | 1.000 | 100.0% | 75.0% | 344.93 | 368.30 | 0.114 |
| `hybrid_fts5` | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 326.72 | 337.01 | 0.019 |

---

## Documentation & Legacy v2 Stack

- **v3 Quickstart & Migration**: [docs/AGENT_MEMORY_QUICKSTART.md](docs/AGENT_MEMORY_QUICKSTART.md)
- **Legacy v2 HAIM Server & Architecture**: install `pip install "mnemocore[legacy]"` or `pip install "mnemocore[server]"` and see [docs/](docs/) for v2 REST (`mnemocore`) and Click CLI (`mnemocore-cli`) documentation.

## License

MIT — see [LICENSE](LICENSE).
