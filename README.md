# MnemoCore

**Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.**

<p align="left">
  <a href="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml"><img src="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI/CD Pipeline" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Core%20Dependencies-Zero%20(stdlib)-2ea44f?style=flat-square" alt="Zero Core Dependencies" />
  <img src="https://img.shields.io/badge/Persistence-SQLite%20Bitemporal-003B57?style=flat-square" alt="SQLite Bitemporal" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" /></a>
</p>

MnemoCore gives AI agents durable, exact-scope memory in a single SQLite file—no Docker, no Redis, no Qdrant, and zero runtime pip dependencies for the core engine.

## Why MnemoCore

- **Zero-dependency core**: `AgentMemory`, `SyncAgentMemory`, `HybridRetriever`, `ScopedFTSIndex`, `ScopedHDVCache`, `AdmissionFilter`, `pack_context`, `calibrate_conformal_threshold`, `bitemporal_ppr`, `mnemocore-mcp`, and `mnemocore-v3` run on Python 3.10+ standard library alone.
- **Exact-scope isolation**: Every record is bound to a `MemoryScope(tenant_id, user_id, agent_id, project_id, session_id)` with fail-closed scoping and zero cross-tenant leakage.
- **Bitemporal truth & auditable erasure**: Track `[valid_from, valid_to)` and `known_at`, `supersede()` outdated facts without losing `history()`, and issue auditable `forget()` or public `erase()` physical-erasure receipts (`ErasureReceipt`).
- **Hybrid FTS5 + BinaryHDV retrieval (`v3.1–v3.4`)**:
  - **FTS5 availability note**: Core SQLite `AgentMemory` recall requires SQLite builds compiled with `fts5`; standalone `hybrid.ScopedFTSIndex` automatically falls back to a pure-Python BM25 scorer when `fts5` is unavailable.
  - **`ScopedHDVCache` (v3.1)**: Bounded, exact-scope LRU cache for precomputed 256-bit `BinaryHDV` vectors keyed by record ID, revision timestamp, content hash, and encoder version.
  - **Recommended `convex` fusion & abstention**: Combine lexical/FTS5 BM25 and BinaryHDV Hamming similarity with `HybridRetriever(fusion_mode="convex")` (recommended default) or `"rrf"`, plus score-shape abstention.
  - **True order-invariant submodular packing (v3.2)**: `pack_context()` with `compute_idf_term_weights()` and `evaluate_packed_utility()` selects diverse memories within strict token budgets.
  - **Conformal Risk Control (v3.3)**: `calibrate_conformal_threshold()` and `apply_conformal_gate()` provide distribution-free finite-sample abstention thresholds with explicit `abstain_all` small-sample safety.
  - **Bitemporal Personalized PageRank (v3.4)**: `bitemporal_ppr()` discovers multi-hop associative evidence paths over time-bounded `[valid_from, valid_to)` / `known_at` relation graphs—including accurate pre-supersession interval replay across retroactive supersessions—while excluding `supersedes` / `contradicts` edges.
- **Pre-write admission guard**: Opt-in `AdmissionFilter` screens out accidental secrets/API keys, high-entropy tokens, stack traces, bulk code dumps, trivial chitchat, and BinaryHDV near-duplicates before persistence.
- **Zero-daemon stdio MCP**: Plug straight into Claude Code, Cursor, Codex, or Windsurf over stdio—read-only by default, with explicit `--allow-write` opt-in.

---

## Install

```bash
# From PyPI (recommended once 5.0.0 is published)
pip install "mnemocore>=5.0.0"

# Or install directly from source (until 5.0.0 is published on PyPI)
pip install -e .

# Optional extras
pip install "mnemocore[server]"   # FastAPI / Uvicorn HTTP REST server (v3_app)
pip install "mnemocore[mcp]"      # Optional official MCP SDK integration
pip install "mnemocore[all]"      # server + mcp extras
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

## Bitemporal Updates, Admission Guard, Hybrid Retrieval & Context Packing

```python
from mnemocore import (
    AdmissionFilter,
    HybridRetriever,
    MemoryKind,
    MemoryScope,
    ScopedFTSIndex,
    ScopedHDVCache,
    SyncAgentMemory,
    compute_idf_term_weights,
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

    # 3. Rebuildable FTS5 BM25 + cached BinaryHDV hybrid recall with convex fusion
    records = memory.list(limit=500)
    fts = ScopedFTSIndex(scope)
    fts.rebuild(records)
    vector_cache = ScopedHDVCache(scope)

    retriever = HybridRetriever(fusion_mode="convex")
    response = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="Which region is primary now?", limit=5),
        records,
        fts_index=fts,
        vector_cache=vector_cache,
    )

    # 4. Pack diverse, non-redundant hits into a strict token budget
    if not response.abstained:
        weights = compute_idf_term_weights(
            [hit.memory for hit in response.results],
            query="Which region is primary now?",
        )
        packed = pack_context(response.results, token_budget=256, term_weights=weights)
        for item in packed.items:
            print(f"[{item.score:.3f}] {item.content}")
```

---

## Zero-Daemon Stdio MCP Server (Claude Code / Cursor / Codex)

`mnemocore-mcp` speaks JSON-RPC 2.0 (`Content-Length` or newline-delimited JSON) directly over stdio against your local SQLite file—**read-only by default** (`memory_search`, `memory_get`, `memory_history`, `memory_stats`). Pass `--allow-write` to enable `memory_remember` and `memory_forget`.

Both `mnemocore-mcp` and `mnemocore-v3` default to `--tenant local --user default --agent default` so CLI and MCP invocations share the exact same scope out of the box:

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

### Lightweight v3 CLI (`mnemocore-v3`)

```bash
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default remember "Use WAL mode for SQLite."
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default recall "SQLite journal mode"
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default history <memory_id>
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default stats --json
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default mcp --allow-write
```

---

## Reproducible Retrieval & Abstention Benchmark

Run the pure-stdlib synthetic benchmark locally (~17 s, zero external services required):

```bash
PYTHONPATH=src python benchmarks/retrieval_eval.py
```

Measured deterministically on Windows (Python 3.12.10) across the 66-record synthetic corpus (54 active target facts, 6 superseded bitemporal facts, 6 foreign-scope decoys; 24 queries across `literal`, `paraphrase`, `multi_hop`, `temporal_update`, `scope_isolation`, `unanswerable`):

| Mode | Recall@1 | Recall@5 | MRR | Scope Isolation | Abstention Acc | Cold Build (ms) | Warm p50 (ms) | Warm p95 (ms) | Cache Hit | Peak RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% | - | 0.77 | 1.33 | - | 0.004 |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% | 371.10 | 3.82 | 5.95 | 100.0% | 0.007 |
| `hybrid` | 100.0% | 100.0% | 1.000 | 100.0% | 75.0% | - | 259.62 | 290.63 | - | 0.113 |
| `hybrid_fts5` | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 373.11 | 5.18 | 8.01 | 100.0% | 0.014 |

Packing retention (`hybrid_fts5` + `pack_context` with IDF term weights at 256 and 512 token budgets): **100.0%** pre-pack and post-pack all-evidence recall (**100.0%** conditional retention across 16 positive queries; avg 192.9 tokens / 9.3 items at budget 256, and 210.4 tokens / 10.1 items at budget 512).

---

## Documentation & Optional HTTP API

- **v3 Quickstart & Migration**: [docs/AGENT_MEMORY_QUICKSTART.md](docs/AGENT_MEMORY_QUICKSTART.md)
- **v3 Hybrid Runtime**: [docs/V3_HYBRID_RUNTIME.md](docs/V3_HYBRID_RUNTIME.md)
- **Optional v3 REST API**: install `pip install "mnemocore[server]"` and construct `mnemocore.api.create_v3_app(sqlite_path, scope_authorizer=...)`.

## License

MIT — see [LICENSE](LICENSE).
