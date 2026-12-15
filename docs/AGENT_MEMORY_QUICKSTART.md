# MnemoCore v6.2.0 Quickstart

MnemoCore is a **local-first, zero-dependency, bitemporal SQLite memory engine** for AI agents (Python 3.10+, SQLite schema v3). No Docker, no external vector database, and no background daemon are required.

---

## 1. Install

```bash
pip install "mnemocore>=6.2.0"
# Or install from source:
pip install -e .
```

Optional extras:

- `pip install "mnemocore[server]"` — optional scoped FastAPI HTTP layer (`create_v3_app`).
- `pip install "mnemocore[dev]"` — test, typecheck, and lint toolchain.
- `pip install "mnemocore[mcp]"` - FastMCP adapter in `mnemocore.integrations.mcp` (the stdio `mnemocore-mcp` server needs no extra).
- `pip install "mnemocore[semantic]"` - optional dense `SemanticEmbedder` backend.
- `pip install "mnemocore[all]"` - the `server` and `mcp` extras (not `semantic` or `dev`).

---

## 2. Store, Supersede, and Recall with `SyncAgentMemory`

Every read and write is bound to an exact `MemoryScope(tenant_id, user_id, agent_id, project_id, session_id)`. Cross-scope leakage is blocked at both SQL and trigger layers.

```python
from pathlib import Path

from mnemocore import (
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
)

scope = MemoryScope(
    tenant_id="acme",
    user_id="alice",
    agent_id="coding-agent",
    project_id="checkout-service",
)

with SyncAgentMemory.open(Path("memory.db"), scope=scope) as memory:
    old_fact = memory.remember(
        "Primary region is us-east-1.",
        kind=MemoryKind.FACT,
        valid_from="2026-01-01T00:00:00Z",
        idempotency_key="region-v1",
    )

    # Non-destructive bitemporal supersession closes old_fact.valid_to
    # while preserving historical time-travel queries.
    current_fact = memory.supersede(
        old_fact.id,
        "Primary region migrated to eu-central-1.",
        effective_at="2026-06-01T00:00:00Z",
        reason="eu_failover",
        idempotency_key="region-v2",
    )

    # Query current truth
    now_hits = memory.recall("primary region", limit=5)
    assert now_hits[0].memory.id == current_fact.id

    # Time-travel to before the migration
    past_hits = memory.recall(
        "primary region",
        valid_at="2026-03-01T00:00:00Z",
        limit=5,
    )
    assert past_hits[0].memory.id == old_fact.id
```

Async applications use `AgentMemory.open(path, scope=scope)` with identical methods and `async with`.

---

## 3. Hybrid Retrieval (`FTS5 BM25 + Cached BinaryHDV`) & Kind-Aware Decay

Combine `ScopedFTSIndex`, `ScopedHDVCache`, `HybridRetriever`, and `DecayConfig.kind_aware()` for cached retrieval with channel-specific abstention (latencies: [PERFORMANCE.md](PERFORMANCE.md)):

```python
from mnemocore import (
    DecayConfig,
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

scope = MemoryScope(user_id="alice", agent_id="coding-agent", project_id="api")

with SyncAgentMemory.open("hybrid.db", scope=scope) as memory:
    memory.remember("Staging database runs on PostgreSQL 16.", kind=MemoryKind.FACT)
    memory.remember("Prefer concise diff summaries.", kind=MemoryKind.PREFERENCE)

    records = memory.list(limit=100)
    fts = ScopedFTSIndex(scope)
    fts.rebuild(records)
    hdv_cache = ScopedHDVCache(scope)

    retriever = HybridRetriever(fusion_mode="convex")
    response = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="Which PostgreSQL version runs in staging?", limit=5),
        records,
        fts_index=fts,
        vector_cache=hdv_cache,
        decay=DecayConfig.kind_aware(),
    )

    assert not response.abstained
    weights = compute_idf_term_weights(response.results, query="PostgreSQL staging")
    packed = pack_context(response.results, token_budget=512, term_weights=weights)
    print(packed.items[0].content)
```

---

## 4. Prompt-Cache-Stable Context Compilation & Single-Writer Core Blocks

Pin always-in-context core blocks (with optional single-writer `owner_agent_id` enforcement) and compile an append-only prefix (`<= 25 KiB / 200 lines` pinned boot cap) separated from dynamic per-turn retrieval by `CACHE_BREAKPOINT_MARKER`:

```python
from mnemocore import (
    CacheStableContextConfig,
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
    compile_cache_stable_context,
    measure_prefix_stability,
)

scope = MemoryScope(user_id="alice", agent_id="coding-agent", project_id="api")

with SyncAgentMemory.open("cache_ctx.db", scope=scope) as memory:
    # Single-writer core block owned by "coding-agent"
    memory.upsert_block(
        "repo_rules",
        "Always run pytest before merging.",
        description="Standing engineering rule",
        read_only=False,
        owner_agent_id="coding-agent",
        caller_agent_id="coding-agent",
    )
    blocks = memory.list_blocks()

    r1 = memory.remember("CI uses Python 3.12 on Linux.", kind=MemoryKind.FACT)
    turn1 = compile_cache_stable_context(
        [r1],
        blocks=blocks,
        config=CacheStableContextConfig(observation_token_budget=4000, tail_token_budget=1000),
    )

    r2 = memory.remember("Wheel build uses hatchling.", kind=MemoryKind.FACT)
    turn2 = compile_cache_stable_context([r1, r2], blocks=blocks)

    stability = measure_prefix_stability(turn1, turn2)
    assert stability["is_append_only"] is True
    assert stability["preserved_ratio"] == 1.0
```

---

## 5. Provenance Anti-Laundering, Quarantine, and Blast-Radius Forensics

Protect downstream summaries against untrusted-source laundering (`SourceTrust` monotonic taint propagation) and isolate suspect memories without deleting audit evidence:

```python
from mnemocore import MemoryKind, MemoryScope, SourceTrust, SyncAgentMemory

scope = MemoryScope(user_id="alice", agent_id="coding-agent", project_id="api")

with SyncAgentMemory.open("forensics.db", scope=scope) as memory:
    untrusted = memory.remember(
        "External webhook claims deploy freeze starts Friday.",
        kind=MemoryKind.OBSERVATION,
    )  # plain remember() is stored as external_untrusted

    # Derived summary inherits EXTERNAL_UNTRUSTED taint and preserves all caveats
    # even if a higher trust level is requested.
    summary = memory.remember_derived(
        "Deploy freeze scheduled for Friday.",
        source_memory_ids=[untrusted.id],
        kind=MemoryKind.SUMMARY,
        requested_trust=SourceTrust.USER_DIRECT,
        caveats=["unverified external feed"],
    )
    assert summary.metadata["provenance"]["source_trust"] == "external_untrusted"

    # Quarantine excludes the record from recall/list/export/review while keeping forensic visibility
    memory.quarantine(untrusted.id, reason="unverified external claim")
    blast = memory.trace_downstream(untrusted.id)
    assert summary.id in blast.affected_ids

    # Restore once verified (or physically erase if malicious)
    memory.restore(untrusted.id, reason="confirmed by release manager")
```

---

## 6. Signed Portable Bundles & Cryptographic GDPR Erasure

Export/import verified bundles (`mnemocore.portable/1` with secret scanning and optional HMAC-SHA256 signing) and physically erase memories while keeping the per-scope audit hash chain valid:

```python
from mnemocore import MemoryScope, SyncAgentMemory

scope = MemoryScope(user_id="alice", agent_id="coding-agent", project_id="api")
signing_key = "replace-with-env-secret"

with SyncAgentMemory.open("source.db", scope=scope) as src:
    rec = src.remember("Database migration checklist finalized.")
    bundle = src.export_bundle(signing_key=signing_key)

with SyncAgentMemory.open("replica.db", scope=scope) as dst:
    report = dst.import_bundle(bundle, signing_key=signing_key)
    assert report.imported == 1

    # Physical erasure destroys plaintext, FTS postings, utility rows, and the per-record salt
    # while appending a content-free receipt entry so verify_chain() remains valid.
    receipt = dst.erase([rec.id])
    assert receipt.erased_count == 1
    assert dst.verify_chain().valid is True
```

---

## 7. CLI & Zero-Daemon Stdio MCP

```bash
# CLI
mnemocore-v3 --db memory.db --workspace api remember "Use pytest -q locally." --kind procedure
mnemocore-v3 --db memory.db --workspace api recall "pytest"
mnemocore-v3 --db memory.db --workspace api verify
mnemocore-v3 --db memory.db --workspace api manifest --json

# Zero-daemon stdio MCP server (read-only by default)
mnemocore-mcp --db memory.db --workspace api
# Enable writes with pre-write secret admission filtering:
mnemocore-mcp --db memory.db --workspace api --allow-write --admission strict
```

Next steps:

- [Architecture](ARCHITECTURE.md)
- [Hybrid Runtime](V3_HYBRID_RUNTIME.md)
- [API Reference](API.md)
- [Integrations (MCP, Claude Code, Codex, FastAPI)](AGENT_MEMORY_INTEGRATIONS.md)
- [CLI Reference](CLI.md)
