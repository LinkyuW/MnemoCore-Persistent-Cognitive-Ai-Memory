# MnemoCore

**Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.**

<p align="left">
  <a href="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml"><img src="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI/CD Pipeline" /></a>
  <a href="https://pypi.org/project/mnemocore/"><img src="https://img.shields.io/badge/PyPI-mnemocore%206.2.0-0969DA?style=flat-square&logo=pypi&logoColor=white" alt="PyPI 6.2.0" /></a>
  <a href="https://huggingface.co/spaces/Granis87/MnemoCore-Demo"><img src="https://img.shields.io/badge/%F0%9F%A7%A0%20Live%20Demo-Hugging%20Face%20Space-FFD21E?style=flat-square" alt="Interactive Hugging Face Demo" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Core%20Dependencies-Zero%20(stdlib)-2ea44f?style=flat-square" alt="Zero Core Dependencies" />
  <img src="https://img.shields.io/badge/Persistence-SQLite%20Bitemporal-003B57?style=flat-square" alt="SQLite Bitemporal" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" /></a>
</p>

MnemoCore gives AI agents durable, exact-scope memory in a single SQLite file—no Docker, no Redis, no Qdrant, and zero runtime pip dependencies for the core engine.

> **Try it live:** [Interactive Hugging Face Demo](https://huggingface.co/spaces/Granis87/MnemoCore-Demo) · **Install:** `pip install mnemocore` · [5-Line Quickstart](#5-line-quickstart) · [Benchmarks](#reproducible-benchmarks) · [Docs](#documentation--optional-http-api)

## Why MnemoCore

- **Zero-dependency core**: `AgentMemory`, `SyncAgentMemory`, `HybridRetriever`, `ScopedFTSIndex`, `ScopedHDVCache`, `AdmissionFilter`, `UtilityLedger`, `run_sleep_cycle`, `pack_context`, `calibrate_conformal_threshold`, `bitemporal_ppr`, `infer_associative_edges`, `parse_temporal_query`, `mnemocore-mcp`, and `mnemocore-v3` run on Python 3.10+ standard library alone (`py.typed` PEP 561).
- **Exact-scope isolation**: Every record, block, journal entry, and utility observation is bound to a `MemoryScope(tenant_id, user_id, agent_id, project_id, session_id)` with fail-closed scoping and zero cross-tenant leakage.
- **Pinned Core Memory Blocks**: Always-in-context named blocks (`upsert_block`, `append_block`, `replace_block`) with `char_limit`, `read_only` immutable directives, optional `owner_agent_id` single-writer locks, and optimistic CAS `expected_version` concurrency control.
- **Prompt-Cache-Stable Context Compiler**: `compile_cache_stable_context()` / `CacheStableContextCompiler` pair `<25 KB / 200-line` pinned boot blocks with an append-only active observation log, explicit `CACHE_BREAKPOINT_MARKER`, and a `pack_context()` dynamic per-turn tail (`measure_prefix_stability()`).
- **OWASP ASI06 Provenance Anti-Laundering & Quarantine Forensics**: Monotonic taint propagation (`remember_derived()`, `SourceTrust`, `derive_provenance()`), caveat preservation, and reversible `quarantine()` / `restore()` / `trace_downstream()` blast-radius inspection (`MemoryStatus.QUARANTINED`).
- **Provable Forgetting & Hash-Chained Audit Journal**: Every scope maintains an immutable, content-free SHA-256 hash chain (`verify_chain()`) and self-hashing `StoreManifest` (`manifest()`) backed by 256-bit salted content commitments—`erase()` physically destroys salts and utility rows while keeping `verify_chain()` valid; `verify_commitments()` recomputes every salted commitment against the stored rows, and against per-memory journal anchors where they exist.
- **Portable Hash-Verified Bundles (`mnemocore.portable/1`)**: Export and verify canonical JSON bundles (`export_bundle` / `verify_bundle` / `import_bundle`) with atomic `AdmissionFilter` secret scanning across all fields and `trust_ledger=False` anti-poisoning defaults; unsigned bundles cannot overwrite existing pinned blocks (`overwrite_blocks=False`) or backdate knowledge time.
- **Counterfactual Utility Ledger & Sleep-with-Ground-Truth**: `UtilityLedger` tracks Beta posteriors across global, situation, and per-`(model, agent)` contexts (online outcomes carry zero ranking weight), while `run_sleep_cycle()` runs deterministic leave-one-out, add-one, and promotion probes to retire poisoned memories and hide model-harmful notes per model (`hidden_for`).
- **Bitemporal truth & Zero-LLM Hybrid Retrieval**:
  - **FTS5 availability note**: Core SQLite `AgentMemory` recall requires SQLite builds compiled with `fts5`; standalone `hybrid.ScopedFTSIndex` automatically falls back to a pure-Python BM25 scorer when `fts5` is unavailable. The fallback gives the same exact-scope isolation, but its scores are not identical to FTS5 (different IDF formula, stopword removal, and no diacritic folding).
  - **`ScopedHDVCache` & 10k+ scale retrieval (v6.1.0)**: Bounded exact-scope LRU BinaryHDV cache paired with bit-parallel `BinaryHDV.encode()` (`0.20 ms/record`, **31.5× faster**), 2-stage FTS5 candidate prefiltering above `1,000` records (`16.2×` cold / `5.9×` warm speedup at `10k`), opt-in `SemanticEmbedder` / `ScopedEmbeddingCache` / `FastEmbedAdapter` (`mnemocore[semantic]`), kind-aware `DecayConfig.kind_aware()`, rank-space RRF boosting, score-shape abstention, and conformal risk control.
  - **Order-invariant submodular packing**: `pack_context()` with `compute_idf_term_weights()` and `evaluate_packed_utility()` selects diverse memories within strict token budgets.
  - **Zero-LLM Associative Graph & NL Temporal Parsing**: `extract_entities()` + `infer_associative_edges()` automatically link `co_entity`, session `follows`, and BinaryHDV `similar_to` edges for `bitemporal_ppr()`, while `parse_temporal_query()`, `matches_tags()` (5 modes), and `compile_metadata_filter()` power natural-language temporal and structured queries.
- **Guided Onboarding, Contradiction Detection & Opt-In Bounded Dreamer (v6.2.0)**: Dry-run-first project onboarding (`plan_onboarding` / `apply_onboarding` / `mnemocore-v3 onboard`), 1-bit binary semantic quantization + incremental SQLite graph sidecar (`<db>.hybrid.db`), zero-LLM write-time contradiction detection (`detect_contradictions` / `find_contradictions`), intent-aware retrieval planning (`plan_retrieval`), and an opt-in, off-by-default bounded memory dreamer (`mnemocore-v3 dream`, `MNEMOCORE_DREAM=1`).
- **Pre-write admission guard & Zero-daemon stdio MCP**: Opt-in `AdmissionFilter` screens secrets, high-entropy tokens, stack traces, and near-duplicates; `mnemocore-mcp` runs read-only by default (`--allow-write` for writes/outcomes/blocks, `--allow-export` for portable bundle export, `--model` / `clientInfo` per-model utility filtering, and `untrusted-stored-content` payload framing).

---

## Install

```bash
# From PyPI (recommended)
pip install "mnemocore>=6.2.0"

# Or install directly from source
pip install -e .

# Optional extras
pip install "mnemocore[semantic]" # Optional local ONNX embeddings (FastEmbedAdapter)
pip install "mnemocore[server]"   # FastAPI / Uvicorn HTTP REST server (v3_app)
pip install "mnemocore[mcp]"      # Optional official MCP SDK integration
pip install "mnemocore[all]"      # server + mcp extras
pip install "mnemocore[dev]"      # Development & test suite dependencies
```

---

## 5-Line Quickstart

```bash
pip install mnemocore
```

```python
from mnemocore import MemoryScope, SyncAgentMemory

with SyncAgentMemory.open("demo.db", scope=MemoryScope(user_id="dev", agent_id="demo")) as mem:
    mem.remember("Primary database runs PostgreSQL 16 on port 5432.")
    hits = mem.recall("PostgreSQL port")
    print(hits[0].memory.content)
```

Explore more:
- **Interactive Browser Demo**: [Hugging Face Space (`Granis87/MnemoCore-Demo`)](https://huggingface.co/spaces/Granis87/MnemoCore-Demo) ([source](spaces/hf_static/index.html))
- **Runnable Synthetic MCP Review Demo**: `PYTHONPATH=src python examples/assisted_memory_review_demo.py`
- **Benchmarks & Guides**: [Reproducible Benchmarks](#reproducible-benchmarks) · [Documentation](#documentation--optional-http-api)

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
            response.results,
            query="Which region is primary now?",
        )
        packed = pack_context(response.results, token_budget=256, term_weights=weights)
        for item in packed.items:
            print(f"[{item.score:.3f}] {item.content}")
```

---

## Prompt-Cache-Stable Context, Provenance Quarantine & Kind-Aware Decay (v6.0.0)

```python
from mnemocore import (
    DecayConfig,
    HybridRetriever,
    MemoryKind,
    MemoryScope,
    SourceTrust,
    SyncAgentMemory,
    compile_cache_stable_context,
    measure_prefix_stability,
)
from mnemocore.hybrid import RetrievalRequest

scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")

with SyncAgentMemory.open("./memory.db", scope=scope) as memory:
    memory.upsert_block("rules", "Always run pytest before merge.", owner_agent_id="ops-bot")
    ext = memory.remember(
        "External webhook reported port 8080 timeout.",
        kind=MemoryKind.OBSERVATION,
    )  # plain remember() is stored as external_untrusted
    # Monotonic taint: derived summary stays external_untrusted even if USER_DIRECT is requested
    derived = memory.remember_derived(
        "Summary: port 8080 timeout reported.",
        source_memory_ids=[ext.id],
        requested_trust=SourceTrust.USER_DIRECT,
    )

    # Prompt-cache-stable prefix + dynamic per-turn tail
    turn1 = compile_cache_stable_context(memory.list(limit=100), blocks=memory.list_blocks())
    memory.remember("Confirmed root cause: firewall rule update.", kind=MemoryKind.FACT)
    turn2 = compile_cache_stable_context(memory.list(limit=100), blocks=memory.list_blocks())
    assert measure_prefix_stability(turn1, turn2)["is_append_only"] is True

    # Inspect downstream blast radius & quarantine/restore cleanly
    blast = memory.trace_downstream(ext.id)
    assert derived.id in blast.affected_ids
    memory.quarantine(ext.id, reason="unverified_webhook")
    memory.restore(ext.id, reason="confirmed_incident")

    # Kind-aware decay half-lives (observations decay in 14d; preferences stay at 1.0)
    retriever = HybridRetriever(fusion_mode="convex")
    response = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="firewall rule", limit=5),
        memory.list(limit=100),
        decay=DecayConfig.kind_aware(),
    )
```

---

## Zero-Daemon Stdio MCP Server (Claude Code / Cursor / Codex)

> **Read-only by default:** `mnemocore-mcp` starts with zero write, deletion, or export capabilities (`memory_search`, `memory_get`, `memory_history`, `memory_stats`, `memory_verify`, `memory_manifest`, `memory_blocks_list`, `memory_compile_cache_context`, `memory_trace_downstream`). All stored payloads are tagged `untrusted-stored-content`. Pass `--allow-write` to opt in to mutations, `--allow-export` for portable bundle export, or `--memory-review assisted --workspace <project>` for an isolated, proposals-only review endpoint.

`mnemocore-mcp` speaks JSON-RPC 2.0 (`Content-Length` or newline-delimited JSON) directly over stdio against your local SQLite file. Both `mnemocore-mcp` and `mnemocore-v3` default to `--tenant local --user default --agent default` so CLI and MCP invocations share the exact same scope out of the box:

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

**MCP Registry & Directory Manifests:**
- **Official MCP Registry (`io.github.robinalg87/mnemocore-mcp`)**: [server.json](server.json)
- **Smithery**: [smithery.yaml](smithery.yaml)
- **Glama**: [glama.json](glama.json)

### Lightweight v3 CLI (`mnemocore-v3`)

```bash
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default remember "Use WAL mode for SQLite."
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default recall "SQLite journal mode"
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default history <memory_id>
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default stats --json
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default blocks set rules "Always run pytest before merge."
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default compile-context --query "SQLite" --json
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default quarantine <memory_id> --reason "suspect_source"
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default restore <memory_id> --reason "verified_clean"
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default trace-downstream <memory_id> --json
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default verify
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default manifest --json
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default export --output backup.json
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default import backup.json
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default mcp --allow-write --allow-export
```

---

## Reproducible Benchmarks

### 1. Retrieval & Abstention Benchmark (`benchmarks/retrieval_eval.py`)

Run the pure-stdlib synthetic benchmark locally (`< 1 s`, zero external services required):

```bash
PYTHONPATH=src python benchmarks/retrieval_eval.py
```

Measured deterministically on Windows (Python 3.12.10) across the 66-record synthetic corpus (54 active target facts, 6 superseded bitemporal facts, 6 foreign-scope decoys; 24 queries across `literal`, `paraphrase`, `multi_hop`, `temporal_update`, `scope_isolation`, `unanswerable`):

| Mode | Recall@1 | Recall@5 | MRR | Scope Isolation | Abstention Acc | Cold Build (ms) | Warm p50 (ms) | Warm p95 (ms) | Cache Hit | Peak RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% | - | 0.68 | 0.85 | - | 0.004 |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% | 13.66 | 0.18 | 0.22 | 100.0% | 0.003 |
| `hybrid` | 100.0% | 100.0% | 1.000 | 100.0% | 75.0% | - | 10.14 | 15.81 | - | 0.115 |
| `hybrid_fts5` | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | 12.17 | 1.64 | 1.82 | 100.0% | 0.014 |

Packing retention (`hybrid_fts5` + `pack_context` with IDF term weights at 256 and 512 token budgets): **100.0%** pre-pack and post-pack all-evidence recall (**100.0%** conditional retention across 16 positive queries; avg 192.9 tokens / 9.3 items at budget 256, and 210.4 tokens / 10.1 items at budget 512).

### Assisted Memory Review (Opt-In, Proposals-Only)

Run a dedicated, read-only review endpoint (`mnemocore-mcp --memory-review assisted --workspace <project>`) exposing only `memory_maintenance_status`, `memory_review_next`, and `memory_review_submit` over explicitly approved records—with token/batch/session budgets, revision verification, and zero DB mutations:

- **Claude Code template**: [integrations/claude_code/README.md](integrations/claude_code/README.md) (`memory-reviewer.md`, `mcp.review.example.json`)
- **Codex template**: [integrations/codex/README.md](integrations/codex/README.md) (`memory-reviewer.toml`)
- **Runnable synthetic demo**: `PYTHONPATH=src python examples/assisted_memory_review_demo.py`

### 2. Sleep-with-Ground-Truth Consequence Benchmark (`benchmarks/consequence_eval.py`)

Run the zero-LLM counterfactual sleep benchmark locally (`synthetic_deterministic_eval`, strictly disjoint train vs held-out tasks at equal `context_size = 3`):

```bash
PYTHONPATH=src python benchmarks/consequence_eval.py
```

| Scenario | Held-Out Baseline | Held-Out Post-Sleep | Coverage | Mean Tokens / Task | False Retirements | Replays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Consequence | 16.7% | 100.0% | 100.0% -> 100.0% | 58.8 -> 30.7 (-47.9%) | 0 (retired 2/2 wrong) | 336 |
| Poisoning Resistance | 0.0% | 100.0% | 100.0% -> 100.0% | 46.5 -> 32.0 | 0 (detected 2/2 poison) | 50 |
| Cross-Model Split Utility | Model B 0.0% | Model A 100.0% / Model B 100.0% | A 100.0% / B 100.0% | 17.0 | 0 (`global_retired=False`, `hidden_B=True`) | 40 |

---

## Documentation & Optional HTTP API

- **Quickstart**: [docs/AGENT_MEMORY_QUICKSTART.md](docs/AGENT_MEMORY_QUICKSTART.md)
- **Architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Hybrid Runtime**: [docs/V3_HYBRID_RUNTIME.md](docs/V3_HYBRID_RUNTIME.md)
- **API Reference**: [docs/API.md](docs/API.md)
- **CLI Reference**: [docs/CLI.md](docs/CLI.md)
- **Configuration**: [docs/CONFIGURATION.md](docs/CONFIGURATION.md)
- **Forgetting & Erasure**: [docs/FORGETTING.md](docs/FORGETTING.md)
- **Event Ledger & Audit Journal**: [docs/EVENTS.md](docs/EVENTS.md)
- **Performance & Benchmarks**: [docs/PERFORMANCE.md](docs/PERFORMANCE.md)
- **Deployment Guide**: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- **Integrations (MCP, CLI, framework adapters, FastAPI)**: [integrations/README.md](integrations/README.md) and [docs/AGENT_MEMORY_INTEGRATIONS.md](docs/AGENT_MEMORY_INTEGRATIONS.md) — live adapters ship in `src/mnemocore/integrations/` (`mnemocore.integrations`) and `mnemocore.mcp`, not in the top-level `integrations/` directory, which only holds client templates
- **Roadmap**: [docs/ROADMAP.md](docs/ROADMAP.md)
- **Test Lanes & CI**: [docs/TEST_LANES.md](docs/TEST_LANES.md)
- **Glossary**: [docs/GLOSSARY.md](docs/GLOSSARY.md)
- **Bounded Dreamer**: [docs/DREAM.md](docs/DREAM.md)
- **Guided Onboarding**: [docs/ONBOARDING.md](docs/ONBOARDING.md)
- **Status Snapshot**: [docs/status/2026-12-15-v6.2.0-status.md](docs/status/2026-12-15-v6.2.0-status.md)
- **Security Policy & Beta Policy**: [SECURITY.md](SECURITY.md), [docs/BETA_POLICY.md](docs/BETA_POLICY.md)
- **Contributing**: [CONTRIBUTING.md](CONTRIBUTING.md)
- **Archived Pre-v3 Notes**: [docs/archive/README.md](docs/archive/README.md)
- **Optional v3 REST API**: install `pip install "mnemocore[server]"` and construct `mnemocore.api.create_v3_app(sqlite_path, scope_authorizer=...)`.

## License

MIT — see [LICENSE](LICENSE).
