# MnemoCore

**Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.**

<p align="left">
  <a href="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml"><img src="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI/CD Pipeline" /></a>
  <a href="https://pypi.org/project/mnemocore/"><img src="https://img.shields.io/badge/PyPI-mnemocore%207.0.2-0969DA?style=flat-square&logo=pypi&logoColor=white" alt="PyPI 7.0.2" /></a>
  <a href="https://registry.modelcontextprotocol.io/v0/servers?search=mnemocore"><img src="https://img.shields.io/badge/MCP%20Registry-io.github.RobinALG87%2Fmnemocore--mcp-111827?style=flat-square" alt="Official MCP Registry" /></a>
  <a href="https://glama.ai/mcp/servers/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory"><img src="https://glama.ai/mcp/servers/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/badges/score.svg" alt="Glama MCP" /></a>
  <a href="https://huggingface.co/spaces/Granis87/MnemoCore-Demo"><img src="https://img.shields.io/badge/%F0%9F%A7%A0%20Live%20Demo-Hugging%20Face%20Space-FFD21E?style=flat-square" alt="Interactive Hugging Face Demo" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Core%20Dependencies-Zero%20(stdlib)-2ea44f?style=flat-square" alt="Zero Core Dependencies" />
  <img src="https://img.shields.io/badge/Persistence-SQLite%20Bitemporal-003B57?style=flat-square" alt="SQLite Bitemporal" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" /></a>
</p>

[Install](#install) · [Quickstart](#quickstart) · [Status](#status) · [Docs](#documentation) · [Live demo](https://huggingface.co/spaces/Granis87/MnemoCore-Demo)

## What it is

MnemoCore gives an AI agent durable memory in a single SQLite file. There is no Docker, Redis or vector database, and the core engine has no runtime pip dependencies.

- **Exact-scope memory.** Every record belongs to one `MemoryScope` (tenant, user, agent, project, session). Scoping fails closed.
- **Bitemporal history.** Updates supersede instead of overwrite, so you can ask what was true at a time and what was known at a time.
- **Hybrid retrieval without an LLM — boosted by your running agent (v7.0).** SQLite FTS5 BM25 plus 256-bit binary vectors, with optional agent-supplied search `queries` and write-time `keywords` fused locally via RRF (LongMemEval-S session R@1 `88.6%` / `90.4%` with reformulations; zero-word-overlap R@5 `0% → 95.8%`, **retrieval-only, not QA accuracy**). Local ONNX embeddings are an optional extra.
- **Auditable.** Hash-chained audit journal, content commitments, physical `erase()`, provenance tracking with quarantine, and portable hash-verified bundles.
- **Three ways in.** A Python API, the `mnemocore-v3` CLI, and a stdio MCP server (`mnemocore-mcp`, read-only tools by default). An optional FastAPI app is available. "Read-only" gates the *tool surface*: the store file is still opened for reading, so point `--db` at an existing database if you need a read-only mount.

The full inventory, split into stable and experimental features, is in [docs/FEATURES.md](docs/FEATURES.md).

## Who it is for

Developers building coding agents, assistants and agent frameworks who want memory that is local, inspectable and deletable, and who work with one process family and one machine at a time (Claude Code, Cursor and Codex through MCP, or your own agent through Python).

It is not a hosted service, not a multi-node store and not a general vector database.

## Install

```bash
pip install mnemocore
uvx --from mnemocore mnemocore-mcp   # stdio MCP server (read-only by default; Claude Code, Codex, Cursor, Gemini)
```

Optional extras: `mnemocore[semantic]` (local ONNX embeddings), `mnemocore[server]` (FastAPI and Uvicorn), `mnemocore[mcp]` (official MCP SDK), `mnemocore[all]` (server and mcp), `mnemocore[dev]` (tests and tooling). From a source checkout use `pip install -e ".[dev]"`.

## Quickstart

```python
from mnemocore import MemoryScope, SyncAgentMemory

with SyncAgentMemory.open("demo.db", scope=MemoryScope(user_id="dev", agent_id="demo")) as mem:
    mem.remember("Primary database runs PostgreSQL 16 on port 5432.")
    hits = mem.recall("PostgreSQL port")
    print(hits[0].memory.content)
```

Provenance, quarantine and prompt-cache-stable context:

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

Use it from an MCP client (read-only unless you pass `--allow-write`):

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "mnemocore-mcp",
      "args": ["--db", "./memory.db", "--tenant", "local", "--user", "default", "--agent", "default"]
    }
  }
}
```

Or from the shell: `mnemocore-v3 --db ./memory.db remember "Use WAL mode for SQLite."` and `mnemocore-v3 --db ./memory.db recall "SQLite journal mode"`. `mnemocore-v3` and `mnemocore-mcp` share the same scope defaults, so both operate on the same memories. See [docs/CLI.md](docs/CLI.md) and [integrations/README.md](integrations/README.md).

## Status

MnemoCore is a beta (see [docs/BETA_POLICY.md](docs/BETA_POLICY.md)): no production-readiness claim, no compatibility guarantee between beta releases, and you should keep backups.

- **Released version:** 7.0.2 on PyPI. What comes next (end-to-end QA benchmarks, a Linux baseline, smaller source files): [docs/ROADMAP.md](docs/ROADMAP.md).
- **Stable surface:** the 117 names exported from `mnemocore`, the CLI, the MCP server and the REST layer.
- **Experimental:** everything in `mnemocore.experimental` (36 names: dreamer model execution, ground-truth sleep, conformal risk control, contradiction detection, utility readers and verifier receipts, the deterministic retriever, tier and graph projections). These are implemented and tested but no shipped surface calls them. They are not covered by semantic versioning. The 17 of them that used to be in the top-level `mnemocore` namespace still import from there for one release and emit a `DeprecationWarning`; import everything from `mnemocore.experimental`. Details: [docs/FEATURES.md](docs/FEATURES.md).
- **Tests:** 1,462 offline tests (1,461 pass and one POSIX-only mode-bits test skips on Windows; the Hypothesis property tests are part of the count), collected with the command in [docs/TEST_LANES.md](docs/TEST_LANES.md). No external service or API key is needed.
- **Benchmarks:** the retrieval and consequence benchmarks in `benchmarks/` are deterministic synthetic tests on small generated corpora (66 records for retrieval). They check behavior (scope isolation, bitemporal updates, abstention, packing) and are not real-world accuracy numbers. Offline **retrieval-only** replays on LongMemEval-S and a zero-overlap paraphrase set are quoted in [CHANGELOG.md](CHANGELOG.md); they measure whether the right memory is found, not answer accuracy. **No end-to-end QA (LLM-judged) numbers exist yet.** The harnesses (`benchmarks/longmemeval_eval.py`, `benchmarks/locomo_eval.py`) are verified offline only, and their prompts must be checked against the official repositories before any number is published. Latency figures live in one place: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
- **Known gaps:**
  - Core recall needs a SQLite build with FTS5.
  - Tokenization is generic. FTS5 `unicode61` folds diacritics, so `å`, `ä` and `ö` match `a` and `o`, and there is no Swedish or Norwegian stopword list or stemming yet.
  - The dreamer is plan-only from the CLI. Model execution is experimental.

Deterministic retrieval benchmark (synthetic, quality only):

| Mode | Recall@1 | Recall@5 | MRR | Scope isolation | Abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% |
| `hybrid` | 100.0% | 100.0% | 1.000 | 100.0% | 75.0% |
| `hybrid_fts5` | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% |

Reproduce with `PYTHONPATH=src python benchmarks/retrieval_eval.py`. Scores near 100% on a corpus this small and this clean say little about messy real data.

## Documentation

- [Quickstart](docs/AGENT_MEMORY_QUICKSTART.md) · [Features](docs/FEATURES.md) · [Architecture](docs/ARCHITECTURE.md) · [Hybrid runtime](docs/V3_HYBRID_RUNTIME.md)
- [API reference](docs/API.md) · [CLI reference](docs/CLI.md) · [Configuration](docs/CONFIGURATION.md) · [Deployment](docs/DEPLOYMENT.md)
- [Forgetting and erasure](docs/FORGETTING.md) · [Event ledger and audit journal](docs/EVENTS.md) · [Glossary](docs/GLOSSARY.md)
- [Performance and benchmarks](docs/PERFORMANCE.md) · [Benchmark suite](benchmarks/README.md) · [Test lanes and CI](docs/TEST_LANES.md)
- [Bounded dreamer](docs/DREAM.md) · [Guided onboarding](docs/ONBOARDING.md)
- [Integrations](integrations/README.md) and [framework adapters](docs/AGENT_MEMORY_INTEGRATIONS.md). Live adapters ship in `src/mnemocore/integrations/` and `mnemocore.mcp`; the top-level `integrations/` directory holds client templates only.
- Optional REST API: `pip install "mnemocore[server]"`, then `mnemocore.api.create_v3_app(sqlite_path, scope_authorizer=...)`.
- Registry manifests: [server.json](server.json) (official MCP Registry, `io.github.robinalg87/mnemocore-mcp`), [smithery.yaml](smithery.yaml), [glama.json](glama.json)
- [Roadmap](docs/ROADMAP.md) · [Status snapshot](docs/status/2026-12-15-v6.2.0-status.md) · [Changelog](CHANGELOG.md) · [Archived pre-v3 notes](docs/archive/README.md)
- [Full-system review, 2026-12-15](docs/reviews/2026-12-15-full-system-review.md): what was audited, every finding with its evidence, what was fixed and what was deliberately left as documented behaviour — 40 findings in pass 1 (§1-§12) plus 20 in the follow-up pass over the fixed state (§13)
- [Security policy](SECURITY.md) · [Beta policy](docs/BETA_POLICY.md) · [Contributing](CONTRIBUTING.md)

## Related Tools

- **[agent-evidence](https://github.com/RobinALG87/agent-evidence)** — Deterministic, zero-dependency trace verification, claim grounding, and fail-closed release gate for AI agents (CLI, Python, MCP, GitHub Action, in-toto DSSE). Pairs naturally with MnemoCore for end-to-end auditable agent workflows.

## License

MIT, see [LICENSE](LICENSE).

<!-- mcp-name: io.github.RobinALG87/mnemocore-mcp -->
