# MnemoCore Roadmap

**Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents**

Version: 6.2.0 · License: MIT · **This file is the single canonical roadmap.**

---

## Vision

MnemoCore provides durable, exact-scope, auditable memory for AI agents in a
single local SQLite database — zero runtime pip dependencies, zero external
servers required for the core engine, and mathematically grounded hybrid
retrieval, abstention, and graph reasoning.

---

## Current Status (`v6.2.0`)

Evidence: the full suite (`tests/agent_memory`, `tests/hybrid`, `tests/integrations`,
`tests/api`, `tests/deployment`, `benchmarks/test_agent_memory_baseline.py`,
`tests/test_version_contract.py`) passes on Python 3.10–3.12 in CI, `mypy` and
`ruff` are clean, the deterministic retrieval and consequence benchmarks are
reproducible offline, and the packaging smoke (wheel + sdist, clean venv,
entry points, `py.typed`) is green.

See [`docs/status/2026-12-15-v6.2.0-status.md`](status/2026-12-15-v6.2.0-status.md)
for the current status snapshot and [`CHANGELOG.md`](../CHANGELOG.md) for the
v6.2.0 per-release record.

| Component | Status |
| --- | --- |
| Zero-Dep Bitemporal `AgentMemory` / `SyncAgentMemory` | ✅ Stable |
| Exact-Scope `MemoryScope` Isolation & Physical `erase()` | ✅ Stable |
| Hybrid FTS5/BM25 + 256-bit `BinaryHDV` (`convex` / `rrf`) | ✅ Stable |
| `ScopedHDVCache` Bounded Per-Scope LRU Cache (v3.1) | ✅ Stable |
| Order-Invariant Submodular `pack_context` + IDF Weights (v3.2) | ✅ Stable |
| Conformal Risk Control `calibrate_conformal_threshold` (v3.3) | ✅ Stable |
| Bitemporal Personalized PageRank `bitemporal_ppr` (v3.4) | ✅ Stable |
| Zero-Daemon Stdio MCP (`mnemocore-mcp`) & CLI (`mnemocore-v3`) | ✅ Stable |
| Hardened `AdmissionFilter` (NFKC + Entropy + Secret Patterns + coding-agent false-positive fixes) | ✅ Stable |
| Prompt-Cache-Stable Context Compiler + Pinned Blocks (v6.0.0) | ✅ Stable |
| OWASP ASI06 Provenance & Quarantine Forensics (v6.0.0) | ✅ Stable |
| Portable Hash-Verified Bundles `mnemocore.portable/1` (v6.0.0) | ✅ Stable |
| Counterfactual Utility Ledger & `run_sleep_cycle()` (v6.0.0) | ✅ Stable |
| Kind-Aware Decay `DecayConfig.kind_aware()` (v6.0.0) | ✅ Stable |
| Bit-Parallel `BinaryHDV` + 2-Stage FTS5 Scaling + pluggable `SemanticEmbedder` (v6.1.0) | ✅ Stable |
| Zero-LLM Associative Graph (`infer_associative_edges`, corpus-scaled hub cap) | ✅ Stable |
| Intent-Aware Hybrid Runtime, Warm FTS5/PPR & SQLite Pooling (v6.2.0) | ✅ Stable |
| 1-Bit Binary Semantic Quantization & Incremental Graph Sidecar (v6.2.0) | ✅ Stable |
| Zero-LLM Write-Time Contradiction Detection (v6.2.0) | ✅ Stable |
| Guided Onboarding (`mnemocore.onboarding`, CLI `onboard`) (v6.2.0) | ✅ Stable |
| Bounded Memory Dreamer (`hybrid/dream.py`, opt-in OFF by default) (v6.2.0) | ✅ Stable |
| Consistent-Snapshot `verify_commitments()` & Erasure Cascade (v6.2.0) | ✅ Stable |
| Optional FastAPI v3 REST API (`create_v3_app`, lifespan-initialised) | ✅ Stable |
| Packaging Smoke CI (wheel+sdist, clean venv, entry points, py.typed) | ✅ Active |
| Public MIT Distribution (GitHub & PyPI) | ✅ Active |

---

## Completed Architecture Milestones

### v3.0 Core Engine ✅
- Pure-stdlib bitemporal SQLite store (`[valid_from, valid_to)` and `known_at`)
- Append-only supersession history (`supersede()`, `history()`, `explain()`, `rebuild()`)
- Fail-closed `MemoryScope` isolation and `physically_erase()` with verification receipts

### v3.1–v3.4 Mathematical & Retrieval Upgrades ✅
- **v3.1 (`ScopedHDVCache` & Channel-Specific Abstention)**: Bounded per-scope LRU HDV vector cache with `sync_with()` stale-entry pruning and decoupled HDV vs lexical coverage abstention gates
- **v3.2 (True Submodular Context Packing)**: Order-invariant monotone submodular coverage utility (`F(S) = sum r_i + lambda * sum w_t * sqrt(c_t(S))`), IDF + query-boosted term weights, and greedy `cost**alpha` packing with best-singleton fallback
- **v3.3 (Conformal Risk Control)**: Distribution-free threshold calibration (`calibrate_conformal_threshold`) with finite-sample upper bound guarantees and automatic `abstain_all` small-sample safety
- **v3.4 (Bitemporal Personalized PageRank)**: Multi-hop associative discovery (`bitemporal_ppr`) over time-sliced `[valid_from, valid_to)` / `known_at` relation graphs while excluding `supersedes` and `contradicts` edges

### v5.0.0 Contract, Security & Packaging Hardening ✅
- Public async/sync/session `erase()` returning `ErasureReceipt` v2 SHA-256 digests and counts
- Thread-safe `SyncAgentMemory`, POSIX `0600` database/lock file permissions, and typed `StorageError` / `MemoryConflictError` / `ValidationError` contracts
- NFKC + zero-width stripping + Shannon entropy secret detection in `AdmissionFilter`
- Trust-tagged MCP outputs (`untrusted-stored-content`), opt-in `--admission`, protocol version negotiation, and zero-dependency `pyproject.toml` wheel builds
- Legacy v2 HAIM stack (REST engine, Redis/Qdrant sidecars) removed; zero-dep core only

### v6.0.0 Memory-Engine Features ✅
- Prompt-cache-stable context compiler: pinned named blocks (CAS `expected_version`, `read_only` directives, `owner_agent_id` single-writer locks) + append-only observation log with `CACHE_BREAKPOINT_MARKER` and a `pack_context()` tail
- OWASP ASI06 provenance anti-laundering: monotonic taint via `remember_derived()`, caveat preservation, reversible `quarantine()`/`restore()`, `trace_downstream()` blast-radius inspection
- Provable forgetting: content-free SHA-256 hash chain (`verify_chain()`), self-hashing `StoreManifest`, 256-bit salted commitments, physical `erase()`
- Portable bundles (`mnemocore.portable/1`): `export_bundle` / `verify_bundle` / `import_bundle` with atomic `AdmissionFilter` scanning
- Counterfactual utility ledger (Beta posteriors, zero online ranking weight) and deterministic `run_sleep_cycle()` ground-truth sleep with per-model `hidden_for` filtering
- Kind-aware decay half-lives and single-writer memory blocks

### v6.1.0 Performance, Scale & Security Hardening ✅
- Bit-parallel `BinaryHDV.encode()` (~31x faster) with a bounded exact-scope LRU cache
- 2-stage FTS5 candidate prefiltering above 1,000 records (~16x cold / ~6x warm at 10k)
- Pluggable `SemanticEmbedder` / `ScopedEmbeddingCache` / `FastEmbedAdapter` (`mnemocore[semantic]`)
- Corpus-scaled associative-graph hub cap so graph edges survive multi-thousand-record corpora
- v3 REST API initialises/migrates its SQLite schema once at app lifespan instead of on every request
- Security hardening pass (P0-1..P0-11, P1-2): API error mapping, admission/id validation, session hardening, unicode-safe untrusted escaping
- Packaging smoke CI job: wheel+sdist build, clean-venv install, entry-point `--version`, `py.typed` presence

### v6.2.0 Intent Planning, Sidecars, Guided Onboarding & Bounded Dreamer ✅
- Intent-aware retrieval planning (`plan_retrieval`), warm FTS5/PPR runtime caching, and SQLite connection pooling with WAL tuning
- 1-bit binary semantic quantization screening with persisted float32 + bitmask embeddings and incremental SQLite graph sidecar (`<db>.hybrid.db`) with GDPR erasure scrubbing
- Zero-LLM write-time contradiction detection (`detect_contradictions` / `find_contradictions` with optional `auto_supersede`)
- Guided onboarding (`mnemocore.onboarding`, `mnemocore-v3 onboard`): dry-run-first, secret-scanned setup creating pinned core blocks and seed facts
- Bounded Memory Dreamer (`hybrid/dream.py`, `hybrid/dream_providers.py`, `mnemocore-v3 dream`): opt-in (off unless `MNEMOCORE_DREAM` is set to `1`) deterministic planner, hard call/token/USD budget ceilings, zero-dependency HTTP proposers, and `gate=` hook for `run_sleep_cycle()`
- Consistent-snapshot `verify_commitments()`, downstream `derived_from` erasure cascade, supersession trust reset, unsigned bundle protections, and MCP outcome model enforcement

---

## Planned Roadmap (v6.3+ / v7)

All future additions preserve the **zero-dependency stdlib core**
(`dependencies = []`); heavier accelerators or neural components remain strictly
opt-in extras.

### Near-term directions

- **Dreamer wiring**: connect the `gate=` hook to the deterministic `run_sleep_cycle()` judge in a shipped entry point and expose dream tools over MCP (see [`specs/2026-12-14-bounded-dreamer.md`](specs/2026-12-14-bounded-dreamer.md) §5). Today the CLI `dream` command is plan-only.
- **Adapter ecosystem**: additional lightweight framework adapters built strictly on top of `AgentMemory` and `HybridMemoryRuntime`
- **Multi-agent conformal calibration**: online calibration-drift diagnostics and benchmark suites across larger multilingual corpora
- **Optional HTTP deployment tooling**: expanded `ScopeAuthorizer` reference implementations for production REST deployments

### v6.x — Optional Semantic & Scale Extras

- ~~Optional semantic embeddings & quantized index extra~~: shipped (`SemanticEmbedder` and `mnemocore[semantic]` in v6.1.0, 1-bit quantization sidecar in v6.2.0). Remaining: RaBitQ-style quantization for corpora above 10k records.
- **Optional vectorized / accelerated HDV encoding**: optional NumPy/C-accelerated `BinaryHDV.encode` backend behind the existing pure-stdlib interface to eliminate cold-start encoding cost on large rebuilds while remaining bit-identical to the stdlib encoder.
- **Persistent reviewed-proposal queue with scoped erasure**: durable storage and human-approval workflow for proposals submitted via `--memory-review assisted`, bound to exact `MemoryScope`, revision-checked on apply, and fully covered by `erase()` and `audit_journal`.

### v7.0 — Multi-Store Federation & Advanced Evaluation

- **External audit anchoring helpers**: standardized hooks for publishing periodic `StoreManifest` / `audit_journal` head hashes to external append-only logs or transparency anchors.
- **Expanded multi-session evaluation harness**: larger synthetic and community-contributed multi-hop, temporal-shift, and taint-containment benchmarks runnable offline with zero API cost.
- **Typed framework adapters**: LangGraph and CrewAI adapters already exist in `src/mnemocore/integrations/`; remaining work is PydanticAI and coding-agent ecosystems built directly on `SyncAgentMemory` / `AgentMemory` and `mnemocore-mcp`.

---

## Contributing & Distribution

MnemoCore is open source under the **MIT License**.

- **GitHub:** https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
- **Install from PyPI:** `pip install "mnemocore>=6.2.0"`
- **Install from Source:** `pip install -e .`
- **Issues & PRs:** welcome via GitHub Issues and Pull Requests

---

*For historical pre-v3 HAIM design notes, see [docs/archive/README.md](archive/README.md).*
