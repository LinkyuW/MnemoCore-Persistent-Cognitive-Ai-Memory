# MnemoCore Roadmap

**Local-First, Zero-Dependency, Bitemporal SQLite Memory Engine for AI Agents**

Version: 6.1.0 | License: MIT

---

## Vision

MnemoCore provides durable, exact-scope, auditable memory for AI agents in a single local SQLite database — zero runtime pip dependencies, zero external servers required for the core engine, and mathematically grounded hybrid retrieval, abstention, and graph reasoning.

---

## Current Status (`v6.1.0`)

Evidence: 790 tests passing / 1 skipped on the standard suite
(`tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment
benchmarks/test_agent_memory_baseline.py tests/test_version_contract.py`), clean
`mypy` / `ruff`, deterministic retrieval + consequence benchmarks, and a clean
wheel/sdist packaging smoke in CI — see
[docs/status/2026-12-14-v6.1.0-status.md](docs/status/2026-12-14-v6.1.0-status.md).
The live remediation backlog (P3/P4 review items) is tracked in
[docs/reviews/2026-12-14-v6.0.0-remediation-tasklist.md](docs/reviews/2026-12-14-v6.0.0-remediation-tasklist.md).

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

---

## Planned Directions

- **Adapter Ecosystem**: Additional lightweight framework adapters built strictly on top of `AgentMemory` and `HybridMemoryRuntime`
- **Multi-Agent Conformal Calibration**: Online calibration drift diagnostics and benchmark suites across larger multilingual corpora
- **Optional HTTP Deployment Tooling**: Expanded `ScopeAuthorizer` reference implementations for production REST deployments

---

## Contributing & Distribution

MnemoCore is open source under the **MIT License**.

- **GitHub:** https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
- **Install from PyPI:** `pip install "mnemocore>=6.1.0"`
- **Install from Source:** `pip install -e .`
- **Issues & PRs:** Welcome via GitHub Issues and Pull Requests
