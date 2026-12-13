# MnemoCore Roadmap

**Local-First, Zero-Dependency, Bitemporal SQLite Memory Engine for AI Agents**

Version: 5.0.0 | License: MIT

---

## Vision

MnemoCore provides durable, exact-scope, auditable memory for AI agents in a single local SQLite database — zero runtime pip dependencies, zero external servers required for the core engine, and mathematically grounded hybrid retrieval, abstention, and graph reasoning.

---

## Current Status (`v5.0.0`)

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
| Hardened `AdmissionFilter` (NFKC + Entropy + Secret Patterns) | ✅ Stable |
| Optional FastAPI v3 REST API (`create_v3_app`) | ✅ Stable |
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

---

## Planned Directions

- **Adapter Ecosystem**: Additional lightweight framework adapters built strictly on top of `AgentMemory` and `HybridMemoryRuntime`
- **Multi-Agent Conformal Calibration**: Online calibration drift diagnostics and benchmark suites across larger multilingual corpora
- **Optional HTTP Deployment Tooling**: Expanded `ScopeAuthorizer` reference implementations for production REST deployments

---

## Contributing & Distribution

MnemoCore is open source under the **MIT License**.

- **GitHub:** https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
- **Install from PyPI:** `pip install "mnemocore>=5.0.0"`
- **Install from Source:** `pip install -e .`
- **Issues & PRs:** Welcome via GitHub Issues and Pull Requests
