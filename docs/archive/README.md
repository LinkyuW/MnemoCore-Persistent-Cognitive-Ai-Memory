# Archived Pre-v3 HAIM Design Documents

The documents in this directory are **historical design notes and specifications from MnemoCore's pre-v3 HAIM architecture** (tiered Qdrant/Redis storage, dream daemon, and legacy cognitive services).

They are retained strictly for historical reference and are **superseded by MnemoCore v6.0.0**, which is a local-first, zero-dependency, bitemporal SQLite memory engine (`dependencies = []`).

## Archived Files

- [AGI_MEMORY_BLUEPRINT.md](AGI_MEMORY_BLUEPRINT.md) — Early multi-tier cognitive architecture blueprint
- [EMBEDDING_REGISTRY.md](EMBEDDING_REGISTRY.md) — Legacy embedding provider registry notes
- [IMPLEMENTATION_PROGRESS.md](IMPLEMENTATION_PROGRESS.md) — Pre-v3 phase tracking log
- [LLM_INTEGRATION.md](LLM_INTEGRATION.md) — Legacy HAIM LLM client wrapper notes
- [MCP_IMPLEMENTATION_PLAN.md](MCP_IMPLEMENTATION_PLAN.md) — Early MCP prototype plan (superseded by `mnemocore-mcp` stdio server)
- [PATTERN_LEARNER_SPEC.md](PATTERN_LEARNER_SPEC.md) — Legacy pattern learner specification
- [RECONSTRUCTIVE_MEMORY.md](RECONSTRUCTIVE_MEMORY.md) — Legacy reconstructive recall design notes
- [SELF_IMPROVEMENT_DEEP_DIVE.md](SELF_IMPROVEMENT_DEEP_DIVE.md) — Legacy self-improvement worker notes (superseded by counterfactual `UtilityLedger` + `run_sleep_cycle()`)
- [SUBCONSCIOUS_AI.md](SUBCONSCIOUS_AI.md) — Legacy background dream daemon notes
- [RELEASE_NOTES_3.0.0.md](RELEASE_NOTES_3.0.0.md) — v3.0.0 release notes (superseded by `CHANGELOG.md`)

## Current v6.0.0 Documentation

- [Quickstart](../AGENT_MEMORY_QUICKSTART.md)
- [Architecture](../ARCHITECTURE.md)
- [Hybrid Runtime](../V3_HYBRID_RUNTIME.md)
- [API Reference](../API.md)
- [CLI Reference](../CLI.md)
- [Deployment Guide](../DEPLOYMENT.md)
- [Roadmap](../ROADMAP.md)
