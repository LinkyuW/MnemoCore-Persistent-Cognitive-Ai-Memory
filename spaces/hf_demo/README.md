---
title: MnemoCore Interactive Demo
emoji: 🧠
colorFrom: indigo
colorTo: cyan
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
short_description: Interactive demo of MnemoCore v6.1 zero-dep SQLite AI agent memory
---

# MnemoCore Interactive Demo

Live interactive sandbox for **[MnemoCore v6.1](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)** — a local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.

```bash
pip install mnemocore
```

- **GitHub:** [RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)
- **PyPI:** [pypi.org/project/mnemocore](https://pypi.org/project/mnemocore/)
- **Zero core dependencies:** Pure Python 3.10+ standard library + SQLite FTS5. No Docker, no external vector DB, no daemon.

Each browser session runs against its own ephemeral SQLite database inside a temporary directory and lets you explore:

1. **Remember, Supersede & Hybrid Recall (~4 ms):** FTS5 BM25 + cached 256-bit BinaryHDV retrieval with channel-specific abstention and kind-aware decay.
2. **Prompt-Cache-Stable Context Compiler:** Append-only prefix stability (`100%` preserved ratio across turns) with `<25 KiB / 200-line` pinned blocks and `CACHE_BREAKPOINT_MARKER`.
3. **OWASP ASI06 Provenance Taint, Quarantine & Cryptographic GDPR Erase:** Monotonic taint propagation, transitive blast-radius tracing, and raw-byte physical erasure preserving hash-chain integrity.
4. **Zero-Daemon Stdio MCP Config:** Copy-paste read-only-by-default configs for Claude Code and OpenAI Codex.
