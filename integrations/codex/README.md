# OpenAI Codex — Project-Scoped Assisted Memory Review

This guide configures an **opt-in, explicit, proposal-only** memory review subagent for OpenAI Codex inside a single project repository using `mnemocore-mcp --memory-review assisted`.

## Host Tool Inheritance & Isolation Warning

Per [Codex subagents documentation](https://developers.openai.com/codex/subagents/), a `.codex/agents/<name>.toml` file defines role metadata and `developer_instructions`, **not** an isolated MCP firewall. A Codex subagent may inherit MCP servers and built-in shell/edit tools from its parent session.

To keep assisted memory review strictly bounded:

1. **Use a dedicated review-only parent config** (`.codex/config.toml`) when running reviews so only `[mcp_servers.mnemocore_review]` is enabled (without `--allow-write` and without `--allow-export`).
2. **Keep `mnemocore-mcp` defaults intact**: `--memory-review` defaults to `off`, meaning zero review tools exist unless explicitly enabled.
3. **If host tool isolation cannot be guaranteed** in a shared coding session, inspect a prefiltered batch in an isolated session rather than attaching general write tools alongside `mnemocore_review`.

## Host Credentials and Token Usage

- Assisted review runs inside your host Codex session using **your existing host credentials and token budget**.
- MnemoCore itself performs zero LLM or network calls.

## Enable (Project-Scoped Only)

1. Copy [`memory-reviewer.toml`](memory-reviewer.toml) into your repository at:

   ```text
   .codex/agents/memory-reviewer.toml
   ```

2. Populate `.mnemocore/review-approved-ids.txt` out-of-band with the memory IDs approved for review (newline-delimited or JSON array; without `--review-approved-file` or `--review-approved-ids`, zero notes are eligible because ordinary note metadata cannot self-approve), and add the dedicated read-only review server to your project `.codex/config.toml` (without `--allow-write` or `--allow-export`):

   ```toml
   [mcp_servers.mnemocore_review]
   command = "mnemocore-mcp"
   args = [
     "--db", ".mnemocore/memory.db",
     "--tenant", "local",
     "--user", "developer",
     "--agent", "memory-reviewer",
     "--workspace", "my-repo",
     "--memory-review", "assisted",
     "--review-approved-file", ".mnemocore/review-approved-ids.txt",
   ]
   ```

3. Explicitly ask Codex to spawn the reviewer on demand (keep automatic delegation disabled):

   ```text
   Spawn memory-reviewer to run a proposal-only review of approved project memory notes using mnemocore_review.
   ```

## When Host Delegation Is Unavailable

- **No silent provider fallback:** MnemoCore never falls back to external LLM APIs or background network calls when subagent delegation is unavailable or disabled.
- Report delegation as unavailable clearly to the user and fall back to manual inspection via `mnemocore-v3 --db <path> --workspace <project> stats` / `recall`, or an explicit local `memory_review_next` batch review in your active session.

## Disable

1. Set `--memory-review off` (or remove the `[mcp_servers.mnemocore_review]` block from `.codex/config.toml`).
2. Optionally remove `.codex/agents/memory-reviewer.toml`.
3. Start a new Codex session so the review MCP endpoint is no longer loaded.
