# Claude Code — Project-Scoped Assisted Memory Review

This guide configures an **opt-in, explicit, proposal-only** memory review subagent inside a single project repository using `mnemocore-mcp --memory-review assisted`.

> **Config note:** [`integrations/claude_code/mcp_config.json`](mcp_config.json) is the standard read-only `mnemocore-mcp` config. For assisted review, add [`mcp.review.example.json`](mcp.review.example.json) as a separate server entry. Do **not** use global `~/.claude/` hooks for assisted memory review.

## What Assisted Review Does

- Runs **only when you explicitly ask** Claude Code to invoke `@memory-reviewer`.
- Exposes **only three review tools** on a dedicated `mnemocore_review` stdio MCP connection:
  - `memory_maintenance_status`
  - `memory_review_next`
  - `memory_review_submit`
- Inspects **only explicitly out-of-band approved project notes** (`--review-approved-file` or `--review-approved-ids`) inside the configured `--tenant`, `--user`, `--agent`, and `--workspace` scope. Ordinary note writes cannot self-approve via metadata.
- Returns **evidence-backed suggestions only** (`possible_conflict`, `stale_note`, `duplicate_note`, `clarification_needed`). Source memories, utility counters, and retirement state are never modified automatically.

## Host Credentials, Token Usage, and Isolation

- Assisted review runs inside your host Claude Code session using **your existing host credentials and token budget**. MnemoCore itself makes zero LLM or network calls.
- Keep `mcp.review.example.json` free of `--allow-write` and `--allow-export` so the review MCP server cannot expose general write or export tools.
- Verify Claude Code subagent tool isolation in your environment (see [Claude Code subagents documentation](https://code.claude.com/docs/en/sub-agents)); do not expose general memory-writing MCP servers inside a review-only workflow unless you intentionally allow parent access.

## Enable (Project-Scoped Only)

1. Ensure `mnemocore-mcp` is installed in your project environment (or invoke `python -m mnemocore.mcp.v3_stdio` with `PYTHONPATH=src`).
2. Copy [`memory-reviewer.md`](memory-reviewer.md) into your repository at:

   ```text
   .claude/agents/memory-reviewer.md
   ```

3. Merge [`mcp.review.example.json`](mcp.review.example.json) into your **project-root `.mcp.json`**, populate `.mnemocore/review-approved-ids.txt` out-of-band with the memory IDs approved for review (newline-delimited or JSON array; omit it to default to zero approved notes), and adjust `--db`, `--tenant`, `--user`, and `--workspace` to match the repository's scope:

   ```json
   {
     "mcpServers": {
       "mnemocore_review": {
         "command": "mnemocore-mcp",
         "args": [
           "--db", ".mnemocore/memory.db",
           "--tenant", "local",
           "--user", "developer",
           "--agent", "memory-reviewer",
           "--workspace", "my-repo",
           "--memory-review", "assisted",
           "--review-approved-file", ".mnemocore/review-approved-ids.txt"
         ]
       }
     }
   }
   ```

4. Explicitly invoke a review in Claude Code when desired:

   ```text
   Use the @memory-reviewer subagent to review approved project memory notes and summarize any suggested cleanups.
   ```

## When Host Delegation Is Unavailable

- **No silent provider fallback:** MnemoCore never falls back to external LLM APIs or background network calls when subagent delegation is unavailable or disabled.
- Report delegation as unavailable clearly to the user and fall back to manual inspection via `mnemocore-v3 --db <path> --workspace <project> stats` / `recall`, or an explicit local `memory_review_next` batch review in your active session.

## Disable

1. Set `--memory-review off` (or remove `--memory-review`) or delete the `mnemocore_review` entry from the project `.mcp.json`.
2. Optionally remove `.claude/agents/memory-reviewer.md`.
3. Restart Claude Code so MCP servers reload without the review tools.
