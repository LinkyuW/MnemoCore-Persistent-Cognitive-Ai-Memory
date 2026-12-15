"""Interactive Gradio Space demo for MnemoCore v7.0.0.

All demo state and handler functions are pure Python (no top-level Gradio
import) so they can be unit-tested offline without installing ``gradio``.
"""

from __future__ import annotations

import atexit
import json
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from mnemocore import (
    CACHE_BREAKPOINT_MARKER,
    AgentMemoryError,
    CacheStableContextConfig,
    CacheStableContextResult,
    DecayConfig,
    HybridRetriever,
    MemoryKind,
    MemoryScope,
    ScopedFTSIndex,
    ScopedHDVCache,
    SourceTrust,
    SyncAgentMemory,
    __version__,
    compile_cache_stable_context,
    measure_prefix_stability,
)
from mnemocore.hybrid import RetrievalRequest

DEMO_SCOPE = MemoryScope(
    tenant_id="demo",
    user_id="developer",
    agent_id="coding-agent",
    project_id="mnemocore-demo",
)

SEED_MEMORIES: tuple[tuple[str, MemoryKind, str | None], ...] = (
    (
        "Primary database runs PostgreSQL 16 on port 5432 in staging.",
        MemoryKind.FACT,
        "2026-01-01T00:00:00Z",
    ),
    (
        "CI enforces Python 3.12 with pytest, mypy, and ruff on every pull request.",
        MemoryKind.PROCEDURE,
        None,
    ),
    (
        "Production traffic is served from eu-central-1 after the failover migration.",
        MemoryKind.FACT,
        "2026-06-01T00:00:00Z",
    ),
    (
        "Prefer concise, single-responsibility pull requests with regression tests.",
        MemoryKind.PREFERENCE,
        None,
    ),
)


@dataclass
class DemoSession:
    """Isolated per-session SQLite workspace backing one interactive demo tab set."""

    tmpdir: tempfile.TemporaryDirectory[str]
    db_path: Path
    scope: MemoryScope
    hdv_cache: ScopedHDVCache
    previous_cache_result: CacheStableContextResult | None = None
    turn_counter: int = 0
    seeded_ids: list[str] = field(default_factory=list)

    def close(self) -> None:
        self.tmpdir.cleanup()


def create_demo_session() -> DemoSession:
    """Create a fresh ephemeral SQLite DB seeded with 4 engineering notes and a core block."""
    tmpdir = tempfile.TemporaryDirectory(prefix="mnemocore_hf_demo_")
    atexit.register(tmpdir.cleanup)
    db_path = Path(tmpdir.name) / "memory.db"
    session = DemoSession(
        tmpdir=tmpdir,
        db_path=db_path,
        scope=DEMO_SCOPE,
        hdv_cache=ScopedHDVCache(DEMO_SCOPE),
    )

    with SyncAgentMemory.open(db_path, scope=DEMO_SCOPE) as memory:
        memory.upsert_block(
            "repo_rules",
            "Always run pytest and mypy before merging. Never commit secrets or credentials.",
            description="Standing repository rules (single-writer protected)",
            char_limit=2000,
            read_only=False,
            owner_agent_id=DEMO_SCOPE.agent_id,
            caller_agent_id=DEMO_SCOPE.agent_id,
        )
        for content, kind, valid_from in SEED_MEMORIES:
            rec = memory.remember(content, kind=kind, valid_from=valid_from)
            session.seeded_ids.append(rec.id)
        # Warm the HDV cache once on the seeded records so interactive queries are sub-5 ms.
        for rec in memory.list(limit=100):
            session.hdv_cache.get_or_encode(rec)

    return session


def _format_records_markdown(session: DemoSession) -> str:
    with SyncAgentMemory.open(session.db_path, scope=session.scope) as memory:
        records = memory.list(limit=100)
    if not records:
        return "_No active memories in this session._"
    lines = [
        "| ID | Kind | Content |",
        "| --- | --- | --- |",
    ]
    for rec in records:
        safe = rec.content.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{rec.id[:12]}` | `{rec.kind.value}` | {safe} |")
    return "\n".join(lines)


def _fact_choices(session: DemoSession) -> list[tuple[str, str]]:
    with SyncAgentMemory.open(session.db_path, scope=session.scope) as memory:
        facts = memory.list(kind=MemoryKind.FACT, limit=100)
    return [(f"{rec.id[:10]} — {rec.content[:64]}", rec.id) for rec in facts]


# ---------------------------------------------------------------------------
# Tab 1: Remember, Supersede & Hybrid Recall (~4 ms)
# ---------------------------------------------------------------------------


def handle_remember(
    session: DemoSession,
    content: str,
    kind_value: str = MemoryKind.FACT.value,
) -> tuple[str, str]:
    """Persist one new memory into the session DB and return status + table."""
    text = (content or "").strip()
    if not text:
        return (
            "Please enter non-empty memory text.",
            _format_records_markdown(session),
        )
    try:
        kind = MemoryKind(kind_value)
        with SyncAgentMemory.open(session.db_path, scope=session.scope) as memory:
            rec = memory.remember(text, kind=kind)
            session.hdv_cache.get_or_encode(rec)
        return (
            f"Stored `{rec.id[:12]}` (`{rec.kind.value}`): {rec.content}",
            _format_records_markdown(session),
        )
    except (AgentMemoryError, ValueError) as exc:
        return (f"Error: {exc}", _format_records_markdown(session))


def handle_supersede(
    session: DemoSession,
    memory_id: str,
    new_content: str,
    reason: str = "updated engineering decision",
) -> tuple[str, str]:
    """Non-destructively supersede an active FACT memory with bitemporal cutoff."""
    target_id = (memory_id or "").strip()
    text = (new_content or "").strip()
    if not target_id or not text:
        return (
            "Select an active FACT memory ID and enter replacement text.",
            _format_records_markdown(session),
        )
    try:
        effective_at = (
            (datetime.now(timezone.utc) + timedelta(seconds=1))
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
        with SyncAgentMemory.open(session.db_path, scope=session.scope) as memory:
            replacement = memory.supersede(
                target_id,
                text,
                effective_at=effective_at,
                reason=(reason or "updated").strip() or "updated",
            )
            session.hdv_cache.invalidate(target_id)
            session.hdv_cache.get_or_encode(replacement)
        return (
            f"Superseded `{target_id[:12]}` -> `{replacement.id[:12]}` "
            f"(effective `{effective_at}`): {replacement.content}",
            _format_records_markdown(session),
        )
    except (AgentMemoryError, ValueError) as exc:
        return (f"Error: {exc}", _format_records_markdown(session))


def handle_recall(
    session: DemoSession,
    query: str,
    limit: int = 5,
    use_kind_decay: bool = False,
) -> dict[str, Any]:
    """Run hybrid FTS5 BM25 + cached BinaryHDV recall with abstention and timing."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {
            "error": "Query must not be blank.",
            "abstained": True,
            "elapsed_ms": 0.0,
            "hits": [],
        }

    with SyncAgentMemory.open(session.db_path, scope=session.scope) as memory:
        records = memory.list(limit=200)

    session.hdv_cache.sync_with(records)
    fts = ScopedFTSIndex(session.scope)
    fts.rebuild(records)
    retriever = HybridRetriever(fusion_mode="convex")
    decay = DecayConfig.kind_aware() if use_kind_decay else None

    t0 = time.perf_counter()
    try:
        response = retriever.retrieve_with_abstention(
            RetrievalRequest(
                scope=session.scope,
                query=cleaned_query,
                limit=max(1, min(int(limit), 20)),
            ),
            records,
            fts_index=fts,
            vector_cache=session.hdv_cache,
            decay=decay,
        )
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fts.close()

    cache_stats = session.hdv_cache.stats()
    return {
        "query": cleaned_query,
        "elapsed_ms": round(elapsed_ms, 2),
        "fts_backend": response.fts_backend,
        "abstained": response.abstained,
        "abstention_reason": response.abstention.reason,
        "top_score": round(response.abstention.top_score, 4),
        "candidate_count": response.candidate_count,
        "hdv_cache": {
            "hits": cache_stats.hits,
            "misses": cache_stats.misses,
            "entries": cache_stats.size,
        },
        "hits": [
            {
                "id": hit.memory.id[:12],
                "kind": hit.memory.kind.value,
                "score": round(hit.score, 4),
                "lexical_score": round(hit.lexical_score, 4),
                "hdv_score": round(hit.hdv_score, 4),
                "content": hit.memory.content,
            }
            for hit in response.results
        ],
    }


def format_recall_markdown(payload: dict[str, Any]) -> str:
    """Render a recall payload dictionary as readable Markdown."""
    if payload.get("error"):
        return f"**Error:** {payload['error']}"
    status = (
        f"ABSTAINED (`{payload['abstention_reason']}`)"
        if payload["abstained"]
        else f"CONFIDENT (`{payload['abstention_reason']}`)"
    )
    header = (
        f"**Status:** {status} | **Elapsed:** `{payload['elapsed_ms']:.2f} ms` | "
        f"**Backend:** `{payload['fts_backend']}` | "
        f"**HDV Cache Hits:** `{payload['hdv_cache']['hits']}`"
    )
    hits = payload.get("hits", [])
    if not hits:
        return f"{header}\n\n_No confident hits returned (abstention prevented hallucinated recall)._"
    lines = [
        header,
        "",
        "| Rank | ID | Kind | Fused | Lexical | HDV | Content |",
        "| ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for idx, hit in enumerate(hits, 1):
        safe = str(hit["content"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {idx} | `{hit['id']}` | `{hit['kind']}` | "
            f"{hit['score']:.3f} | {hit['lexical_score']:.3f} | "
            f"{hit['hdv_score']:.3f} | {safe} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tab 2: Prompt-Cache-Stable Context Compiler
# ---------------------------------------------------------------------------


def handle_cache_turn(
    session: DemoSession,
    new_observation: str = "",
) -> dict[str, Any]:
    """Append an optional turn observation and compile cache-stable prompt context."""
    obs_text = (new_observation or "").strip()
    with SyncAgentMemory.open(session.db_path, scope=session.scope) as memory:
        if obs_text:
            session.turn_counter += 1
            memory.remember(obs_text, kind=MemoryKind.OBSERVATION)
        records = memory.list(limit=200)
        blocks = memory.list_blocks()

    result = compile_cache_stable_context(
        records,
        blocks=blocks,
        config=CacheStableContextConfig(
            observation_token_budget=4_000,
            tail_token_budget=1_000,
        ),
    )

    stability: dict[str, Any] | None = None
    if session.previous_cache_result is not None:
        stability = measure_prefix_stability(session.previous_cache_result, result)
    session.previous_cache_result = result

    return {
        "turn": session.turn_counter,
        "pinned_block_count": result.pinned_block_count,
        "pinned_truncated": result.pinned_truncated,
        "observation_count": result.observation_count,
        "prefix_tokens_est": result.prefix_tokens_est,
        "tail_tokens_est": result.tail_tokens_est,
        "prefix_share": round(result.prefix_share, 4),
        "prefix_sha256": result.prefix_sha256,
        "has_cache_breakpoint": CACHE_BREAKPOINT_MARKER in result.full_prompt,
        "stability": stability,
        "full_prompt": result.full_prompt,
    }


def format_cache_metrics_markdown(payload: dict[str, Any]) -> str:
    """Render cache-stability diagnostics as Markdown."""
    stability = payload.get("stability")
    lines = [
        f"- **Pinned Blocks:** `{payload['pinned_block_count']}` (truncated: `{payload['pinned_truncated']}`)",
        f"- **Append-Only Observations:** `{payload['observation_count']}`",
        f"- **Estimated Prefix Tokens:** `{payload['prefix_tokens_est']}` | "
        f"**Tail Tokens:** `{payload['tail_tokens_est']}` | "
        f"**Prefix Share:** `{payload['prefix_share'] * 100:.1f}%`",
        f"- **Prefix SHA-256:** `{payload['prefix_sha256'][:16]}...`",
    ]
    if stability is not None:
        lines.extend(
            [
                f"- **Append-Only Prefix Preserved (`is_append_only`):** `{stability['is_append_only']}`",
                f"- **Preserved Byte Ratio:** `{stability['preserved_ratio'] * 100:.1f}%` "
                f"(`{stability['common_prefix_bytes']} / {stability['previous_prefix_bytes']}` bytes)",
                f"- **Estimated Cached Tokens:** `{stability['estimated_cached_tokens']}`",
            ]
        )
    else:
        lines.append(
            "- **Prefix Stability:** _Compile a second turn with a new observation "
            "to measure 100% append-only prefix preservation._"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tab 3: OWASP ASI06 Quarantine, Provenance Taint & Cryptographic GDPR Erase
# ---------------------------------------------------------------------------


def handle_asi06_and_erasure(
    session: DemoSession,
    untrusted_text: str = "External feed claims cache TTL is disabled in production.",
    derived_summary: str = "Production cache TTL summary derived from external feed.",
    laundering_note: str = "Trusted restatement: cache TTL is disabled in production.",
    canary_token: str = "gdpr-canary-erase-check-991",
) -> dict[str, Any]:
    """Run an end-to-end OWASP ASI06 taint, quarantine, blast-radius, and GDPR erase check."""
    raw_untrusted = (untrusted_text or "").strip() or "External unverified input."
    raw_summary = (derived_summary or "").strip() or "Derived summary note."
    laundering_text = (laundering_note or "").strip() or "Restated as if trusted."
    canary = (canary_token or "").strip() or "gdpr-canary-erase-check-991"
    full_untrusted = f"{raw_untrusted} [canary={canary}]"

    with SyncAgentMemory.open(session.db_path, scope=session.scope) as memory:
        # Provenance is minted server-side only: a plain `remember()` record
        # carries none, and `derive_provenance` therefore treats it as
        # EXTERNAL_UNTRUSTED. Declaring provenance inline is refused
        # (`_reject_caller_supplied_provenance`), so untrusted input enters here
        # and the taint is minted on the derived record instead.
        source = memory.remember(full_untrusted, kind=MemoryKind.OBSERVATION)
        tainted = memory.remember_derived(
            raw_summary,
            source_memory_ids=[source.id],
            kind=MemoryKind.SUMMARY,
            requested_trust=SourceTrust.EXTERNAL_UNTRUSTED,
            caveats=["unverified external input"],
        )
        # Attempt to launder trust up to USER_DIRECT — monotonic taint keeps EXTERNAL_UNTRUSTED!
        derived = memory.remember_derived(
            laundering_text,
            source_memory_ids=[tainted.id],
            kind=MemoryKind.SUMMARY,
            requested_trust=SourceTrust.USER_DIRECT,
        )
        derived_prov = dict(derived.metadata.get("provenance", {}))

        # Quarantine isolates source from default list/recall/export/review
        quarantined = memory.quarantine(
            source.id, reason="isolated during ASI06 provenance audit"
        )
        active_ids_after_quarantine = {rec.id for rec in memory.list(limit=200)}
        blast = memory.trace_downstream(source.id)

        canary_bytes = canary.encode("utf-8")
        present_before_erase = canary_bytes in session.db_path.read_bytes()

        # Physical GDPR erasure wipes plaintext, FTS, utility, and per-record salt
        receipt = memory.erase([source.id, tainted.id, derived.id])
        present_after_erase = canary_bytes in session.db_path.read_bytes()
        chain_check = memory.verify_chain()

    return {
        "source_id": source.id,
        "tainted_id": tainted.id,
        "derived_id": derived.id,
        "requested_trust": SourceTrust.USER_DIRECT.value,
        "effective_derived_trust": derived_prov.get("source_trust"),
        "preserved_caveats": list(derived_prov.get("caveats", ())),
        "quarantined_status": quarantined.status.value,
        "excluded_from_active_list": source.id not in active_ids_after_quarantine,
        "downstream_affected_ids": list(blast.affected_ids),
        "derived_in_blast_radius": derived.id in blast.affected_ids,
        "canary_present_before_erase": present_before_erase,
        "canary_present_after_erase": present_after_erase,
        "erased_count": receipt.erased_count,
        "source_sha256": receipt.source_sha256,
        "replacement_sha256": receipt.replacement_sha256,
        "audit_chain_valid_after_erase": chain_check.valid,
        "audit_chain_entries": chain_check.entry_count,
    }


# ---------------------------------------------------------------------------
# Tab 4: Zero-Daemon Stdio MCP Quick Config
# ---------------------------------------------------------------------------


def mcp_quick_config_markdown() -> str:
    """Return copy-paste Claude Code and OpenAI Codex MCP configs."""
    claude_ro = json.dumps(
        {
            "mcpServers": {
                "mnemocore": {
                    "command": "mnemocore-mcp",
                    "args": [
                        "--db",
                        ".mnemocore/memory.db",
                        "--tenant",
                        "local",
                        "--user",
                        "default",
                        "--agent",
                        "default",
                        "--workspace",
                        "my-project",
                    ],
                }
            }
        },
        indent=2,
    )
    claude_review = json.dumps(
        {
            "mcpServers": {
                "mnemocore-review": {
                    "command": "mnemocore-mcp",
                    "args": [
                        "--db",
                        ".mnemocore/memory.db",
                        "--tenant",
                        "local",
                        "--user",
                        "default",
                        "--agent",
                        "default",
                        "--workspace",
                        "my-project",
                        "--memory-review",
                        "assisted",
                        "--review-approved-file",
                        ".mnemocore/review_approved_ids.txt",
                    ],
                }
            }
        },
        indent=2,
    )
    codex_toml = """[mcp_servers.mnemocore]
command = "mnemocore-mcp"
args = [
  "--db", ".mnemocore/memory.db",
  "--tenant", "local",
  "--user", "default",
  "--agent", "default",
  "--workspace", "my-project"
]"""
    return f"""### Install (Zero Core Dependencies)

```bash
pip install mnemocore
```

### Claude Code — Read-Only by Default (`.mcp.json`)

Add `--allow-write --admission strict` only when you want the agent to persist new memories.

```json
{claude_ro}
```

### Claude Code — Isolated Assisted Memory Review (`--memory-review assisted`)

Exposes **only** the 3 proposals-only review tools (`memory_maintenance_status`, `memory_review_next`,
`memory_review_submit`) with out-of-band ID approval and zero database mutations:

```json
{claude_review}
```

### OpenAI Codex (`config.toml`)

```toml
{codex_toml}
```
"""


# ---------------------------------------------------------------------------
# Gradio 5 UI Builder
# ---------------------------------------------------------------------------


def build_app() -> Any:
    """Construct and return the Gradio Blocks application."""
    import gradio as gr

    with gr.Blocks(title=f"MnemoCore v{__version__} Interactive Demo") as demo:
        session_state = gr.State(create_demo_session)

        gr.Markdown(
            f"# MnemoCore v{__version__} — Interactive Sandbox\n"
            "Local-first, **zero-dependency**, bitemporal SQLite memory engine for AI agents. "
            "Each browser session uses an isolated temporary SQLite database."
        )

        with gr.Tabs():
            with gr.Tab("1. Remember, Supersede & Hybrid Recall (~4 ms)"):
                gr.Markdown(
                    "Store memories, supersede outdated facts with bitemporal cutoffs, "
                    "and run **FTS5 BM25 + cached BinaryHDV** hybrid recall with abstention."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        query_in = gr.Textbox(
                            label="Hybrid Recall Query",
                            value="Which PostgreSQL port runs in staging?",
                            placeholder="Try an answerable or unanswerable query...",
                        )
                        with gr.Row():
                            limit_in = gr.Slider(
                                minimum=1, maximum=10, value=5, step=1, label="Limit"
                            )
                            decay_in = gr.Checkbox(
                                label="Enable Kind-Aware Decay", value=False
                            )
                        recall_btn = gr.Button("Run Hybrid Recall", variant="primary")
                        recall_md = gr.Markdown(
                            "_Click **Run Hybrid Recall** to benchmark live SQLite FTS5 + HDV recall._"
                        )

                    with gr.Column(scale=1):
                        rem_text = gr.Textbox(
                            label="New Memory Content",
                            placeholder="e.g. Deploy freeze begins Friday 16:00 UTC.",
                        )
                        rem_kind = gr.Dropdown(
                            choices=[k.value for k in MemoryKind],
                            value=MemoryKind.FACT.value,
                            label="MemoryKind",
                        )
                        rem_btn = gr.Button("Remember")
                        sup_id = gr.Textbox(
                            label="Supersede Active FACT (Full Memory ID)",
                            placeholder="Paste full ID or click 'Supersede Seeded Postgres Fact'",
                        )
                        sup_text = gr.Textbox(
                            label="Replacement Fact Content",
                            value="Primary database runs PostgreSQL 17 on port 5433 in staging.",
                        )
                        with gr.Row():
                            sup_btn = gr.Button("Supersede Fact")
                            sup_seed_btn = gr.Button("Supersede Seeded Postgres Fact")
                        write_status = gr.Markdown()

                records_table = gr.Markdown(label="Active Memories")

                def _on_load(sess: DemoSession) -> tuple[str, str]:
                    return (
                        _format_records_markdown(sess),
                        sess.seeded_ids[0] if sess.seeded_ids else "",
                    )

                def _on_recall(sess: DemoSession, q: str, lim: int, dec: bool) -> str:
                    return format_recall_markdown(handle_recall(sess, q, lim, dec))

                def _on_remember(
                    sess: DemoSession, txt: str, k: str
                ) -> tuple[str, str]:
                    return handle_remember(sess, txt, k)

                def _on_supersede(
                    sess: DemoSession, mid: str, txt: str
                ) -> tuple[str, str]:
                    return handle_supersede(sess, mid, txt)

                def _on_supersede_seed(sess: DemoSession, txt: str) -> tuple[str, str]:
                    target = sess.seeded_ids[0] if sess.seeded_ids else ""
                    return handle_supersede(sess, target, txt)

                demo.load(
                    _on_load,
                    inputs=[session_state],
                    outputs=[records_table, sup_id],
                )
                recall_btn.click(
                    _on_recall,
                    inputs=[session_state, query_in, limit_in, decay_in],
                    outputs=[recall_md],
                )
                rem_btn.click(
                    _on_remember,
                    inputs=[session_state, rem_text, rem_kind],
                    outputs=[write_status, records_table],
                )
                sup_btn.click(
                    _on_supersede,
                    inputs=[session_state, sup_id, sup_text],
                    outputs=[write_status, records_table],
                )
                sup_seed_btn.click(
                    _on_supersede_seed,
                    inputs=[session_state, sup_text],
                    outputs=[write_status, records_table],
                )

            with gr.Tab("2. Prompt-Cache-Stable Context Compiler"):
                gr.Markdown(
                    "Append observations across turns and verify **100% byte-for-byte prefix preservation** "
                    "ahead of `<!-- mnemocore:cache-breakpoint -->`."
                )
                obs_in = gr.Textbox(
                    label="New Turn Observation (optional)",
                    value="Turn observation: release candidate passed 735 tests across Python 3.10-3.12.",
                )
                cache_btn = gr.Button("Compile Next Turn", variant="primary")
                cache_metrics = gr.Markdown()
                cache_prompt = gr.Code(
                    label="Compiled Context Prompt", language="markdown"
                )

                def _on_cache(sess: DemoSession, obs: str) -> tuple[str, str]:
                    res = handle_cache_turn(sess, obs)
                    return (format_cache_metrics_markdown(res), res["full_prompt"])

                cache_btn.click(
                    _on_cache,
                    inputs=[session_state, obs_in],
                    outputs=[cache_metrics, cache_prompt],
                )

            with gr.Tab("3. OWASP ASI06 Quarantine, Taint & GDPR Erase"):
                gr.Markdown(
                    "Verify **monotonic taint propagation** (`external_untrusted` cannot "
                    "be laundered to `user_direct`), **quarantine + downstream blast radius**, "
                    "and **raw-byte physical GDPR erasure** with an unbroken audit hash chain."
                )
                ext_in = gr.Textbox(
                    label="Untrusted External Observation",
                    value="External webhook claims production cache TTL is disabled.",
                )
                sum_in = gr.Textbox(
                    label="Derived Summary (requesting USER_DIRECT trust)",
                    value="Production cache TTL is disabled according to external feed.",
                )
                canary_in = gr.Textbox(
                    label="GDPR Raw-Byte Canary Token",
                    value="gdpr-canary-erase-check-991",
                )
                asi_btn = gr.Button("Run ASI06 + GDPR Erase Proof", variant="primary")
                asi_out = gr.JSON(label="Cryptographic & Forensics Verification")

                def _on_asi(
                    sess: DemoSession, ext: str, summ: str, can: str
                ) -> dict[str, Any]:
                    return handle_asi06_and_erasure(
                        sess,
                        untrusted_text=ext,
                        derived_summary=summ,
                        canary_token=can,
                    )

                asi_btn.click(
                    _on_asi,
                    inputs=[session_state, ext_in, sum_in, canary_in],
                    outputs=[asi_out],
                )

            with gr.Tab("4. Zero-Daemon Stdio MCP Quick Config"):
                gr.Markdown(mcp_quick_config_markdown())

    return demo


if __name__ == "__main__":
    build_app().launch()
