"""Security, DoS, and contract regression tests for MCP stdio, CLI, adapters, and manifests."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryReceipt,
    MemoryScope,
    StorageError,
    SyncAgentMemory,
)
from mnemocore.cli import v3_cli
from mnemocore.integrations import (
    AgentMemoryBridge,
    CrewAIMemoryTools,
    IntegrationError,
    IntegrationPolicy,
    LangGraphMemory,
    MCPMemoryTools,
    OpenClawMemory,
)
from mnemocore.integrations.mcp import _json_safe
from mnemocore.mcp import v3_stdio

# ---------------------------------------------------------------------------
# 1. MCP Stdio Server Security & DoS Tests
# ---------------------------------------------------------------------------


def test_mcp_framing_huge_content_length_and_header_overflow_never_hang(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "framing.db"

    # 1. Huge Content-Length: 999999999999 must abort immediately without hanging.
    huge_cl = b"Content-Length: 999999999999\r\n\r\n" + b"{}"
    out = io.BytesIO()
    rc = v3_stdio.main(
        ["--db", str(db_path)],
        stdin=io.BytesIO(huge_cl),
        stdout=out,
    )
    assert rc == 0
    framed = v3_stdio.read_framed_message(io.BytesIO(out.getvalue()))
    assert framed is not None
    err = json.loads(framed[0].decode("utf-8"))
    assert err["error"]["code"] == -32600
    assert "exceeds maximum" in err["error"]["message"]

    # 2. First header line exceeding MAX_HEADER_BYTES must be rejected immediately.
    oversized_first_hdr = (
        b"X-Huge: " + b"A" * (v3_stdio.MAX_HEADER_BYTES + 100) + b"\r\n\r\n"
    )
    out2 = io.BytesIO()
    rc2 = v3_stdio.main(
        ["--db", str(db_path)],
        stdin=io.BytesIO(oversized_first_hdr),
        stdout=out2,
    )
    assert rc2 == 0
    framed2 = v3_stdio.read_framed_message(io.BytesIO(out2.getvalue()))
    assert framed2 is not None
    err2 = json.loads(framed2[0].decode("utf-8"))
    assert err2["error"]["code"] == -32600
    assert "headers exceed maximum" in err2["error"]["message"].lower()

    # 3. Endless line without newline exceeding drain limit terminates fatally without hang.
    endless = b"x" * (100_000)  # no newline, max_payload_bytes=200 -> drain_limit=65536
    out3 = io.BytesIO()
    rc3 = v3_stdio.main(
        ["--db", str(db_path), "--max-payload-bytes", "200"],
        stdin=io.BytesIO(endless),
        stdout=out3,
    )
    assert rc3 == 0
    err3 = json.loads(out3.getvalue().decode("utf-8").strip())
    assert err3["error"]["code"] == -32600


def test_mcp_recursion_error_allow_nan_and_jsonrpc_id_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "json_hardening.db"

    # Deeply nested JSON triggering RecursionError -> -32700 Parse error, server stays alive.
    real_loads = json.loads

    def _loads_with_recursion_trigger(s: str, *args: Any, **kwargs: Any) -> Any:
        if s.startswith("[[[[[[[[[["):
            raise RecursionError("maximum recursion depth exceeded")
        return real_loads(s, *args, **kwargs)

    monkeypatch.setattr(v3_stdio.json, "loads", _loads_with_recursion_trigger)
    deep_json = b"[" * 12 + b"]" * 12 + b"\n"
    bad_ids = [
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "2.0", "id": {"nested": 1}, "method": "ping"},
        {"jsonrpc": "2.0", "id": [1, 2], "method": "ping"},
    ]
    valid_ping = {"jsonrpc": "2.0", "id": "ok-1", "method": "ping"}
    payload = deep_json + b"".join(
        json.dumps(m).encode("utf-8") + b"\n" for m in (*bad_ids, valid_ping)
    )
    out = io.BytesIO()
    assert (
        v3_stdio.main(["--db", str(db_path)], stdin=io.BytesIO(payload), stdout=out)
        == 0
    )
    responses = [
        json.loads(line)
        for line in out.getvalue().decode("utf-8").splitlines()
        if line.strip()
    ]
    assert responses[0]["error"]["code"] == -32700
    for idx in (1, 2, 3):
        assert responses[idx]["error"]["code"] == -32600
        assert responses[idx]["id"] is None
    assert responses[4] == {"jsonrpc": "2.0", "id": "ok-1", "result": {}}

    # write_framed_message enforces allow_nan=False.
    with pytest.raises(ValueError):
        v3_stdio.write_framed_message(io.BytesIO(), {"x": float("nan")})


def test_mcp_max_payload_bytes_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "bounds.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")

    for bad in (0, -1, 10, True, False, 64 * 1024 * 1024 + 1):
        with pytest.raises(ValueError, match="max_payload_bytes"):
            v3_stdio.read_framed_message(io.BytesIO(b""), max_payload_bytes=bad)  # type: ignore[arg-type]

        async def _try_open(val: Any = bad) -> None:
            await v3_stdio.V3StdioMCPServer.open(
                db_path, scope=scope, max_payload_bytes=val
            )

        with pytest.raises(ValueError, match="max_payload_bytes"):
            asyncio.run(_try_open())


def test_mcp_direct_call_tool_enforces_permissions_and_sanitizes_storage_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    db_path = tmp_path / "perm.db"
    scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="default", project_id="p1"
    )

    async def _run() -> None:
        # Read-only server rejects direct call_tool for write/export/review tools.
        ro_server = await v3_stdio.V3StdioMCPServer.open(db_path, scope=scope)
        try:
            with pytest.raises(PermissionError, match="read-only"):
                await ro_server.call_tool("memory_remember", {"content": "nope"})
            with pytest.raises(PermissionError, match="--allow-export"):
                await ro_server.call_tool("memory_export", {})
            with pytest.raises(PermissionError, match="assisted"):
                await ro_server.call_tool("memory_review_next", {})

            # StorageError in handle_message is sanitized and logged to stderr.
            async def _boom(*args: Any, **kwargs: Any) -> Any:
                raise StorageError("disk failure on /secret/server/path.sqlite")

            monkeypatch.setattr(ro_server._memory, "get", _boom)
            resp = await ro_server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_get",
                        "arguments": {"memory_id": "abc"},
                    },
                }
            )
            assert resp is not None
            assert resp["result"]["isError"] is True
            text = resp["result"]["content"][0]["text"]
            assert text == "Storage backend error"
            assert "/secret/server/path.sqlite" not in text

            # Unexpected error in serve() returns -32603 Internal error without crashing.
            async def _crash(_payload: Any) -> Any:
                raise RuntimeError("unexpected boom")

            monkeypatch.setattr(ro_server, "handle_message", _crash)
            out_buf = io.BytesIO()
            await ro_server.serve(
                io.BytesIO(b'{"jsonrpc":"2.0","id":7,"method":"ping"}\n'), out_buf
            )
            err_resp = json.loads(out_buf.getvalue().decode("utf-8").strip())
            assert err_resp["id"] == 7
            assert err_resp["error"]["code"] == -32603
        finally:
            await ro_server.close()

        # Assisted mode rejects direct call_tool for ordinary read/write tools.
        rev_server = await v3_stdio.V3StdioMCPServer.open(
            db_path,
            scope=scope,
            allow_write=True,
            allow_export=True,
            memory_review_mode="assisted",
        )
        try:
            with pytest.raises(PermissionError, match="assisted"):
                await rev_server.call_tool("memory_search", {"query": "x"})
            with pytest.raises(PermissionError, match="assisted"):
                await rev_server.call_tool("memory_remember", {"content": "x"})
        finally:
            await rev_server.close()

    asyncio.run(_run())
    captured = capsys.readouterr()
    assert "/secret/server/path.sqlite" in captured.err
    assert "unexpected boom" in captured.err


def test_mcp_model_pinning_initialize_lock_metadata_and_compile_context_caveats(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hardened_tools.db"
    scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="agent-a", project_id="proj-x"
    )

    async def _run() -> None:
        server = await v3_stdio.V3StdioMCPServer.open(
            db_path, scope=scope, allow_write=True, model_id="pinned-model"
        )
        try:
            # 1. Pinned model rejects conflicting model_id in memory_record_outcome.
            created = await server.call_tool(
                "memory_remember", {"content": "Critical deploy fact."}
            )
            mem_id = created["id"]
            with pytest.raises(ValueError, match="Conflicting 'model_id'"):
                await server.call_tool(
                    "memory_record_outcome",
                    {
                        "memory_id": mem_id,
                        "task_id": "t1",
                        "delta": 1.0,
                        "model_id": "other-model",
                    },
                )

            # 2. Control characters in clientInfo.name rejected with -32602.
            bad_init = await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"clientInfo": {"name": "bad\x00model"}},
                }
            )
            assert bad_init is not None
            assert bad_init["error"]["code"] == -32602

            # 3. Compile context budget upper bounds enforced.
            for arg_name, bad_val in (
                ("max_pinned_bytes", 1_000_001),
                ("max_pinned_lines", 10_001),
                ("observation_token_budget", 500_001),
                ("tail_token_budget", 500_001),
            ):
                with pytest.raises(ValueError, match=arg_name):
                    await server.call_tool(
                        "memory_compile_cache_context", {arg_name: bad_val}
                    )

            # 4. Quarantine -> restore -> compile_cache_context includes restored caveat!
            await server.call_tool(
                "memory_quarantine",
                {"memory_id": mem_id, "reason": "suspect_injection"},
            )
            await server.call_tool(
                "memory_restore", {"memory_id": mem_id, "reason": "verified_ok"}
            )
            compiled = await server.call_tool("memory_compile_cache_context", {})
            assert "quarantined:" in compiled["full_prompt"]
            assert "suspect_injection" in compiled["full_prompt"]

            # 5. Whitespace-only reason rejected in memory_forget & memory_restore.
            with pytest.raises(ValueError, match="reason"):
                await server.call_tool(
                    "memory_forget", {"memory_id": mem_id, "reason": "   "}
                )
            with pytest.raises(ValueError, match="reason"):
                await server.call_tool(
                    "memory_restore", {"memory_id": mem_id, "reason": "   "}
                )

            # 6. Metadata validation rejects deep, reserved, newline keys, huge ints.
            for bad_meta in (
                {"a": {"b": {"c": {"d": 1}}}},
                {"Internal_x": 1},
                {"good_key\n": 1},
                {"big": 1 << 63},
            ):
                with pytest.raises(ValueError):
                    await server.call_tool(
                        "memory_remember",
                        {"content": "bad meta note", "metadata": bad_meta},
                    )
        finally:
            await server.close()

        # 7. Repeated initialize cannot change self._model_id mid-session when unpinned.
        unpinned = await v3_stdio.V3StdioMCPServer.open(db_path, scope=scope)
        try:
            await unpinned.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"clientInfo": {"name": "model-first"}},
                }
            )
            assert unpinned._model_id == "model-first"
            await unpinned.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "initialize",
                    "params": {"clientInfo": {"name": "model-spoofed"}},
                }
            )
            assert unpinned._model_id == "model-first"
        finally:
            await unpinned.close()

    asyncio.run(_run())


def test_mcp_block_owner_enforced_approved_file_bound_and_help_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "block_acl.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="agent-intruder")

    # Seed a block owned by "agent-owner".
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        mem.upsert_block(
            "rules",
            "Owner rule.",
            owner_agent_id="agent-owner",
            caller_agent_id="agent-owner",
        )

    async def _run() -> None:
        server = await v3_stdio.V3StdioMCPServer.open(
            db_path, scope=scope, allow_write=True
        )
        try:
            with pytest.raises(Exception):
                await server.call_tool(
                    "memory_block_append", {"label": "rules", "text": "tampered"}
                )
            with pytest.raises(Exception):
                await server.call_tool(
                    "memory_block_replace",
                    {"label": "rules", "old_text": "Owner", "new_text": "Intruder"},
                )
        finally:
            await server.close()

    asyncio.run(_run())

    # Approved IDs file size bound.
    monkeypatch.setattr(v3_stdio, "MAX_APPROVED_FILE_BYTES", 32)
    big_file = tmp_path / "approved.txt"
    big_file.write_text("id_" + "x" * 100, encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds maximum size"):
        v3_stdio._load_approved_ids_from_file(big_file)

    # --allow-write help mentions memory_quarantine and memory_restore.
    help_text = v3_stdio.build_parser().format_help()
    assert "memory_quarantine" in help_text
    assert "memory_restore" in help_text


# ---------------------------------------------------------------------------
# 2. CLI Security & Reliability Tests
# ---------------------------------------------------------------------------


def test_cli_compile_context_preserves_quarantine_caveat_and_no_double_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cli_ctx.db"
    scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="default", project_id="proj-c"
    )
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rec = mem.remember("Port 5432 is primary postgres.", kind=MemoryKind.FACT)
        mem.quarantine(rec.id, reason="audit_check")
        mem.restore(rec.id, reason="cleared")

    close_calls = 0
    orig_close = SyncAgentMemory.close

    def _counting_close(self: SyncAgentMemory) -> None:
        nonlocal close_calls
        close_calls += 1
        orig_close(self)

    monkeypatch.setattr(SyncAgentMemory, "close", _counting_close)

    out = io.StringIO()
    err = io.StringIO()
    rc = v3_cli.main(
        [
            "--db",
            str(db_path),
            "--workspace",
            "proj-c",
            "--json",
            "compile-context",
            "--query",
            "postgres",
        ],
        stdout=out,
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    assert close_calls == 1
    payload = json.loads(out.getvalue())
    assert "quarantined:" in payload["full_prompt"]
    assert "audit_check" in payload["full_prompt"]


def test_cli_mcp_flag_forwarding_limits_dir_check_and_import_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cli_sec.db"

    # 1. --db pointing to a directory fails cleanly up front.
    err_dir = io.StringIO()
    assert (
        v3_cli.main(
            ["--db", str(tmp_path), "stats"], stdout=io.StringIO(), stderr=err_dir
        )
        == 1
    )
    assert "directory" in err_dir.getvalue().lower()

    # 2. --limit upper bound enforced on recall and compile-context.
    err_lim = io.StringIO()
    assert (
        v3_cli.main(
            ["recall", "test", "--db", str(db_path), "--limit", "1001"],
            stdout=io.StringIO(),
            stderr=err_lim,
        )
        == 1
    )
    assert "1000" in err_lim.getvalue()

    err_clim = io.StringIO()
    assert (
        v3_cli.main(
            ["compile-context", "--db", str(db_path), "--limit", "0"],
            stdout=io.StringIO(),
            stderr=err_clim,
        )
        == 1
    )
    assert "1000" in err_clim.getvalue()

    # 3. `mcp` forwarding uses --flag=value syntax so dash-prefixed values cannot inject flags.
    captured_argv: list[str] = []

    def _fake_stdio_main(argv: list[str], **kwargs: Any) -> int:
        captured_argv.extend(argv)
        return 0

    monkeypatch.setattr(v3_stdio, "main", _fake_stdio_main)
    rc = v3_cli.main(
        [
            "mcp",
            f"--db={db_path}",
            "--workspace=-dash-ws",
            "--model=--allow-write",
        ]
    )
    assert rc == 0
    assert "--workspace=-dash-ws" in captured_argv
    assert "--model=--allow-write" in captured_argv
    assert "--allow-write" not in captured_argv

    # 4. Import rejects directories and oversized files, and handles RecursionError cleanly.
    err_imp_dir = io.StringIO()
    assert (
        v3_cli.main(
            ["import", str(tmp_path), "--db", str(db_path)],
            stdout=io.StringIO(),
            stderr=err_imp_dir,
        )
        == 1
    )
    assert "regular file" in err_imp_dir.getvalue()

    monkeypatch.setattr(v3_cli, "_MAX_IMPORT_BUNDLE_BYTES", 32)
    oversized_bundle = tmp_path / "big_bundle.json"
    oversized_bundle.write_text('{"x": "' + "a" * 100 + '"}', encoding="utf-8")
    err_imp_big = io.StringIO()
    assert (
        v3_cli.main(
            ["import", str(oversized_bundle), "--db", str(db_path)],
            stdout=io.StringIO(),
            stderr=err_imp_big,
        )
        == 1
    )
    assert "exceeds maximum size" in err_imp_big.getvalue()

    monkeypatch.setattr(v3_cli, "_MAX_IMPORT_BUNDLE_BYTES", 10 * 1024 * 1024)
    deep_bundle = tmp_path / "deep.json"
    deep_bundle.write_text("[[[[[]]]]]", encoding="utf-8")
    real_cli_loads = v3_cli.json.loads

    def _cli_recursion_loads(s: str, *args: Any, **kwargs: Any) -> Any:
        if s.startswith("[[[[["):
            raise RecursionError("maximum recursion depth exceeded")
        return real_cli_loads(s, *args, **kwargs)

    monkeypatch.setattr(v3_cli.json, "loads", _cli_recursion_loads)
    err_rec = io.StringIO()
    assert (
        v3_cli.main(
            ["import", str(deep_bundle), "--db", str(db_path)],
            stdout=io.StringIO(),
            stderr=err_rec,
        )
        == 1
    )
    assert "Error:" in err_rec.getvalue()
    monkeypatch.setattr(v3_cli.json, "loads", real_cli_loads)

    # Also verify sqlite3.Error is caught cleanly in main().
    def _boom_open(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(v3_cli.SyncAgentMemory, "open", _boom_open)
    err_sql = io.StringIO()
    assert (
        v3_cli.main(
            ["stats", "--db", str(db_path)],
            stdout=io.StringIO(),
            stderr=err_sql,
        )
        == 1
    )
    assert "Error:" in err_sql.getvalue()
    monkeypatch.undo()

    # 5. blocks set / append forward caller_agent_id=scope.agent_id.
    acl_db = tmp_path / "cli_blocks_acl.db"
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="agent-intruder")
    with SyncAgentMemory.open(acl_db, scope=scope) as mem:
        mem.upsert_block(
            "pinned",
            "owner text",
            owner_agent_id="agent-owner",
            caller_agent_id="agent-owner",
        )
    err_blk = io.StringIO()
    assert (
        v3_cli.main(
            [
                "--db",
                str(acl_db),
                "--agent",
                "agent-intruder",
                "blocks",
                "append",
                "pinned",
                "tamper",
            ],
            stdout=io.StringIO(),
            stderr=err_blk,
        )
        == 1
    )
    assert "Error:" in err_blk.getvalue()


# ---------------------------------------------------------------------------
# 3. Framework Integrations Security Tests
# ---------------------------------------------------------------------------


@dataclass
class _StubAsyncMemory:
    async def compile_context(
        self, query: str, *, token_budget: int, include_ancestors: bool
    ) -> dict[str, Any]:
        return {
            "query": query,
            "token_budget": token_budget,
            "include_ancestors": include_ancestors,
        }

    async def remember(self, content: str, *, kind: MemoryKind) -> dict[str, Any]:
        return {"content": content, "kind": kind.value}


@dataclass
class _StubSyncMemory:
    def compile_context(
        self, query: str, *, token_budget: int, include_ancestors: bool
    ) -> dict[str, Any]:
        return {"query": query, "token_budget": token_budget}

    def remember(self, content: str, *, kind: MemoryKind) -> dict[str, Any]:
        return {"content": content, "kind": kind.value}


def test_bridge_policy_validation_ancestor_ceiling_and_session_binding(
    tmp_path: Path,
) -> None:
    # Non-bool policy fields rejected.
    with pytest.raises(IntegrationError, match="allow_writes"):
        IntegrationPolicy(allow_writes="yes")  # type: ignore[arg-type]
    with pytest.raises(IntegrationError, match="include_ancestors"):
        IntegrationPolicy(include_ancestors=1)  # type: ignore[arg-type]

    async def _run() -> None:
        # include_ancestors ceiling enforced.
        bridge_stub = AgentMemoryBridge(
            _StubAsyncMemory(),  # type: ignore[arg-type]
            policy=IntegrationPolicy(include_ancestors=False),
        )
        with pytest.raises(IntegrationError, match="include_ancestors=True"):
            await bridge_stub.context("q", include_ancestors=True)
        with pytest.raises(IntegrationError, match="boolean"):
            await bridge_stub.context("q", include_ancestors=1)  # type: ignore[arg-type]

        # Session binding on bridge.finish().
        scope_a = MemoryScope(
            tenant_id="t1", user_id="u1", agent_id="a1", project_id="p1"
        )
        scope_b = MemoryScope(
            tenant_id="t1", user_id="u2", agent_id="a1", project_id="p1"
        )
        db_a = tmp_path / "a.db"
        db_b = tmp_path / "b.db"
        async with await AgentMemory.open(db_a, scope=scope_a) as mem_a:
            async with await AgentMemory.open(db_b, scope=scope_a) as mem_other_store:
                bridge = AgentMemoryBridge(mem_a)

                # Non-MemorySession rejected.
                with pytest.raises(IntegrationError, match="MemorySession"):
                    await bridge.finish("not-a-session")  # type: ignore[arg-type]

                # Session from different store rejected.
                foreign_store_session = await mem_other_store.start_session(
                    session_id="s-other"
                )
                with pytest.raises(IntegrationError, match="store"):
                    await bridge.finish(foreign_store_session)

                # Session from same store but different scope rejected.
                mem_b = AgentMemory(mem_a._store, scope_b)
                foreign_scope_session = await mem_b.start_session(session_id="s-scope")
                with pytest.raises(IntegrationError, match="scope"):
                    await bridge.finish(foreign_scope_session)

                # Matching session succeeds!
                valid_session = await mem_a.start_session(session_id="s-ok")
                await valid_session.remember("did work")
                episode = await bridge.finish(valid_session, outcome="success")
                assert episode is not None

    asyncio.run(_run())


def test_mcp_and_crewai_adapters_read_only_omission_docstrings_and_json_safe() -> None:
    # _json_safe handles datetime and dataclass class objects safely.
    now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    assert _json_safe(now) == now.isoformat()
    assert _json_safe(MemoryReceipt) is MemoryReceipt

    # MCPMemoryTools reflects read-only policy and sanitizes StorageError.
    class _FailingStorageMemory:
        async def compile_context(self, *args: Any, **kwargs: Any) -> Any:
            raise StorageError("failed on /var/secret/prod.db")

        async def remember(self, *args: Any, **kwargs: Any) -> Any:
            raise StorageError("failed on /var/secret/prod.db")

    ro_bridge = AgentMemoryBridge(
        _FailingStorageMemory(),  # type: ignore[arg-type]
        policy=IntegrationPolicy(allow_writes=False),
    )
    ro_mcp = MCPMemoryTools(ro_bridge)
    assert ro_mcp.allowed_tools == frozenset({"memory_recall"})

    async def _check_sanitized() -> None:
        with pytest.raises(StorageError) as exc_info:
            await ro_mcp.memory_recall("test")
        assert str(exc_info.value) == "storage backend unavailable"
        assert "/var/secret/prod.db" not in str(exc_info.value)

    asyncio.run(_check_sanitized())

    # CrewAIMemoryTools omits write tool when allow_writes=False and includes docstrings.
    crew_ro = CrewAIMemoryTools(
        _StubSyncMemory(),  # type: ignore[arg-type]
        policy=IntegrationPolicy(allow_writes=False),
    )
    ro_tools = crew_ro.as_tools()
    assert len(ro_tools) == 1
    assert ro_tools[0].__doc__ is not None
    assert "untrusted stored content" in ro_tools[0].__doc__.lower()

    crew_rw = CrewAIMemoryTools(_StubSyncMemory())  # type: ignore[arg-type]
    rw_tools = crew_rw.as_tools()
    assert len(rw_tools) == 2
    assert all(
        t.__doc__ and "untrusted stored content" in t.__doc__.lower() for t in rw_tools
    )


def test_langgraph_and_openclaw_no_falsy_fallback_and_key_validation() -> None:
    bridge = AgentMemoryBridge(_StubAsyncMemory())  # type: ignore[arg-type]

    with pytest.raises(IntegrationError, match="query_key"):
        LangGraphMemory(bridge, query_key="   ")
    with pytest.raises(IntegrationError, match="output_key"):
        LangGraphMemory(bridge, output_key="")

    lg = LangGraphMemory(bridge)
    oc = OpenClawMemory(bridge)

    async def _run() -> None:
        # Empty goal must NOT silently fall back to 'query'.
        with pytest.raises(IntegrationError):
            await lg.context_node({"goal": "", "query": "fallback"})
        with pytest.raises(IntegrationError):
            await oc.before_turn({"goal": "", "query": "fallback"})
        # When 'goal' is omitted/None, 'query' still works.
        res_lg = await lg.context_node({"query": "direct query"})
        assert res_lg["memory_context"]["query"] == "direct query"
        res_oc = await oc.before_turn({"goal": None, "query": "direct query"})
        assert res_oc["memory_context"]["query"] == "direct query"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Manifest & Integration Template Hardening Checks
# ---------------------------------------------------------------------------


def test_manifests_and_integration_templates_are_hardened() -> None:
    root = Path(__file__).resolve().parents[2]

    # server.json invokes mnemocore-mcp via runtimeArguments.
    server_json = json.loads((root / "server.json").read_text(encoding="utf-8"))
    pkg = server_json["packages"][0]
    assert pkg["runtimeHint"] == "uvx"
    runtime_args = pkg.get("runtimeArguments", [])
    assert any(a.get("value") == "mnemocore-mcp" for a in runtime_args)

    # smithery.yaml uses --flag=value syntax.
    smithery = (root / "smithery.yaml").read_text(encoding="utf-8")
    for flag in ("--db=", "--tenant=", "--user=", "--agent=", "--workspace="):
        assert flag in smithery

    # integrations/README.md uses hmac.compare_digest + scope_key + async AgentMemory.
    readme = (root / "integrations" / "README.md").read_text(encoding="utf-8")
    assert "hmac.compare_digest" in readme
    assert "scope.scope_key" in readme
    assert "StaticTokenAuthorizer" not in readme
    assert "AgentMemoryBridge(memory, scope" not in readme

    # memory-reviewer.md does not grant unrestricted Read tool.
    reviewer = (root / "integrations" / "claude_code" / "memory-reviewer.md").read_text(
        encoding="utf-8"
    )
    frontmatter = reviewer.split("---", 2)[1]
    tools_section, disallowed_section = frontmatter.split("disallowedTools:", 1)
    assert "- Read" not in tools_section
    assert "- Read" in disallowed_section

    # mcp_config.json uses mnemocore-mcp, not deleted mnemocore.mcp.server or HAIM_API_KEY.
    mcp_cfg = json.loads(
        (root / "integrations" / "claude_code" / "mcp_config.json").read_text(
            encoding="utf-8"
        )
    )
    srv = mcp_cfg["mcpServers"]["mnemocore"]
    assert srv["command"] == "mnemocore-mcp"
    raw_cfg = json.dumps(mcp_cfg)
    assert "mnemocore.mcp.server" not in raw_cfg
    assert "HAIM_API_KEY" not in raw_cfg
