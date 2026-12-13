"""Tests for the zero-daemon pure-stdlib v3 stdio MCP server."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.mcp.v3_stdio import (
    READ_ONLY_TOOL_NAMES,
    WRITE_TOOL_NAMES,
    main,
    read_framed_message,
    write_framed_message,
)


def _encode_content_length(messages: Sequence[Mapping[str, Any]]) -> bytes:
    buf = io.BytesIO()
    for msg in messages:
        write_framed_message(buf, msg, framing="content-length")
    return buf.getvalue()


def _decode_content_length(raw: bytes) -> list[dict[str, Any]]:
    buf = io.BytesIO(raw)
    out: list[dict[str, Any]] = []
    while True:
        framed = read_framed_message(buf)
        if framed is None:
            return out
        body, framing = framed
        assert framing == "content-length"
        out.append(json.loads(body.decode("utf-8")))


def _encode_ndjson(messages: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(
        json.dumps(m, separators=(",", ":")).encode("utf-8") + b"\n" for m in messages
    )


def _decode_ndjson(raw: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line.decode("utf-8")) for line in raw.splitlines() if line.strip()
    ]


def _seed_memory(
    db_path: Path,
    *,
    tenant: str = "local",
    user: str = "default",
    agent: str = "default",
    workspace: str | None = None,
    content: str = "PostgreSQL runs on port 5432 in staging.",
    kind: MemoryKind = MemoryKind.FACT,
) -> str:
    scope = MemoryScope(
        tenant_id=tenant, user_id=user, agent_id=agent, project_id=workspace
    )
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        rec = mem.remember(content, kind=kind)
        return rec.id


def test_stdio_mcp_lifecycle_and_read_only_default_content_length(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "memory.db"
    mem_id = _seed_memory(db_path, workspace="alpha")

    requests: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {"content": "should be blocked"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": {"memory_id": mem_id},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {"query": "PostgreSQL port", "limit": 5},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "memory_get",
                "arguments": {"memory_id": mem_id},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "memory_history",
                "arguments": {"memory_id": mem_id},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "memory_stats", "arguments": {}},
        },
    ]

    stdin = io.BytesIO(_encode_content_length(requests))
    stdout = io.BytesIO()
    exit_code = main(
        ["--db", str(db_path), "--workspace", "alpha"],
        stdin=stdin,
        stdout=stdout,
    )
    assert exit_code == 0

    responses = _decode_content_length(stdout.getvalue())
    # Notification emits no response, so 9 responses for 10 messages
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6, 7, 8, 9]

    assert responses[0]["result"]["serverInfo"]["name"] == "mnemocore-v3"
    assert responses[1]["result"] == {}

    listed_names = {t["name"] for t in responses[2]["result"]["tools"]}
    assert listed_names == set(READ_ONLY_TOOL_NAMES)
    assert listed_names.isdisjoint(WRITE_TOOL_NAMES)

    # Read-only mode rejects write tools
    assert responses[3]["error"]["code"] == -32601
    assert "read-only" in responses[3]["error"]["message"]
    assert responses[4]["error"]["code"] == -32601

    search_data = responses[5]["result"]["structuredContent"]
    assert search_data["count"] == 1
    assert search_data["results"][0]["id"] == mem_id

    get_data = responses[6]["result"]["structuredContent"]
    assert get_data["id"] == mem_id
    assert get_data["content"] == "PostgreSQL runs on port 5432 in staging."

    history_data = responses[7]["result"]["structuredContent"]
    assert history_data["count"] >= 1
    assert history_data["history"][0]["action"] == "remembered"

    stats_data = responses[8]["result"]["structuredContent"]
    assert stats_data["read_only"] is True
    assert stats_data["total"] == 1
    assert stats_data["by_status"]["active"] == 1
    assert stats_data["active_by_kind"]["fact"] == 1


def test_stdio_mcp_allow_write_ndjson_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "rw.db"
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {
                    "content": "Deployments use blue-green cutover on Fridays.",
                    "kind": "procedure",
                    "metadata": {"team": "platform"},
                    "confidence": 0.9,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {"query": "blue-green cutover", "kind": "procedure"},
            },
        },
    ]

    stdin = io.BytesIO(_encode_ndjson(requests))
    stdout = io.BytesIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--tenant",
                "acme",
                "--user",
                "alice",
                "--agent",
                "planner",
                "--workspace",
                "ops",
                "--allow-write",
            ],
            stdin=stdin,
            stdout=stdout,
        )
        == 0
    )

    responses = _decode_ndjson(stdout.getvalue())
    assert len(responses) == 3

    listed_names = {t["name"] for t in responses[0]["result"]["tools"]}
    assert listed_names == set(READ_ONLY_TOOL_NAMES | WRITE_TOOL_NAMES)

    created = responses[1]["result"]["structuredContent"]
    mem_id = created["id"]
    assert created["kind"] == "procedure"
    assert created["metadata"] == {"team": "platform"}

    search_res = responses[2]["result"]["structuredContent"]
    assert search_res["count"] == 1
    assert search_res["results"][0]["id"] == mem_id

    # Now forget via a second session and verify stats + include_forgotten
    followup = [
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": {"memory_id": mem_id, "reason": "obsolete"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "memory_get",
                "arguments": {"memory_id": mem_id, "include_forgotten": False},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "memory_get",
                "arguments": {"memory_id": mem_id, "include_forgotten": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "memory_stats", "arguments": {}},
        },
    ]
    stdout2 = io.BytesIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--tenant",
                "acme",
                "--user",
                "alice",
                "--agent",
                "planner",
                "--workspace",
                "ops",
                "--allow-write",
            ],
            stdin=io.BytesIO(_encode_ndjson(followup)),
            stdout=stdout2,
        )
        == 0
    )
    resp2 = _decode_ndjson(stdout2.getvalue())
    assert resp2[0]["result"]["structuredContent"]["status"] == "forgotten"
    assert resp2[1]["result"]["isError"] is True
    assert resp2[2]["result"]["structuredContent"]["status"] == "forgotten"
    assert resp2[3]["result"]["structuredContent"]["by_status"]["forgotten"] == 1
    assert resp2[3]["result"]["structuredContent"]["read_only"] is False


def test_stdio_mcp_scope_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "scoped.db"
    _seed_memory(db_path, workspace="alpha", content="Secret alpha architecture token.")

    req = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "Secret alpha"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_stats", "arguments": {}},
        },
    ]
    stdout = io.BytesIO()
    assert (
        main(
            ["--db", str(db_path), "--workspace", "beta"],
            stdin=io.BytesIO(_encode_ndjson(req)),
            stdout=stdout,
        )
        == 0
    )
    resp = _decode_ndjson(stdout.getvalue())
    assert resp[0]["result"]["structuredContent"]["count"] == 0
    assert resp[1]["result"]["structuredContent"]["total"] == 0


def test_stdio_mcp_rejects_oversized_and_malformed_payloads(tmp_path: Path) -> None:
    db_path = tmp_path / "bounds.db"
    oversized_ndjson = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "pad": "x" * 300})
        + "\n"
    ).encode("utf-8")
    valid_ndjson = (
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode("utf-8")
        + b"\n"
    )
    malformed = b"{not-json\n"

    stdout = io.BytesIO()
    assert (
        main(
            ["--db", str(db_path), "--max-payload-bytes", "200"],
            stdin=io.BytesIO(oversized_ndjson + malformed + valid_ndjson),
            stdout=stdout,
        )
        == 0
    )
    responses = _decode_ndjson(stdout.getvalue())
    assert len(responses) == 3
    assert responses[0]["error"]["code"] == -32600
    assert "exceeds maximum size" in responses[0]["error"]["message"]
    assert responses[1]["error"]["code"] == -32700
    assert responses[2] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    # Also verify oversized Content-Length header rejection
    big_body = b'{"jsonrpc":"2.0","id":1,"method":"ping","pad":"' + b"y" * 250 + b'"}'
    oversized_cl = f"Content-Length: {len(big_body)}\r\n\r\n".encode("ascii") + big_body
    valid_cl = _encode_content_length([{"jsonrpc": "2.0", "id": 9, "method": "ping"}])
    stdout_cl = io.BytesIO()
    assert (
        main(
            ["--db", str(db_path), "--max-payload-bytes", "200"],
            stdin=io.BytesIO(oversized_cl + valid_cl),
            stdout=stdout_cl,
        )
        == 0
    )
    cl_responses = _decode_content_length(stdout_cl.getvalue())
    assert len(cl_responses) == 2
    assert cl_responses[0]["error"]["code"] == -32600
    assert "exceeds maximum" in cl_responses[0]["error"]["message"]
    assert cl_responses[1] == {"jsonrpc": "2.0", "id": 9, "result": {}}


def test_stdio_mcp_real_subprocess_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "subproc.db"
    _seed_memory(db_path, content="Subprocess stdio MCP works without mcp package.")

    payload = _encode_content_length(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {"query": "Subprocess stdio"},
                },
            },
        ]
    )
    src_root = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        src_root
        if not env.get("PYTHONPATH")
        else f"{src_root}{os.pathsep}{env['PYTHONPATH']}"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "mnemocore.mcp.v3_stdio", "--db", str(db_path)],
        input=payload,
        capture_output=True,
        env=env,
        timeout=30,
        check=True,
    )
    responses = _decode_content_length(proc.stdout)
    assert len(responses) == 2
    assert responses[1]["result"]["structuredContent"]["count"] == 1


def test_stdio_mcp_trust_tags_protocol_negotiation_and_exit(tmp_path: Path) -> None:
    db_path = tmp_path / "hardened.db"
    mem_id = _seed_memory(db_path, content="Stored note with untrusted text.")

    requests: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "9999-01-01-unsupported"},
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        },
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {"query": "untrusted text"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "memory_get", "arguments": {"memory_id": mem_id}},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "memory_history", "arguments": {"memory_id": mem_id}},
        },
        {"jsonrpc": "2.0", "method": "notifications/exit"},
        {"jsonrpc": "2.0", "id": 7, "method": "ping"},
    ]

    stdout = io.BytesIO()
    assert (
        main(
            ["--db", str(db_path)],
            stdin=io.BytesIO(_encode_ndjson(requests)),
            stdout=stdout,
        )
        == 0
    )
    responses = _decode_ndjson(stdout.getvalue())
    # notifications/exit produces no response and terminates before id=7 ping
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6]
    assert responses[0]["result"]["protocolVersion"] == "2024-11-05"
    assert responses[1]["result"]["protocolVersion"] == "2025-03-26"

    tool_descs = {t["name"]: t["description"] for t in responses[2]["result"]["tools"]}
    for read_tool in ("memory_search", "memory_get", "memory_history"):
        assert "untrusted stored content" in tool_descs[read_tool].lower()

    search_payload = responses[3]["result"]["structuredContent"]
    assert search_payload["trust"] == "untrusted-stored-content"
    assert search_payload["results"][0]["trust"] == "untrusted-stored-content"

    get_payload = responses[4]["result"]["structuredContent"]
    assert get_payload["trust"] == "untrusted-stored-content"

    history_payload = responses[5]["result"]["structuredContent"]
    assert history_payload["trust"] == "untrusted-stored-content"
    assert history_payload["history"][0]["trust"] == "untrusted-stored-content"


def test_stdio_mcp_admission_modes_and_db_directory_error(
    tmp_path: Path, capsys: Any
) -> None:
    # Passing a directory to --db fails cleanly without a traceback
    rc = main(["--db", str(tmp_path)], stdin=io.BytesIO(b""), stdout=io.BytesIO())
    captured = capsys.readouterr()
    assert rc == 2
    assert "directory" in captured.err.lower()
    assert "Traceback" not in captured.err

    db_path = tmp_path / "admission.db"

    # --admission content blocks secrets and chitchat, allows duplicates
    content_reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {"content": "AWS key AKIAIOSFODNN7EXAMPLEprod"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {"content": "Thanks!"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {
                    "content": "PostgreSQL 16 runs on port 5432 in production."
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {
                    "content": "PostgreSQL 16 runs on port 5432 in production."
                },
            },
        },
    ]
    out_content = io.BytesIO()
    assert (
        main(
            ["--db", str(db_path), "--allow-write", "--admission", "content"],
            stdin=io.BytesIO(_encode_ndjson(content_reqs)),
            stdout=out_content,
        )
        == 0
    )
    res_content = _decode_ndjson(out_content.getvalue())
    assert res_content[0]["result"]["isError"] is True
    assert (
        "contains_secret:aws_access_key"
        in res_content[0]["result"]["content"][0]["text"]
    )
    assert "AKIAIOSFODNN7EXAMPLE" not in res_content[0]["result"]["content"][0]["text"]
    assert res_content[1]["result"]["isError"] is True
    assert "chitchat" in res_content[1]["result"]["content"][0]["text"]
    assert res_content[2]["result"]["isError"] is False
    assert res_content[3]["result"]["isError"] is False

    # --admission strict also blocks near-duplicates
    strict_reqs = [
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {
                    "content": "PostgreSQL 16 runs on port 5432 in production."
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {"content": "Redis cache eviction policy is allkeys-lru."},
            },
        },
    ]
    out_strict = io.BytesIO()
    assert (
        main(
            ["--db", str(db_path), "--allow-write", "--admission", "strict"],
            stdin=io.BytesIO(_encode_ndjson(strict_reqs)),
            stdout=out_strict,
        )
        == 0
    )
    res_strict = _decode_ndjson(out_strict.getvalue())
    assert res_strict[0]["result"]["isError"] is True
    assert "near_duplicate" in res_strict[0]["result"]["content"][0]["text"]
    assert res_strict[1]["result"]["isError"] is False
    assert (
        res_strict[1]["result"]["structuredContent"]["trust"]
        == "untrusted-stored-content"
    )
