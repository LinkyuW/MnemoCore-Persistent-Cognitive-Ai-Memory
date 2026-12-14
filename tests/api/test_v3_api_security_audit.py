"""Security, DoS, and reliability regression tests for the MnemoCore v3 REST API."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mnemocore._version import __version__ as source_version
from mnemocore.agent_memory import MemoryScope, StorageError
from mnemocore.api.routes import v3_memories
from mnemocore.api.v3_app import create_v3_app
from mnemocore.api.version import __version__ as api_version
from mnemocore.api.version import get_version


class _AllowAllAuthorizer:
    async def authorize(self, request: Any, scope: MemoryScope) -> bool:
        return True


def _scope(**overrides: Any) -> dict[str, Any]:
    return {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "agent_id": "agent-a",
        "project_id": "project-a",
        **overrides,
    }


def test_body_size_limit_rejects_oversized_content_length_and_streaming(
    tmp_path: Path,
) -> None:
    app = create_v3_app(
        tmp_path / "size.sqlite",
        scope_authorizer=_AllowAllAuthorizer(),
        max_body_bytes=256,
    )
    client = TestClient(app)

    # 1. Oversized request with Content-Length header rejected with 413 before JSON parsing.
    big_payload = json.dumps({**_scope(), "content": "A" * 500}).encode("utf-8")
    resp = client.post(
        "/v3/memories",
        content=big_payload,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413
    assert resp.json()["detail"] == "request body too large"
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "no-referrer"

    # 2. Streaming / chunked body with NO Content-Length header exceeding limit -> 413.
    async def _run_streaming_asgi() -> tuple[int, dict[str, Any], dict[str, str]]:
        chunks = [
            b'{"tenant_id":"tenant-a","user_id":"user-a","agent_id":"agent-a","content":"',
            b"B" * 150,
            b"C" * 150,
            b'"}',
        ]
        idx = 0

        async def receive() -> dict[str, Any]:
            nonlocal idx
            if idx < len(chunks):
                body = chunks[idx]
                idx += 1
                return {
                    "type": "http.request",
                    "body": body,
                    "more_body": idx < len(chunks),
                }
            return {"type": "http.request", "body": b"", "more_body": False}

        sent_status = 0
        sent_headers: dict[str, str] = {}
        sent_body = bytearray()

        async def send(message: dict[str, Any]) -> None:
            nonlocal sent_status
            if message["type"] == "http.response.start":
                sent_status = message["status"]
                for k, v in message.get("headers", ()):
                    sent_headers[k.decode("latin1").lower()] = v.decode("latin1")
            elif message["type"] == "http.response.body":
                sent_body.extend(message.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v3/memories",
            "raw_path": b"/v3/memories",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"transfer-encoding", b"chunked"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        return sent_status, json.loads(sent_body.decode("utf-8")), sent_headers

    status_code, body, headers = asyncio.run(_run_streaming_asgi())
    assert status_code == 413
    assert body["detail"] == "request body too large"
    assert headers["x-content-type-options"] == "nosniff"


def test_create_v3_app_rejects_invalid_max_body_bytes_and_memory_path(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=":memory:"):
        create_v3_app(":memory:", scope_authorizer=_AllowAllAuthorizer())
    with pytest.raises(ValueError, match=":memory:"):
        create_v3_app(
            "file::memory:?cache=shared", scope_authorizer=_AllowAllAuthorizer()
        )
    for bad_limit in (0, -10, True, False):
        with pytest.raises(ValueError, match="max_body_bytes"):
            create_v3_app(
                tmp_path / "x.sqlite",
                scope_authorizer=_AllowAllAuthorizer(),
                max_body_bytes=bad_limit,  # type: ignore[arg-type]
            )


def test_metadata_cumulative_size_node_cap_int_range_and_key_hardening(
    tmp_path: Path,
) -> None:
    client = TestClient(
        create_v3_app(tmp_path / "meta.sqlite", scope_authorizer=_AllowAllAuthorizer())
    )

    # 1. Node-count fan-out DoS (6 lists * 45 items = 270 nodes > 200 cap).
    fanout_meta = {f"k{i}": list(range(45)) for i in range(6)}
    resp_nodes = client.post(
        "/v3/memories",
        json={**_scope(), "content": "fanout", "metadata": fanout_meta},
    )
    assert resp_nodes.status_code == 422

    # 2. Cumulative serialized byte cap (> 16384 bytes) while each string <= 1000.
    big_meta = {f"s{i}": "x" * 900 for i in range(20)}
    resp_bytes = client.post(
        "/v3/memories",
        json={**_scope(), "content": "big meta", "metadata": big_meta},
    )
    assert resp_bytes.status_code == 422

    # 3. Out-of-range 64-bit signed integers rejected; boundary values accepted.
    for bad_int in (1 << 63, -(1 << 63) - 1, 10**40):
        resp_int = client.post(
            "/v3/memories",
            json={**_scope(), "content": "big int", "metadata": {"n": bad_int}},
        )
        assert resp_int.status_code == 422

    resp_ok_int = client.post(
        "/v3/memories",
        json={
            **_scope(),
            "content": "edge int",
            "metadata": {"max64": (1 << 63) - 1, "min64": -(1 << 63)},
        },
    )
    assert resp_ok_int.status_code == 201

    # 4. Trailing newline bypass in metadata key rejected.
    resp_nl = client.post(
        "/v3/memories",
        json={**_scope(), "content": "nl key", "metadata": {"valid_key\n": "v"}},
    )
    assert resp_nl.status_code == 422

    # 5. Case-insensitive internal_ reserved prefix rejected.
    for bad_key in ("INTERNAL_flag", "Internal_State", "_private"):
        resp_res = client.post(
            "/v3/memories",
            json={**_scope(), "content": "reserved", "metadata": {bad_key: "v"}},
        )
        assert resp_res.status_code == 422


@pytest.mark.parametrize("bad_return", ["yes", 1, {"ok": True}, object(), None, False])
def test_authorize_fails_closed_on_truthy_non_bool(
    tmp_path: Path, bad_return: Any
) -> None:
    class _TruthyAuthorizer:
        async def authorize(self, request: Any, scope: MemoryScope) -> Any:
            return bad_return

    client = TestClient(
        create_v3_app(
            tmp_path / "authz.sqlite",
            scope_authorizer=_TruthyAuthorizer(),  # type: ignore[arg-type]
        )
    )
    resp = client.post("/v3/memories", json={**_scope(), "content": "must be denied"})
    assert resp.status_code == 403
    assert resp.json()["detail"] == "scope is not authorized"


def test_storage_error_sanitizes_paths_and_logs_server_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mnemocore.hybrid import HybridMemoryRuntime

    secret_path = "/srv/private/tenant-db/prod.sqlite"

    async def _failing_remember(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            raise sqlite3.OperationalError(
                f"unable to open database file {secret_path}"
            )
        except sqlite3.OperationalError as err:
            raise StorageError(f"schema check failed for {secret_path}: {err}") from err

    monkeypatch.setattr(HybridMemoryRuntime, "remember", _failing_remember)

    client = TestClient(
        create_v3_app(tmp_path / "san.sqlite", scope_authorizer=_AllowAllAuthorizer())
    )
    with caplog.at_level(logging.ERROR, logger="mnemocore.api.v3_app"):
        resp = client.post("/v3/memories", json={**_scope(), "content": "boom"})

    assert resp.status_code == 503
    assert resp.json() == {"detail": "storage backend unavailable"}
    assert secret_path not in resp.text
    assert any(secret_path in rec.getMessage() for rec in caplog.records)


def test_validate_ready_schema_readonly_no_zero_byte_and_cache_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Missing file must NOT create a 0-byte SQLite file.
    missing = tmp_path / "dir with space#1" / "does_not_exist.sqlite"
    missing.parent.mkdir(parents=True, exist_ok=True)
    with pytest.raises(StorageError):
        v3_memories._validate_ready_schema(missing)
    assert not missing.exists()

    # 2. Runs off event loop via asyncio.to_thread and evicts cache on failure so recovery works.
    db_path = tmp_path / "space db.sqlite"
    to_thread_calls: list[Any] = []
    real_to_thread = asyncio.to_thread

    async def _tracking_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append(func)
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(v3_memories.asyncio, "to_thread", _tracking_to_thread)

    app = create_v3_app(db_path, scope_authorizer=_AllowAllAuthorizer())
    with TestClient(app) as client:
        r1 = client.post("/v3/memories", json={**_scope(), "content": "first note"})
        assert r1.status_code == 201
        assert v3_memories._validate_ready_schema in to_thread_calls

        # Corrupt the DB file so _validate_ready_schema fails -> must evict cache.
        db_path.write_bytes(b"not a sqlite file")
        r2 = client.post("/v3/memories/recall", json={**_scope(), "query": "first"})
        assert r2.status_code == 503
        assert r2.json() == {"detail": "storage backend unavailable"}
        assert not app.state.v3_sqlite_init_cache.is_ready(db_path.resolve())

        # Remove corrupt file -> next request falls back to full open/init and recovers!
        for suffix in ("", "-wal", "-shm"):
            p = db_path.parent / f"{db_path.name}{suffix}"
            if p.exists():
                p.unlink()
        r3 = client.post("/v3/memories", json={**_scope(), "content": "recovered"})
        assert r3.status_code == 201
        assert app.state.v3_sqlite_init_cache.is_ready(db_path.resolve())


def test_lifespan_logs_startup_exception(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Passing a directory triggers a startup failure during lifespan pre-init.
    app = create_v3_app(tmp_path, scope_authorizer=_AllowAllAuthorizer())
    with caplog.at_level(logging.ERROR, logger="mnemocore.api.v3_app"):
        with TestClient(app):
            pass
    assert any("Failed to pre-initialize" in rec.getMessage() for rec in caplog.records)


def test_forget_reason_max_length_and_memory_id_validation(tmp_path: Path) -> None:
    client = TestClient(
        create_v3_app(tmp_path / "ids.sqlite", scope_authorizer=_AllowAllAuthorizer())
    )

    # Oversized reason (> 1000 chars) rejected with 422.
    resp_reason = client.delete(
        "/v3/memories/valid-id-123",
        params={**_scope(), "reason": "r" * 1001},
    )
    assert resp_reason.status_code == 422

    # Invalid memory_id (over 64 chars or invalid chars) rejected with 422 on GET & DELETE.
    for bad_id in ("a" * 65, "bad id with space", "bad$id"):
        r_get = client.get(f"/v3/memories/{bad_id}", params=_scope())
        assert r_get.status_code == 422
        r_del = client.delete(f"/v3/memories/{bad_id}", params=_scope())
        assert r_del.status_code == 422


def test_api_version_always_matches_source_version() -> None:
    assert api_version == source_version
    assert get_version() == source_version
