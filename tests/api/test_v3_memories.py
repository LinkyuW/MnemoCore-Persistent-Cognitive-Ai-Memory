import pytest
from fastapi.testclient import TestClient

from mnemocore.agent_memory import (
    MemoryScope,
    StorageError,
    SyncAgentMemory,
    ValidationError,
)
from mnemocore.agent_memory.models import MAX_CONTENT_LENGTH, MAX_IDENTIFIER_LENGTH


class _HeaderScopeAuthorizer:
    """Deterministic stand-in for an auth integration bound to a credential."""

    async def authorize(self, request, scope):
        return request.headers.get("X-Test-Subject") == scope.user_id


def _client(sqlite_path, *, authorizer=None):
    from mnemocore.api.v3_app import create_v3_app

    return TestClient(create_v3_app(sqlite_path, scope_authorizer=authorizer))


def _scope(**overrides):
    return {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "agent_id": "agent-a",
        "project_id": "project-a",
        **overrides,
    }


def test_v3_memory_lifecycle_is_exact_scope_and_reports_scores(tmp_path):
    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    headers = {"X-Test-Subject": "user-a"}
    create = client.post(
        "/v3/memories",
        headers=headers,
        json={**_scope(), "content": "The launch window is Tuesday."},
    )
    assert create.status_code == 201
    created = create.json()
    assert created["scope_key"] == '["tenant-a","user-a","agent-a","project-a",null]'
    memory_id = created["memory"]["id"]

    recall = client.post(
        "/v3/memories/recall",
        headers=headers,
        json={**_scope(), "query": "launch window"},
    )
    assert recall.status_code == 200
    result = recall.json()["results"][0]
    assert result["memory"]["id"] == memory_id
    assert result["scoring_version"] == "hybrid-lexical-binary-hdv-v2"
    assert set(result["score_components"]) == {"lexical", "hdv", "hybrid"}

    foreign = client.get(
        f"/v3/memories/{memory_id}", headers=headers, params=_scope(user_id="user-b")
    )
    assert foreign.status_code == 403
    assert foreign.json()["detail"] == "scope is not authorized"

    forgotten = client.delete(
        f"/v3/memories/{memory_id}", headers=headers, params=_scope()
    )
    assert forgotten.status_code == 200
    assert forgotten.json()["memory"]["status"] == "forgotten"


def test_v3_requires_every_required_scope_identifier(tmp_path):
    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    response = client.post(
        "/v3/memories", json={"user_id": "u", "agent_id": "a", "content": "x"}
    )
    assert response.status_code == 422


def test_v3_remember_rejects_deep_or_reserved_metadata(tmp_path):
    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    headers = {"X-Test-Subject": "user-a"}

    deep = client.post(
        "/v3/memories",
        headers=headers,
        json={
            **_scope(),
            "content": "must not persist",
            "metadata": {"one": {"two": {"three": {"four": "too deep"}}}},
        },
    )
    reserved = client.post(
        "/v3/memories",
        headers=headers,
        json={
            **_scope(),
            "content": "must not persist",
            "metadata": {"internal_state": "forbidden"},
        },
    )

    assert deep.status_code == 422
    assert reserved.status_code == 422


def test_v3_remember_accepts_bounded_nested_metadata(tmp_path):
    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    response = client.post(
        "/v3/memories",
        headers={"X-Test-Subject": "user-a"},
        json={
            **_scope(),
            "content": "release metadata",
            "metadata": {"source": {"name": "brief", "tags": ["release"]}},
        },
    )

    assert response.status_code == 201
    assert response.json()["memory"]["metadata"] == {
        "source": {"name": "brief", "tags": ["release"]}
    }


def test_v3_is_disabled_without_a_scope_authorizer(tmp_path):
    client = _client(tmp_path / "v3.sqlite")

    response = client.post(
        "/v3/memories", json={**_scope(), "content": "must not be stored"}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "v3 scope authorization is not configured"


def test_v3_only_app_lifespan_does_not_initialize_legacy_haim(tmp_path):
    import importlib.util
    import sys

    from mnemocore.api.v3_app import create_v3_app

    with TestClient(
        create_v3_app(tmp_path / "v3.sqlite", scope_authorizer=_HeaderScopeAuthorizer())
    ) as client:
        response = client.post(
            "/v3/memories",
            headers={"X-Test-Subject": "user-a"},
            json={**_scope(), "content": "v3 starts without HAIM"},
        )

    assert response.status_code == 201
    assert importlib.util.find_spec("mnemocore.core") is None
    assert "mnemocore.core" not in sys.modules


@pytest.mark.parametrize(
    "payload_overrides",
    [
        {"tenant_id": "   "},
        {"user_id": "   "},
        {"agent_id": "   "},
        {"project_id": "   "},
        {"session_id": "   "},
        {"tenant_id": "bad\nid"},
        {"tenant_id": "t" * (MAX_IDENTIFIER_LENGTH + 1)},
        {"content": "   "},
        {"content": "x" * (MAX_CONTENT_LENGTH + 1)},
    ],
)
def test_v3_remember_rejects_blank_or_oversized_inputs_with_422(
    tmp_path, payload_overrides
):
    class _AllowAllAuthorizer:
        async def authorize(self, request, scope):
            return True

    client = _client(tmp_path / "v3.sqlite", authorizer=_AllowAllAuthorizer())
    payload = {**_scope(), "content": "valid content", **payload_overrides}
    response = client.post("/v3/memories", json=payload)

    assert response.status_code == 422
    assert "Internal Server Error" not in response.text


def test_v3_recall_and_forget_validate_inputs_and_not_found(tmp_path):
    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    headers = {"X-Test-Subject": "user-a"}

    blank_recall = client.post(
        "/v3/memories/recall",
        headers=headers,
        json={**_scope(), "query": "   "},
    )
    assert blank_recall.status_code == 422
    assert "Internal Server Error" not in blank_recall.text

    blank_get_scope = client.get(
        "/v3/memories/nonexistent-id",
        headers=headers,
        params={**_scope(), "tenant_id": "   "},
    )
    assert blank_get_scope.status_code == 422
    assert "Internal Server Error" not in blank_get_scope.text

    blank_reason = client.delete(
        "/v3/memories/nonexistent-id",
        headers=headers,
        params={**_scope(), "reason": "   "},
    )
    assert blank_reason.status_code == 422
    assert "Internal Server Error" not in blank_reason.text

    missing_get = client.get(
        "/v3/memories/nonexistent-id", headers=headers, params=_scope()
    )
    assert missing_get.status_code == 404

    missing_del = client.delete(
        "/v3/memories/nonexistent-id", headers=headers, params=_scope()
    )
    assert missing_del.status_code == 404


def test_v3_delete_quarantined_memory_returns_409(tmp_path):
    db_path = tmp_path / "v3.sqlite"
    client = _client(db_path, authorizer=_HeaderScopeAuthorizer())
    headers = {"X-Test-Subject": "user-a"}

    create = client.post(
        "/v3/memories",
        headers=headers,
        json={**_scope(), "content": "Quarantine conflict check."},
    )
    assert create.status_code == 201
    memory_id = create.json()["memory"]["id"]

    with SyncAgentMemory.open(db_path, scope=MemoryScope(**_scope())) as memory:
        memory.quarantine(memory_id, reason="untrusted")

    response = client.delete(
        f"/v3/memories/{memory_id}", headers=headers, params=_scope()
    )
    assert response.status_code == 409
    assert "Internal Server Error" not in response.text


@pytest.mark.parametrize(
    "raised_error, expected_status",
    [
        (ValidationError("domain validation failed"), 422),
        (StorageError("sqlite unavailable"), 503),
    ],
)
def test_v3_exception_handler_maps_domain_errors(
    tmp_path, monkeypatch, raised_error, expected_status
):
    from mnemocore.hybrid import HybridMemoryRuntime

    async def _failing_remember(self, *args, **kwargs):
        raise raised_error

    monkeypatch.setattr(HybridMemoryRuntime, "remember", _failing_remember)

    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    response = client.post(
        "/v3/memories",
        headers={"X-Test-Subject": "user-a"},
        json={**_scope(), "content": "trigger domain error"},
    )
    assert response.status_code == expected_status
    assert response.json()["detail"] == str(raised_error)


def _counting_initialize_or_migrate(monkeypatch):
    """Monkeypatch counter for schema initialise/migrate invocations."""
    import mnemocore.agent_memory.sqlite_writes as sqlite_writes

    calls = {"n": 0}
    original = sqlite_writes.initialize_or_migrate

    def counting(connection, path):
        calls["n"] += 1
        return original(connection, path)

    monkeypatch.setattr(sqlite_writes, "initialize_or_migrate", counting)
    return calls


def test_v3_lifespan_preinitializes_and_sequential_requests_skip_migrations(
    tmp_path, monkeypatch
):
    from mnemocore.api.v3_app import create_v3_app

    calls = _counting_initialize_or_migrate(monkeypatch)
    headers = {"X-Test-Subject": "user-a"}
    with TestClient(
        create_v3_app(tmp_path / "v3.sqlite", scope_authorizer=_HeaderScopeAuthorizer())
    ) as client:
        # Startup lifespan runs schema init exactly once.
        assert calls["n"] == 1
        for i in range(5):
            created = client.post(
                "/v3/memories",
                headers=headers,
                json={**_scope(), "content": f"note number {i}"},
            )
            assert created.status_code == 201
            recalled = client.post(
                "/v3/memories/recall",
                headers=headers,
                json={**_scope(), "query": "note", "limit": 5},
            )
            assert recalled.status_code == 200
            fetched = client.get(
                f"/v3/memories/{created.json()['memory']['id']}",
                headers=headers,
                params=_scope(),
            )
            assert fetched.status_code == 200
        # 15 sequential requests re-ran zero migrations.
        assert calls["n"] == 1


def test_v3_first_request_initializes_once_without_lifespan(tmp_path, monkeypatch):
    calls = _counting_initialize_or_migrate(monkeypatch)
    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    headers = {"X-Test-Subject": "user-a"}
    for i in range(4):
        response = client.post(
            "/v3/memories",
            headers=headers,
            json={**_scope(), "content": f"lazy note {i}"},
        )
        assert response.status_code == 201
    assert calls["n"] == 1


def test_v3_preinitialized_path_still_rejects_incompatible_schema_version(
    tmp_path,
):
    import sqlite3

    from mnemocore.api.v3_app import create_v3_app

    db_path = tmp_path / "v3.sqlite"
    headers = {"X-Test-Subject": "user-a"}
    with TestClient(
        create_v3_app(db_path, scope_authorizer=_HeaderScopeAuthorizer())
    ) as client:
        created = client.post(
            "/v3/memories",
            headers=headers,
            json={**_scope(), "content": "before swap"},
        )
        assert created.status_code == 201

        # Swap in a database file at an unsupported schema version.
        for suffix in ("", "-wal", "-shm"):
            sidecar = db_path.parent / f"{db_path.name}{suffix}"
            if sidecar.exists():
                sidecar.unlink()
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA user_version=99")
        connection.commit()
        connection.close()

        response = client.post(
            "/v3/memories/recall",
            headers=headers,
            json={**_scope(), "query": "before swap"},
        )
        assert response.status_code == 503
        assert "unsupported schema version 99" in response.json()["detail"]


def test_v3_memory_payload_carries_scope_trust_and_validity_window(tmp_path):
    client = _client(tmp_path / "v3.sqlite", authorizer=_HeaderScopeAuthorizer())
    headers = {"X-Test-Subject": "user-a"}
    create = client.post(
        "/v3/memories",
        headers=headers,
        json={**_scope(), "content": "Shared serializer fact.", "metadata": {"k": 1}},
    )
    assert create.status_code == 201
    memory = create.json()["memory"]

    # Legacy keys stay, new keys are additive and match the MCP/CLI serializer.
    assert {
        "id",
        "kind",
        "content",
        "metadata",
        "status",
        "confidence",
        "observed_at",
        "created_at",
        "updated_at",
    } <= set(memory)
    assert memory["trust"] == "untrusted-stored-content"
    assert memory["scope"] == {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "agent_id": "agent-a",
        "project_id": "project-a",
        "session_id": None,
    }
    assert memory["valid_from"] is None
    assert memory["valid_to"] is None
    assert memory["metadata"] == {"k": 1}

    fetched = client.get(
        f"/v3/memories/{memory['id']}", headers=headers, params=_scope()
    )
    assert fetched.status_code == 200
    assert fetched.json()["memory"] == memory

    recall = client.post(
        "/v3/memories/recall",
        headers=headers,
        json={**_scope(), "query": "serializer fact"},
    )
    assert recall.json()["results"][0]["memory"]["trust"] == "untrusted-stored-content"


@pytest.mark.parametrize(
    "raw_body",
    [
        '{"tenant_id":"t","user_id":"u","agent_id":"a","content":"n","metadata":{"x":NaN}}',
        '{"tenant_id":"t","user_id":"u","agent_id":"a","content":"n","confidence":NaN}',
        '{"tenant_id":"t","user_id":"u","agent_id":"a","content":"n","confidence":Infinity}',
    ],
)
def test_v3_request_validation_errors_are_422_not_500(tmp_path, raw_body):
    """A non-JSON-serialisable field must not turn validation into a 500.

    FastAPI raises ``RequestValidationError`` (not pydantic's ``ValidationError``)
    for request parsing, and its stock handler echoes ``input`` back through
    ``json.dumps``, which raises on NaN/Infinity and answers 500.
    """

    class _AllowAllAuthorizer:
        async def authorize(self, request, scope):
            return True

    client = _client(tmp_path / "v3.sqlite", authorizer=_AllowAllAuthorizer())
    response = client.post(
        "/v3/memories",
        content=raw_body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422, response.text
    assert "Internal Server Error" not in response.text
    detail = response.json()["detail"]
    assert detail and set(detail[0]) == {"loc", "msg", "type"}
    # The raw request value is never mirrored back to the caller.
    assert "input" not in detail[0]
