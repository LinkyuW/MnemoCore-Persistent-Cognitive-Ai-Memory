"""Scoped v3 memory API backed only by request-owned SQLite runtimes."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    StorageError,
    ValidationError,
)
from mnemocore.agent_memory.erasure import database_operation_lock
from mnemocore.agent_memory.models import (
    MAX_CONTENT_LENGTH,
    MAX_IDENTIFIER_LENGTH,
    MEMORY_ID_PATTERN,
)
from mnemocore.agent_memory.schema import SCHEMA_VERSION
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.api.scope_authorization import ScopeAuthorizer
from mnemocore.hybrid import HybridMemoryRuntime, RuntimeFactory

router = APIRouter(prefix="/v3/memories", tags=["v3 memories"])

_METADATA_MAX_DEPTH = 3
_METADATA_MAX_ITEMS = 50
_METADATA_MAX_KEY_LENGTH = 64
_METADATA_MAX_STRING_LENGTH = 1000
_METADATA_MAX_TOTAL_BYTES = 16_384
_METADATA_MAX_TOTAL_NODES = 200
_METADATA_INT_MIN = -(1 << 63)
_METADATA_INT_MAX = (1 << 63) - 1
_METADATA_KEY_PATTERN = re.compile(r"\A[a-zA-Z0-9_.-]+\Z")


class _MetadataBudget:
    __slots__ = ("nodes", "estimated_bytes")

    def __init__(self) -> None:
        self.nodes = 0
        self.estimated_bytes = 0

    def consume(self, *, approx_bytes: int) -> None:
        self.nodes += 1
        if self.nodes > _METADATA_MAX_TOTAL_NODES:
            raise ValueError(
                f"Metadata exceeds maximum element count of {_METADATA_MAX_TOTAL_NODES}"
            )
        self.estimated_bytes += approx_bytes
        if self.estimated_bytes > _METADATA_MAX_TOTAL_BYTES:
            raise ValueError(
                f"Metadata exceeds maximum serialized size of {_METADATA_MAX_TOTAL_BYTES} bytes"
            )


def _validate_metadata_value(
    value: Any,
    *,
    path: str,
    depth: int,
    budget: _MetadataBudget | None = None,
) -> None:
    """Validate bounded JSON metadata accepted from the public v3 API."""
    if budget is None:
        budget = _MetadataBudget()
    if depth > _METADATA_MAX_DEPTH:
        raise ValueError(f"Metadata at '{path}' exceeds maximum nesting depth")
    if isinstance(value, str):
        if len(value) > _METADATA_MAX_STRING_LENGTH:
            raise ValueError(f"Metadata value at '{path}' is too long")
        budget.consume(approx_bytes=len(value.encode("utf-8")) + 2)
        return
    if value is None or isinstance(value, bool):
        budget.consume(approx_bytes=5)
        return
    if isinstance(value, int):
        if value < _METADATA_INT_MIN or value > _METADATA_INT_MAX:
            raise ValueError(
                f"Metadata integer at '{path}' is outside 64-bit signed integer range"
            )
        budget.consume(approx_bytes=len(str(value)))
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Metadata value at '{path}' must be finite")
        budget.consume(approx_bytes=len(repr(value)))
        return
    if isinstance(value, list):
        if len(value) > _METADATA_MAX_ITEMS:
            raise ValueError(f"Metadata list at '{path}' is too large")
        budget.consume(approx_bytes=2 + len(value))
        for index, item in enumerate(value):
            _validate_metadata_value(
                item, path=f"{path}[{index}]", depth=depth + 1, budget=budget
            )
        return
    if isinstance(value, dict):
        if len(value) > _METADATA_MAX_ITEMS:
            raise ValueError(f"Metadata object at '{path}' is too large")
        budget.consume(approx_bytes=2 + len(value) * 2)
        for key, item in value.items():
            _validate_metadata_key(key, path=path)
            budget.estimated_bytes += len(key.encode("utf-8")) + 3
            if budget.estimated_bytes > _METADATA_MAX_TOTAL_BYTES:
                raise ValueError(
                    f"Metadata exceeds maximum serialized size of {_METADATA_MAX_TOTAL_BYTES} bytes"
                )
            _validate_metadata_value(
                item, path=f"{path}.{key}", depth=depth + 1, budget=budget
            )
        return
    raise ValueError(f"Metadata value at '{path}' must be JSON-compatible")


def _validate_metadata_key(key: Any, *, path: str) -> None:
    if not isinstance(key, str):
        raise ValueError(f"Metadata key at '{path}' must be a string")
    if len(key) > _METADATA_MAX_KEY_LENGTH:
        raise ValueError(f"Metadata key '{key[:20]}...' is too long")
    if _METADATA_KEY_PATTERN.fullmatch(key) is None:
        raise ValueError(f"Metadata key '{key}' contains invalid characters")
    if key.startswith("_") or key.casefold().startswith("internal_"):
        raise ValueError(f"Metadata key '{key}' is reserved for internal use")


def _validate_memory_id(memory_id: str) -> str:
    if (
        not isinstance(memory_id, str)
        or not memory_id
        or len(memory_id) > MAX_IDENTIFIER_LENGTH
        or MEMORY_ID_PATTERN.fullmatch(memory_id) is None
    ):
        raise ValidationError("memory_id contains invalid characters or invalid length")
    return memory_id


def _validate_scope_identifier(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be blank")
    if len(normalized) > MAX_IDENTIFIER_LENGTH:
        raise ValueError(
            f"{field_name} must be at most {MAX_IDENTIFIER_LENGTH} characters"
        )
    if any(unicodedata.category(character) == "Cc" for character in normalized):
        raise ValueError(f"{field_name} must not contain control characters")
    return normalized


class V3ScopeRequest(BaseModel):
    """Every v3 operation must provide an exact scope; no defaults exist."""

    model_config = ConfigDict(extra="forbid")
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    project_id: str | None = Field(default=None, min_length=1)
    session_id: str | None = Field(default=None, min_length=1)

    @field_validator("tenant_id", "user_id", "agent_id", "project_id", "session_id")
    @classmethod
    def validate_scope_identifiers(
        cls, value: str | None, info: ValidationInfo
    ) -> str | None:
        return _validate_scope_identifier(value, str(info.field_name or "identifier"))

    def scope(self) -> MemoryScope:
        return MemoryScope(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            agent_id=self.agent_id,
            project_id=self.project_id,
            session_id=self.session_id,
        )


class V3RememberRequest(V3ScopeRequest):
    content: str = Field(min_length=1, max_length=MAX_CONTENT_LENGTH)
    kind: MemoryKind = MemoryKind.OBSERVATION
    metadata: dict[str, Any] | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(
        cls, metadata: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if metadata is None:
            return metadata
        if len(metadata) > _METADATA_MAX_ITEMS:
            raise ValueError("Metadata object is too large")
        budget = _MetadataBudget()
        budget.consume(approx_bytes=2 + len(metadata) * 2)
        for key, value in metadata.items():
            _validate_metadata_key(key, path="metadata")
            budget.estimated_bytes += len(key.encode("utf-8")) + 3
            if budget.estimated_bytes > _METADATA_MAX_TOTAL_BYTES:
                raise ValueError(
                    f"Metadata exceeds maximum serialized size of {_METADATA_MAX_TOTAL_BYTES} bytes"
                )
            _validate_metadata_value(value, path=key, depth=1, budget=budget)
        serialized_size = len(
            json.dumps(
                metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        )
        if serialized_size > _METADATA_MAX_TOTAL_BYTES:
            raise ValueError(
                f"Metadata exceeds maximum serialized size of {_METADATA_MAX_TOTAL_BYTES} bytes"
            )
        return metadata


class V3RecallRequest(V3ScopeRequest):
    query: str = Field(min_length=1, max_length=MAX_CONTENT_LENGTH)
    limit: int = Field(default=10, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class V3ForgetRequest(V3ScopeRequest):
    reason: str | None = Field(default=None, min_length=1, max_length=1000)

    @field_validator("reason")
    @classmethod
    def validate_reason_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("reason must not be blank")
        return value


def _sqlite_path(request: Request) -> Path:
    configured = getattr(request.app.state, "v3_sqlite_path", None)
    if configured is None:
        raise RuntimeError("v3 SQLite path is not configured")
    return Path(configured)


async def _authorize(request: Request, scope: MemoryScope) -> None:
    authorizer: ScopeAuthorizer | None = getattr(
        request.app.state, "v3_scope_authorizer", None
    )
    if authorizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="v3 scope authorization is not configured",
        )
    if (await authorizer.authorize(request, scope)) is not True:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="scope is not authorized"
        )


def _memory(record: Any) -> dict[str, Any]:
    return {
        "id": record.id,
        "kind": record.kind.value,
        "content": record.content,
        "metadata": dict(record.metadata),
        "status": record.status.value,
        "confidence": record.confidence,
        "observed_at": record.observed_at.isoformat(),
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
    }


def _validate_ready_schema(path: Path) -> None:
    """Cheap read-only schema-version check for pre-initialised DB paths.

    Runs under the cooperative database operation lock in read-only URI mode
    so a missing file never creates a 0-byte database and concurrent erasure
    or migration operations cannot race with schema validation.
    """
    uri = f"{path.as_uri()}?mode=ro"
    with database_operation_lock(path):
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=10)) as connection:
                row = connection.execute("PRAGMA user_version").fetchone()
        except sqlite3.Error as error:
            raise StorageError(f"schema check failed for {path}: {error}") from error
    if row is None:
        raise StorageError(f"schema check returned no version row for {path}")
    version = row[0]
    if version != SCHEMA_VERSION:
        raise StorageError(
            f"unsupported schema version {version}; expected {SCHEMA_VERSION}"
        )


async def _open(request: Request, scope: MemoryScope):
    """Open a scope-bound runtime, skipping re-migration for ready DB paths.

    Paths initialised once at app lifespan (or by a previous request) skip
    the per-request ``BEGIN IMMEDIATE`` schema initialisation/migration while
    still validating the schema version cheaply off the event loop; unknown
    or missing paths fall back to the full ``RuntimeFactory.open`` path.
    """
    path = _sqlite_path(request)
    cache = getattr(request.app.state, "v3_sqlite_init_cache", None)
    resolved = path.expanduser().resolve()
    if cache is not None and cache.is_ready(resolved) and resolved.exists():
        try:
            await asyncio.to_thread(_validate_ready_schema, resolved)
        except Exception:
            evict = getattr(cache, "evict", None)
            if callable(evict):
                evict(resolved)
            raise
        store = SQLiteMemoryStore(resolved)
        runtime = HybridMemoryRuntime(AgentMemory(store, scope), scope=scope)
        return runtime, runtime
    factory = RuntimeFactory(path)
    runtime = await factory.open(scope=scope)
    if cache is not None:
        cache.mark_ready(resolved)
    return factory, runtime


@router.post("", status_code=status.HTTP_201_CREATED)
async def remember(request: Request, body: V3RememberRequest):
    scope = body.scope()
    await _authorize(request, scope)
    factory, runtime = await _open(request, scope)
    try:
        record = await runtime.remember(
            body.content,
            kind=body.kind,
            metadata=body.metadata,
            confidence=body.confidence,
        )
        return {"scope_key": scope.scope_key, "memory": _memory(record)}
    finally:
        await factory.close()


@router.post("/recall")
async def recall(request: Request, body: V3RecallRequest):
    scope = body.scope()
    await _authorize(request, scope)
    factory, runtime = await _open(request, scope)
    try:
        results = await runtime.recall(scope, body.query, limit=body.limit)
        return {
            "scope_key": scope.scope_key,
            "results": [
                {
                    "memory": _memory(result.memory),
                    "score": result.score,
                    "scoring_version": result.scoring_version,
                    "score_components": dict(result.score_components),
                }
                for result in results
            ],
        }
    finally:
        await factory.close()


@router.get("/{memory_id}")
async def get(memory_id: str, request: Request, scope: V3ScopeRequest = Depends()):
    _validate_memory_id(memory_id)
    exact_scope = scope.scope()
    await _authorize(request, exact_scope)
    factory, runtime = await _open(request, exact_scope)
    try:
        record = await runtime.get(memory_id)
        return {"scope_key": exact_scope.scope_key, "memory": _memory(record)}
    except MemoryNotFoundError as error:
        raise HTTPException(status_code=404, detail="memory not found") from error
    finally:
        await factory.close()


@router.delete("/{memory_id}")
async def forget(memory_id: str, request: Request, scope: V3ForgetRequest = Depends()):
    _validate_memory_id(memory_id)
    exact_scope = scope.scope()
    await _authorize(request, exact_scope)
    factory, runtime = await _open(request, exact_scope)
    try:
        record = await runtime.forget(memory_id, reason=scope.reason)
        return {"scope_key": exact_scope.scope_key, "memory": _memory(record)}
    except MemoryNotFoundError as error:
        raise HTTPException(status_code=404, detail="memory not found") from error
    finally:
        await factory.close()
