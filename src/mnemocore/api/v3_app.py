"""Standalone composition root for the isolated v3 memory API."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError as PydanticValidationError

from mnemocore.agent_memory.errors import (
    AgentMemoryError,
    MemoryConflictError,
    MemoryNotFoundError,
    ScopeError,
    StorageError,
    ValidationError,
)
from mnemocore.agent_memory.sqlite_store import SQLiteMemoryStore
from mnemocore.api.routes.v3_memories import router as v3_memories_router
from mnemocore.api.scope_authorization import ScopeAuthorizer


class SQLiteInitCache:
    """Thread-safe record of resolved DB paths already initialised/migrated.

    Schema initialisation takes a ``BEGIN IMMEDIATE`` write lock plus a full
    fingerprint validation on every call, which dominated per-request cost when
    each request re-opened the store. The app lifespan initialises the
    configured path once at startup and marks it here; requests then skip
    re-running migrations for marked paths while still validating the schema
    version cheaply on every request.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paths: set[Path] = set()

    def is_ready(self, path: Path) -> bool:
        with self._lock:
            return path in self._paths

    def mark_ready(self, path: Path) -> None:
        with self._lock:
            self._paths.add(path)

    def clear(self) -> None:
        with self._lock:
            self._paths.clear()


@asynccontextmanager
async def _v3_lifespan(app: FastAPI) -> AsyncIterator[None]:
    cache: SQLiteInitCache = app.state.v3_sqlite_init_cache
    path = Path(app.state.v3_sqlite_path).expanduser().resolve()
    try:
        store = await SQLiteMemoryStore.open(path)
        await store.close()
        cache.mark_ready(path)
    except Exception:
        # Leave the path unmarked: requests fall back to the full
        # initialise-or-migrate path and surface the original error.
        pass
    try:
        yield
    finally:
        cache.clear()


def _agent_memory_error_status_code(error: AgentMemoryError) -> int:
    if isinstance(error, MemoryNotFoundError):
        return status.HTTP_404_NOT_FOUND
    if isinstance(error, MemoryConflictError):
        return status.HTTP_409_CONFLICT
    if isinstance(error, (ScopeError, ValidationError)):
        return 422
    if isinstance(error, StorageError):
        return status.HTTP_503_SERVICE_UNAVAILABLE
    return status.HTTP_400_BAD_REQUEST


def create_v3_app(
    sqlite_path: str | Path,
    *,
    scope_authorizer: ScopeAuthorizer | None = None,
) -> FastAPI:
    """Build the v3-only app without starting legacy HAIM infrastructure.

    A deployment must inject an authorizer that binds authenticated credentials
    to the exact requested ``MemoryScope``.  Without one the v3 routes remain
    deliberately unavailable.  The app lifespan initialises/migrates the
    configured SQLite path once at startup; per-request store opens then skip
    re-running migrations for that path while still validating its schema
    version on every request.
    """

    app = FastAPI(title="MnemoCore v3 API", lifespan=_v3_lifespan)
    app.state.v3_sqlite_path = Path(sqlite_path)
    app.state.v3_scope_authorizer = scope_authorizer
    app.state.v3_sqlite_init_cache = SQLiteInitCache()

    @app.exception_handler(AgentMemoryError)
    async def handle_agent_memory_error(
        _request: Request, exc: AgentMemoryError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=_agent_memory_error_status_code(exc),
            content={"detail": str(exc)},
        )

    @app.exception_handler(PydanticValidationError)
    async def handle_pydantic_validation_error(
        _request: Request, exc: PydanticValidationError
    ) -> JSONResponse:
        details = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Validation error")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    app.include_router(v3_memories_router)
    return app
