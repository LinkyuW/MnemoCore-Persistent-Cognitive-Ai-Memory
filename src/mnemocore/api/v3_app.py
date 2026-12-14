"""Standalone composition root for the isolated v3 memory API."""

from __future__ import annotations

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
from mnemocore.api.routes.v3_memories import router as v3_memories_router
from mnemocore.api.scope_authorization import ScopeAuthorizer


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
    deliberately unavailable.
    """

    app = FastAPI(title="MnemoCore v3 API")
    app.state.v3_sqlite_path = Path(sqlite_path)
    app.state.v3_scope_authorizer = scope_authorizer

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
