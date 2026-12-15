"""Standalone composition root for the isolated v3 memory API."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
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

logger = logging.getLogger(__name__)

DEFAULT_MAX_BODY_BYTES = 512 * 1024

# Starlette renamed the 413 status constant in 0.47 while the ``server`` extra
# still allows much older FastAPI/Starlette releases.
_HTTP_413_CONTENT_TOO_LARGE = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)


def _json_safe_loc(loc: Any) -> list[Any]:
    """Return a validation error location that is always JSON serialisable."""
    parts = loc if isinstance(loc, (list, tuple)) else (loc,)
    return [
        part
        if isinstance(part, (str, int)) and not isinstance(part, bool)
        else str(part)
        for part in parts
    ]


_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"cache-control", b"no-store"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
)

_STORAGE_SENSITIVE_PATTERN = re.compile(
    r"(?:[/\\]|[A-Za-z]:|\.db\b|\.sqlite\b|\.lock\b|\.wal\b|\.shm\b|"
    r"\[errno|permission denied|no such file|no such table|disk i/o|"
    r"database is locked|malformed|corrupt|syntax error|operational error|"
    r"unable to open|traceback|\r|\n)",
    re.IGNORECASE,
)

ASGIScope = MutableMapping[str, Any]
ASGIMessage = MutableMapping[str, Any]
ASGIReceive = Callable[[], Awaitable[ASGIMessage]]
ASGISend = Callable[[ASGIMessage], Awaitable[None]]
ASGIApp = Callable[[ASGIScope, ASGIReceive, ASGISend], Awaitable[None]]


def _sanitize_storage_error(exc: StorageError) -> str:
    """Return a safe client-facing message without leaking paths or internals."""
    message = str(exc)
    if (
        exc.__cause__ is not None
        or exc.__context__ is not None
        or not message
        or len(message) > 120
        or _STORAGE_SENSITIVE_PATTERN.search(message) is not None
    ):
        return "storage backend unavailable"
    return message


class _SecurityHeadersMiddleware:
    """Attach defensive HTTP response headers to every API response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: ASGIScope,
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: ASGIMessage) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", ()))
                present = {name.lower() for name, _ in headers}
                for header_name, header_value in _SECURITY_HEADERS:
                    if header_name not in present:
                        headers.append((header_name, header_value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class _BodySizeLimitMiddleware:
    """Reject oversized HTTP request bodies with 413 before JSON parsing."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(
        self,
        scope: ASGIScope,
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers", ())
        content_lengths: list[bytes] = []
        has_transfer_encoding = False
        for name, value in raw_headers:
            lowered = name.lower()
            if lowered == b"content-length":
                content_lengths.append(value)
            elif lowered == b"transfer-encoding":
                has_transfer_encoding = True

        if content_lengths:
            parsed_values: set[int] = set()
            for raw_cl in content_lengths:
                try:
                    decoded = raw_cl.decode("ascii").strip()
                    if not decoded or not decoded.isdigit():
                        raise ValueError("non-digit Content-Length")
                    parsed_values.add(int(decoded))
                except (UnicodeDecodeError, ValueError):
                    response = JSONResponse(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        content={"detail": "invalid Content-Length header"},
                    )
                    await response(scope, receive, send)
                    return
            if len(parsed_values) > 1:
                response = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "conflicting Content-Length headers"},
                )
                await response(scope, receive, send)
                return
            declared_length = next(iter(parsed_values))
            if declared_length > self.max_body_bytes:
                response = JSONResponse(
                    status_code=_HTTP_413_CONTENT_TOO_LARGE,
                    content={"detail": "request body too large"},
                )
                await response(scope, receive, send)
                return

        method = str(scope.get("method", "")).upper()
        if (
            not content_lengths
            and not has_transfer_encoding
            and method in ("GET", "HEAD", "OPTIONS")
        ):
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            chunk = message.get("body", b"")
            if chunk:
                total_bytes += len(chunk)
                if total_bytes > self.max_body_bytes:
                    response = JSONResponse(
                        status_code=_HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "request body too large"},
                    )
                    await response(scope, receive, send)
                    return
                chunks.append(chunk)
            if not message.get("more_body", False):
                break

        buffered = b"".join(chunks)
        replayed = False

        async def replay_receive() -> ASGIMessage:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": buffered,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay_receive, send)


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

    def evict(self, path: Path) -> None:
        with self._lock:
            self._paths.discard(path)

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
        logger.exception("Failed to pre-initialize v3 SQLite store at %s", path)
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
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
) -> FastAPI:
    """Build the standalone MnemoCore HTTP app with zero external infrastructure.

    A deployment must inject an authorizer that binds authenticated credentials
    to the exact requested ``MemoryScope``.  Without one the v3 routes remain
    deliberately unavailable.  The app lifespan initialises/migrates the
    configured SQLite path once at startup; per-request store opens then skip
    re-running migrations for that path while still validating its schema
    version on every request.
    """
    raw_path = str(sqlite_path).strip()
    if raw_path == ":memory:" or raw_path.lower().startswith("file::memory:"):
        raise ValueError(
            "sqlite_path ':memory:' is not supported; provide a persistent SQLite file path"
        )
    if (
        isinstance(max_body_bytes, bool)
        or not isinstance(max_body_bytes, int)
        or max_body_bytes < 1
    ):
        raise ValueError("max_body_bytes must be a positive integer")

    app = FastAPI(title="MnemoCore v3 API", lifespan=_v3_lifespan)
    app.state.v3_sqlite_path = Path(sqlite_path)
    app.state.v3_scope_authorizer = scope_authorizer
    app.state.v3_sqlite_init_cache = SQLiteInitCache()

    app.add_middleware(_BodySizeLimitMiddleware, max_body_bytes=max_body_bytes)
    app.add_middleware(_SecurityHeadersMiddleware)

    @app.exception_handler(AgentMemoryError)
    async def handle_agent_memory_error(
        request: Request, exc: AgentMemoryError
    ) -> JSONResponse:
        if isinstance(exc, StorageError):
            logger.error(
                "StorageError handling %s %s: %s",
                request.method,
                request.url.path,
                exc,
                exc_info=exc,
            )
            detail = _sanitize_storage_error(exc)
        else:
            detail = str(exc)
        return JSONResponse(
            status_code=_agent_memory_error_status_code(exc),
            content={"detail": detail},
        )

    def _validation_details(errors: Any) -> list[dict[str, Any]]:
        # Never echo ``err["input"]``: the stock handler mirrors request body
        # fragments back to the caller, and non-JSON values (NaN, Infinity, lone
        # surrogates) make it raise, turning a 422 into a 500.
        return [
            {
                "loc": _json_safe_loc(err.get("loc", ())),
                "msg": str(err.get("msg", "Validation error")),
                "type": str(err.get("type", "value_error")),
            }
            for err in errors
        ]

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": _validation_details(exc.errors())}
        )

    @app.exception_handler(PydanticValidationError)
    async def handle_pydantic_validation_error(
        _request: Request, exc: PydanticValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": _validation_details(exc.errors())}
        )

    app.include_router(v3_memories_router)
    return app
