"""Authorization boundary for v3 memory scopes.

Authentication integrations implement this port.  They must verify the
request's authenticated credentials authorize the complete supplied scope.
"""

from __future__ import annotations

from typing import Protocol

from fastapi import Request

from mnemocore.agent_memory import MemoryScope


class ScopeAuthorizer(Protocol):
    """Authorize an authenticated request for one exact memory scope.

    Implementations must return the exact boolean ``True`` to allow a request
    (any other value, including truthy non-bools, fails closed with HTTP 403)
    and should compare secrets in constant time across the full ``scope``.
    """

    async def authorize(self, request: Request, scope: MemoryScope) -> bool:
        """Return ``True`` iff credentials on ``request`` grant ``scope``."""
