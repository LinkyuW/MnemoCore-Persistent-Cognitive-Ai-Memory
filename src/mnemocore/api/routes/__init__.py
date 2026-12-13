"""API routes package exposing only the scoped v3 memory router."""

from .v3_memories import router as v3_memories_router

__all__ = ["v3_memories_router"]
