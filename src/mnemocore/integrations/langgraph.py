"""LangGraph-compatible async node adapters without a LangGraph dependency."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .bridge import AgentMemoryBridge, IntegrationError


class LangGraphMemory:
    """Add memory context to a LangGraph state through ordinary async nodes."""

    def __init__(
        self,
        bridge: AgentMemoryBridge,
        *,
        query_key: str = "goal",
        output_key: str = "memory_context",
    ) -> None:
        if not isinstance(query_key, str) or not query_key.strip():
            raise IntegrationError("query_key must be a non-empty string")
        if not isinstance(output_key, str) or not output_key.strip():
            raise IntegrationError("output_key must be a non-empty string")
        self.bridge = bridge
        self.query_key = query_key
        self.output_key = output_key

    async def context_node(self, state: Mapping[str, Any]) -> dict[str, Any]:
        if self.query_key in state and state[self.query_key] is not None:
            query = state[self.query_key]
        elif "query" in state and state["query"] is not None:
            query = state["query"]
        else:
            query = None
        if not isinstance(query, str) or not query.strip():
            raise IntegrationError(
                f"LangGraph state needs a non-empty {self.query_key!r}"
            )
        context = await self.bridge.context(query)
        return {self.output_key: context}

    async def observation_node(self, state: Mapping[str, Any]) -> dict[str, Any]:
        observation = state.get("observation")
        if not isinstance(observation, str) or not observation.strip():
            raise IntegrationError("LangGraph state needs a non-empty 'observation'")
        stored = await self.bridge.observe(observation)
        return {"memory_observation": stored}
