import json
from dataclasses import dataclass

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryReceipt, MemoryScope
from mnemocore.integrations import (
    AgentMemoryBridge,
    CrewAIMemoryTools,
    IntegrationPolicy,
    LangGraphMemory,
    MCPMemoryTools,
    OpenClawMemory,
    create_mcp_server,
)
from mnemocore.integrations.mcp import _json_safe


@dataclass
class FakeAsyncMemory:
    async def compile_context(self, query, *, token_budget, include_ancestors):
        return {
            "query": query,
            "token_budget": token_budget,
            "include_ancestors": include_ancestors,
            "text": f"memory for {query}",
        }

    async def remember(self, content, *, kind):
        return {"content": content, "kind": kind.value}


@dataclass
class FakeSyncMemory:
    def compile_context(self, query, *, token_budget, include_ancestors):
        return {"query": query, "token_budget": token_budget}

    def remember(self, content, *, kind):
        return {"content": content, "kind": kind.value}


@pytest.mark.asyncio
async def test_bridge_enforces_one_policy_for_context_and_writes():
    bridge = AgentMemoryBridge(
        FakeAsyncMemory(),
        policy=IntegrationPolicy(max_context_tokens=64, include_ancestors=False),
    )

    context = await bridge.context("fix retrieval")
    stored = await bridge.remember("observed failure")

    assert context["token_budget"] == 64
    assert context["include_ancestors"] is False
    assert stored["kind"] == "observation"


@pytest.mark.asyncio
async def test_langgraph_and_openclaw_return_framework_native_dicts():
    bridge = AgentMemoryBridge(FakeAsyncMemory())

    graph_update = await LangGraphMemory(bridge).context_node(
        {"goal": "plan migration"}
    )
    openclaw_update = await OpenClawMemory(bridge).before_turn(
        {"goal": "plan migration"}
    )

    assert graph_update["memory_context"]["query"] == "plan migration"
    assert openclaw_update["memory_context"]["query"] == "plan migration"


def test_crewai_tools_are_plain_sync_callables_with_bounded_context():
    tools = CrewAIMemoryTools(FakeSyncMemory(), max_context_tokens=32)

    context = tools.recall("ship release")
    stored = tools.remember("release passed", kind="observation")

    assert context["token_budget"] == 32
    assert stored["kind"] == "observation"


@pytest.mark.asyncio
async def test_mcp_tools_expose_small_allowlisted_surface():
    tools = MCPMemoryTools(AgentMemoryBridge(FakeAsyncMemory()))

    context = await tools.memory_recall("MCP contract")
    stored = await tools.memory_remember("MCP memory")

    assert context["query"] == "MCP contract"
    assert stored["kind"] == "observation"
    assert tools.allowed_tools == frozenset({"memory_recall", "memory_remember"})


def test_mcp_server_factory_is_lazy_and_constructible():
    pytest.importorskip("mcp")

    server = create_mcp_server(FakeAsyncMemory(), name="Test Memory")

    assert server is not None


def test_mcp_json_safe_handles_frozen_receipts():
    receipt = MemoryReceipt(
        memory_id="memory-1",
        scope=MemoryScope(user_id="robin", agent_id="codex"),
        kind=MemoryKind.PREFERENCE,
        score=1.0,
        score_components={"bm25": 1.0},
        reason="policy match",
        evidence_ids=("event-1",),
        estimated_tokens=3,
    )

    safe = _json_safe(receipt)

    assert safe["memory_id"] == "memory-1"
    assert safe["scope"]["user_id"] == "robin"
    assert safe["score_components"] == {"bm25": 1.0}


def _real_scope() -> MemoryScope:
    return MemoryScope(
        tenant_id="integ", user_id="robin", agent_id="codex", project_id="real-client"
    )


def _pack_items(pack):
    return pack.core + pack.working + pack.episodic + pack.semantic + pack.procedural


@pytest.mark.asyncio
async def test_bridge_real_client_roundtrip(tmp_path):
    """P2-20: AgentMemoryBridge calls through a real AgentMemory on a tmp SQLite DB."""
    from mnemocore.agent_memory import AgentMemory

    db_path = tmp_path / "bridge-real.db"
    async with await AgentMemory.open(db_path, scope=_real_scope()) as mem:
        bridge = AgentMemoryBridge(
            mem,
            policy=IntegrationPolicy(max_context_tokens=200, include_ancestors=False),
        )
        rec = await bridge.remember("Zephyr quota limit is 42 per hour", kind="fact")
        assert rec.kind is MemoryKind.FACT
        assert rec.content.startswith("Zephyr quota")

        pack = await bridge.context("zephyr quota")
        assert pack.query == "zephyr quota"
        assert pack.token_budget == 200
        items = _pack_items(pack)
        assert any(
            "Zephyr quota limit is 42 per hour" in item.content
            and item.receipt.memory_id == rec.id
            for item in items
        )

        # The write really persisted to the SQLite file.
        hits = await mem.recall("zephyr quota")
        assert rec.id in {h.memory.id for h in hits}


@pytest.mark.asyncio
async def test_langgraph_real_client_nodes(tmp_path):
    """P2-20: LangGraphMemory nodes run against a real client-backed bridge."""
    from mnemocore.agent_memory import AgentMemory

    db_path = tmp_path / "langgraph-real.db"
    async with await AgentMemory.open(db_path, scope=_real_scope()) as mem:
        await mem.remember("Zephyr quota limit is 42 per hour", kind=MemoryKind.FACT)
        graph = LangGraphMemory(AgentMemoryBridge(mem))

        update = await graph.context_node({"goal": "zephyr quota"})
        pack = update["memory_context"]
        assert pack.query == "zephyr quota"
        assert any(
            "Zephyr quota limit is 42 per hour" in item.content
            for item in _pack_items(pack)
        )

        obs_update = await graph.observation_node(
            {"observation": "zephyr throttled once"}
        )
        stored = obs_update["memory_observation"]
        assert stored.kind is MemoryKind.OBSERVATION
        hits = await mem.recall("zephyr throttled")
        assert stored.id in {h.memory.id for h in hits}


@pytest.mark.asyncio
async def test_openclaw_real_client_hooks(tmp_path):
    """P2-20: OpenClawMemory turn hooks run against a real client-backed bridge."""
    from mnemocore.agent_memory import AgentMemory

    db_path = tmp_path / "openclaw-real.db"
    async with await AgentMemory.open(db_path, scope=_real_scope()) as mem:
        await mem.remember("Zephyr quota limit is 42 per hour", kind=MemoryKind.FACT)
        hooks = OpenClawMemory(AgentMemoryBridge(mem))

        before = await hooks.before_turn({"goal": "zephyr quota"})
        pack = before["memory_context"]
        assert any(
            "Zephyr quota limit is 42 per hour" in item.content
            for item in _pack_items(pack)
        )

        after = await hooks.after_turn({"observation": "zephyr throttled once"})
        stored = after["memory_observation"]
        assert stored.kind is MemoryKind.OBSERVATION
        hits = await mem.recall("zephyr throttled")
        assert stored.id in {h.memory.id for h in hits}


def test_crewai_real_client_tools(tmp_path):
    """P2-20: CrewAIMemoryTools call through a real SyncAgentMemory on a tmp SQLite DB."""
    from mnemocore.agent_memory import SyncAgentMemory

    db_path = tmp_path / "crewai-real.db"
    with SyncAgentMemory.open(db_path, scope=_real_scope()) as mem:
        mem.remember("Zephyr quota limit is 42 per hour", kind=MemoryKind.FACT)
        tools = CrewAIMemoryTools(mem, max_context_tokens=200)

        pack = tools.recall("zephyr quota")
        assert pack.token_budget == 200
        assert any(
            "Zephyr quota limit is 42 per hour" in item.content
            for item in _pack_items(pack)
        )

        stored = tools.remember("zephyr throttled once", kind="observation")
        assert stored.kind is MemoryKind.OBSERVATION
        hits = mem.recall("zephyr throttled")
        assert stored.id in {h.memory.id for h in hits}


@pytest.mark.asyncio
async def test_mcp_tools_real_client(tmp_path):
    """P2-20: MCPMemoryTools call through a real client-backed bridge."""
    from mnemocore.agent_memory import AgentMemory

    db_path = tmp_path / "mcp-tools-real.db"
    async with await AgentMemory.open(db_path, scope=_real_scope()) as mem:
        await mem.remember("Zephyr quota limit is 42 per hour", kind=MemoryKind.FACT)
        tools = MCPMemoryTools(AgentMemoryBridge(mem))

        recalled = await tools.memory_recall("zephyr quota")
        assert recalled["query"] == "zephyr quota"
        recalled_text = json.dumps(recalled)
        assert "Zephyr quota limit is 42 per hour" in recalled_text

        stored = await tools.memory_remember("zephyr mcp fact", kind="fact")
        assert stored["content"] == "zephyr mcp fact"
        assert str(stored["kind"]) == "fact" or stored["kind"] == "fact"
        hits = await mem.recall("zephyr mcp fact")
        assert stored["id"] in {h.memory.id for h in hits}
