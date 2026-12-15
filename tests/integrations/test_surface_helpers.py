"""Shared CLI/MCP/API/runtime helpers in ``mnemocore._surface``."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mnemocore import _surface
from mnemocore.agent_memory import (
    AgentMemory,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.mcp import v3_stdio

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")


def test_list_all_pages_and_caps(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "s.db", scope=SCOPE) as memory:
        for index in range(7):
            memory.remember(f"fact number {index}", kind=MemoryKind.FACT)
        everything = _surface.list_all_sync(memory, page_size=3)
        assert len(everything) == 7
        assert [r.id for r in everything] == [
            r.id for r in memory.list(status=MemoryStatus.ACTIVE, limit=100)
        ]
        capped = _surface.list_all_sync(memory, max_records=5, page_size=2)
        assert [r.id for r in capped] == [r.id for r in everything[:5]]
        assert _surface.list_all_sync(memory, max_records=0) == []
        assert _surface.list_all_sync(memory, status=MemoryStatus.QUARANTINED) == []


def test_collect_stats_sync_and_async_agree(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    with SyncAgentMemory.open(db, scope=SCOPE) as memory:
        memory.remember("a fact", kind=MemoryKind.FACT)
        second = memory.remember("an observation", kind=MemoryKind.OBSERVATION)
        memory.forget(second.id)
        sync_stats = _surface.collect_stats_sync(memory, SCOPE)

    async def _async_stats() -> dict:
        async with await AgentMemory.open(db, scope=SCOPE) as memory:
            return await _surface.collect_stats(memory, SCOPE)

    assert asyncio.run(_async_stats()) == sync_stats
    assert sync_stats["total"] == 2
    assert sync_stats["by_status"]["active"] == 1
    assert sync_stats["active_by_kind"] == {"fact": 1}
    assert sync_stats["scope"]["tenant_id"] == "t"


def test_validate_identifier_text_rules() -> None:
    assert _surface.validate_identifier_text("  ok  ", "x") == "ok"
    for bad in ("", "   ", "a\x00b", "a" * 1000, 5):
        with pytest.raises(ValueError):
            _surface.validate_identifier_text(bad, "x")
    with pytest.raises(ValueError, match="'model_id' must not be blank"):
        v3_stdio._validate_identifier_text("  ", "model_id")


def test_old_module_names_remain_importable() -> None:
    assert v3_stdio.serialize_record is _surface.serialize_record
    assert v3_stdio.serialize_scope is _surface.serialize_scope
    assert v3_stdio.UNTRUSTED_CONTENT_TRUST_TAG == _surface.UNTRUSTED_CONTENT_TRUST_TAG
