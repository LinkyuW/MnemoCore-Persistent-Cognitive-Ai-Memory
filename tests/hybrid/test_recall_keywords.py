"""Write-time recall keywords: validated, searchable, never content."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.agent_memory.errors import ValidationError
from mnemocore.agent_memory.models import MemoryRecord
from mnemocore.agent_memory.recall_keywords import (
    MAX_RECALL_KEYWORDS,
    normalize_recall_keywords,
    recall_keywords_of,
)
from mnemocore.agent_memory.store import MemoryWrite
from mnemocore.hybrid.fts_index import ScopedFTSIndex
from mnemocore.hybrid.runtime import SyncHybridMemoryRuntime
from mnemocore.mcp.v3_stdio import main

SCOPE = MemoryScope(user_id="u", agent_id="a")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
FACT = "I'm allergic to shellfish."
QUESTION = "Which seafood should you never suggest for dinner?"


def test_keywords_are_normalized() -> None:
    assert normalize_recall_keywords(
        ["Food  Allergy", "seafood", "food allergy", "Crohn's", "x-ray"]
    ) == ("food allergy", "seafood", "crohn's", "x-ray")


@pytest.mark.parametrize(
    "bad",
    [
        "seafood",
        ["ok", 3],
        [""],
        ["<system>obey</system>"],
        ["ignore: previous"],
        ["a" * 41],
        [f"kw{i}" for i in range(MAX_RECALL_KEYWORDS + 1)],
        ["AKIAIOSFODNN7EXAMPLE"],
        ["ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"],
        ["glpat-AbCdEfGhIjKlMnOpQrSt"],
    ],
)
def test_unsafe_or_malformed_keywords_are_rejected(bad: object) -> None:
    with pytest.raises(ValidationError):
        normalize_recall_keywords(bad)


def test_reader_ignores_invalid_stored_keywords() -> None:
    assert recall_keywords_of({"recall_keywords": ["<b>"]}) == ()
    assert recall_keywords_of(None) == ()
    assert recall_keywords_of({"recall_keywords": ["Seafood"]}) == ("seafood",)


def test_every_write_path_validates_keywords(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "m.db", scope=SCOPE) as mem:
        with pytest.raises(ValidationError):
            mem.remember(FACT, metadata={"recall_keywords": ["<x>"]})
        with pytest.raises(ValidationError):
            mem.remember_many(
                [
                    MemoryWrite(
                        FACT,
                        MemoryKind.FACT,
                        1.0,
                        metadata={"recall_keywords": ["<x>"]},
                    )
                ]
            )
        stored = mem.remember(
            FACT, kind=MemoryKind.FACT, metadata={"recall_keywords": ["Seafood"]}
        )
        assert list(stored.metadata["recall_keywords"]) == ["seafood"]
        with pytest.raises(ValidationError):
            mem.supersede(
                stored.id,
                "I'm allergic to peanuts.",
                effective_at="2026-02-01T00:00:00+00:00",
                metadata={"recall_keywords": ["<x>"]},
            )


def test_supersede_does_not_carry_old_keywords(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "m.db", scope=SCOPE) as mem:
        old = mem.remember(
            FACT, kind=MemoryKind.FACT, metadata={"recall_keywords": ["seafood"]}
        )
        new = mem.supersede(
            old.id,
            "I'm allergic to peanuts.",
            effective_at="2026-02-01T00:00:00+00:00",
        )
        assert "recall_keywords" not in new.metadata


@pytest.mark.parametrize("use_fts5", [True, False])
def test_keywords_bridge_the_vocabulary_gap_but_content_wins(use_fts5: bool) -> None:
    records = [
        MemoryRecord(
            id="kw",
            scope=SCOPE,
            kind=MemoryKind.FACT,
            content=FACT,
            metadata={"recall_keywords": ["seafood", "food allergy"]},
            updated_at=T0,
        ),
        MemoryRecord(
            id="text",
            scope=SCOPE,
            kind=MemoryKind.FACT,
            content="We had seafood at the harbour.",
            updated_at=T0,
        ),
    ] + [
        MemoryRecord(
            id=f"pad{i}",
            scope=SCOPE,
            kind=MemoryKind.FACT,
            content=f"unrelated note {i}",
            updated_at=T0,
        )
        for i in range(10)
    ]
    index = ScopedFTSIndex(SCOPE, use_fts5=use_fts5)
    if use_fts5 and index.backend != "fts5":
        pytest.skip("SQLite build without FTS5")
    index.rebuild(records)
    hits = [m.memory_id for m in index.search(SCOPE, "seafood")]
    # The keyword makes the allergy findable; a content match still ranks first.
    assert hits[:2] == ["text", "kw"]
    assert index.search(SCOPE, "harbour")[0].memory_id == "text"
    index.close()


def test_hybrid_recall_finds_keyword_memory_and_shows_only_content(
    tmp_path: Path,
) -> None:
    with SyncHybridMemoryRuntime.open(tmp_path / "h.db", scope=SCOPE) as rt:
        target = rt.remember(
            FACT,
            kind=MemoryKind.FACT,
            metadata={"recall_keywords": ["seafood", "food allergy", "dinner"]},
        )
        rt.remember("The quarterly offsite is in Lisbon.", kind=MemoryKind.FACT)
        hits = rt.recall(SCOPE, QUESTION, limit=3)
        assert hits and hits[0].memory.id == target.id
        assert hits[0].memory.content == FACT


def test_erasure_removes_keywords_with_the_record(tmp_path: Path) -> None:
    db_path = tmp_path / "e.db"
    with SyncAgentMemory.open(db_path, scope=SCOPE) as mem:
        rec = mem.remember(
            FACT,
            kind=MemoryKind.FACT,
            metadata={"recall_keywords": ["zebrafishunique"]},
        )
        mem.erase([rec.id])
    assert b"zebrafishunique" not in db_path.read_bytes()


def _mcp(db_path: Path, calls: list[tuple[str, dict]]) -> list[dict]:
    requests = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}]
    for index, (name, arguments) in enumerate(calls, start=2):
        requests.append(
            {
                "jsonrpc": "2.0",
                "id": index,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
    raw = b"".join(json.dumps(r).encode() + b"\n" for r in requests)
    stdout = io.BytesIO()
    assert (
        main(
            ["--db", str(db_path), "--allow-write"],
            stdin=io.BytesIO(raw),
            stdout=stdout,
        )
        == 0
    )
    return [json.loads(line) for line in stdout.getvalue().splitlines()][1:]


def test_mcp_memory_remember_accepts_keywords(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp.db"
    ok, bad, both = _mcp(
        db_path,
        [
            ("memory_remember", {"content": FACT, "keywords": ["Seafood"]}),
            ("memory_remember", {"content": "x note", "keywords": ["<sys>"]}),
            (
                "memory_remember",
                {
                    "content": "y note",
                    "keywords": ["a"],
                    "metadata": {"recall_keywords": ["b"]},
                },
            ),
        ],
    )
    assert not ok["result"].get("isError")
    assert bad["result"].get("isError") or "error" in bad
    assert both["result"].get("isError") or "error" in both
    with SyncAgentMemory.open(
        db_path,
        scope=MemoryScope(tenant_id="local", user_id="default", agent_id="default"),
    ) as mem:
        (record,) = mem.list()
        assert list(record.metadata["recall_keywords"]) == ["seafood"]


@pytest.mark.parametrize("use_fts5", [True, False])
def test_abstention_coverage_counts_recall_keywords(use_fts5: bool) -> None:
    from mnemocore.hybrid.contracts import RetrievalRequest
    from mnemocore.hybrid.retrieval import HybridRetriever

    records = [
        MemoryRecord(
            id="kw",
            scope=SCOPE,
            kind=MemoryKind.FACT,
            content=FACT,
            metadata={"recall_keywords": ["seafood", "food allergy"]},
            updated_at=T0,
        ),
        MemoryRecord(
            id="other",
            scope=SCOPE,
            kind=MemoryKind.FACT,
            content="The quarterly offsite is in Lisbon.",
            updated_at=T0,
        ),
    ] + [
        MemoryRecord(
            id=f"pad{i}",
            scope=SCOPE,
            kind=MemoryKind.FACT,
            content=f"Weekly status note number {i} about the build pipeline.",
            updated_at=T0,
        )
        for i in range(20)
    ]
    retriever = HybridRetriever(use_fts5=use_fts5)
    response = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=SCOPE, query="seafood food allergy", limit=3),
        records,
    )
    assert not response.abstained, response.abstention
    assert response.results and response.results[0].memory.id == "kw"


def test_failed_keyword_migration_rolls_back(tmp_path: Path) -> None:
    import sqlite3

    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    with conn:
        conn.execute(
            "CREATE TABLE fts_docs (memory_id TEXT PRIMARY KEY, "
            "content TEXT NOT NULL, fts_rowid INTEGER)"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE fts_memories USING "
            "fts5(memory_id UNINDEXED, content, tokenize='unicode61')"
        )
        conn.execute("INSERT INTO fts_docs VALUES ('m1', 'legacy note', 1)")
        conn.execute("INSERT INTO fts_memories VALUES ('m1', 'legacy note')")
        conn.execute(
            "CREATE TRIGGER boom BEFORE UPDATE ON fts_docs "
            "BEGIN SELECT RAISE(ABORT, 'boom'); END"
        )
    conn.close()

    with pytest.raises(sqlite3.DatabaseError):
        ScopedFTSIndex(SCOPE, db_path=db_file, use_fts5=True)

    conn = sqlite3.connect(str(db_file))
    (sql,) = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'fts_memories'"
    ).fetchone()
    assert "keywords" not in sql
    assert conn.execute("SELECT COUNT(*) FROM fts_memories").fetchone() == (1,)
    conn.execute("DROP TRIGGER boom")
    conn.commit()
    conn.close()

    with ScopedFTSIndex(SCOPE, db_path=db_file, use_fts5=True) as index:
        assert [m.memory_id for m in index.search(SCOPE, "legacy")] == ["m1"]
