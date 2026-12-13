"""Tests for the lightweight pure-stdlib MnemoCore v3 CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

from mnemocore.cli.v3_cli import main


def test_cli_remember_recall_history_stats_json_and_text(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.db"

    # 1. Remember with --db before subcommand and --json
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        [
            "--db",
            str(db_path),
            "--workspace",
            "dev",
            "--json",
            "remember",
            "Redis cache eviction uses allkeys-lru.",
            "--kind",
            "fact",
            "--confidence",
            "0.95",
            "--metadata",
            '{"env":"prod"}',
            "--idempotency-key",
            "redis-lru-1",
        ],
        stdout=out,
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    created = json.loads(out.getvalue())
    mem_id = created["id"]
    assert created["kind"] == "fact"
    assert created["confidence"] == 0.95
    assert created["metadata"] == {"env": "prod"}

    # Idempotent repeat returns the same ID
    out_dup = io.StringIO()
    assert (
        main(
            [
                "remember",
                "Redis cache eviction uses allkeys-lru.",
                "--db",
                str(db_path),
                "--workspace",
                "dev",
                "--json",
                "--kind",
                "fact",
                "--idempotency-key",
                "redis-lru-1",
            ],
            stdout=out_dup,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_dup.getvalue())["id"] == mem_id

    # 2. Recall in JSON and text mode (with --db after subcommand)
    out_recall = io.StringIO()
    assert (
        main(
            [
                "recall",
                "allkeys-lru",
                "--db",
                str(db_path),
                "--workspace",
                "dev",
                "--kind",
                "fact",
                "--limit",
                "5",
                "--json",
            ],
            stdout=out_recall,
            stderr=io.StringIO(),
        )
        == 0
    )
    recalled = json.loads(out_recall.getvalue())
    assert recalled["count"] == 1
    assert recalled["results"][0]["id"] == mem_id

    out_recall_text = io.StringIO()
    assert (
        main(
            [
                "recall",
                "allkeys-lru",
                "--db",
                str(db_path),
                "--workspace",
                "dev",
            ],
            stdout=out_recall_text,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert mem_id in out_recall_text.getvalue()
    assert "allkeys-lru" in out_recall_text.getvalue()

    # 3. Scope isolation check
    out_other = io.StringIO()
    assert (
        main(
            [
                "recall",
                "allkeys-lru",
                "--db",
                str(db_path),
                "--workspace",
                "other",
                "--json",
            ],
            stdout=out_other,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_other.getvalue())["count"] == 0

    # 4. History
    out_hist = io.StringIO()
    assert (
        main(
            [
                "history",
                mem_id,
                "--db",
                str(db_path),
                "--workspace",
                "dev",
                "--json",
            ],
            stdout=out_hist,
            stderr=io.StringIO(),
        )
        == 0
    )
    hist = json.loads(out_hist.getvalue())
    assert hist["memory_id"] == mem_id
    assert hist["count"] >= 1
    assert hist["history"][0]["action"] == "remembered"

    # 5. Stats (JSON + text)
    out_stats = io.StringIO()
    assert (
        main(
            ["stats", "--db", str(db_path), "--workspace", "dev", "--json"],
            stdout=out_stats,
            stderr=io.StringIO(),
        )
        == 0
    )
    stats = json.loads(out_stats.getvalue())
    assert stats["total"] == 1
    assert stats["by_status"]["active"] == 1
    assert stats["active_by_kind"]["fact"] == 1

    out_stats_text = io.StringIO()
    assert (
        main(
            ["stats", "--db", str(db_path), "--workspace", "dev"],
            stdout=out_stats_text,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert "Total records: 1" in out_stats_text.getvalue()


def test_cli_error_handling(tmp_path: Path) -> None:
    db_path = tmp_path / "err.db"

    err_meta = io.StringIO()
    assert (
        main(
            ["remember", "bad meta", "--db", str(db_path), "--metadata", "[1,2]"],
            stdout=io.StringIO(),
            stderr=err_meta,
        )
        == 1
    )
    assert "Error:" in err_meta.getvalue()

    err_hist = io.StringIO()
    assert (
        main(
            ["history", "nonexistent-id", "--db", str(db_path)],
            stdout=io.StringIO(),
            stderr=err_hist,
        )
        == 1
    )
    assert "Error:" in err_hist.getvalue()

    err_limit = io.StringIO()
    assert (
        main(
            ["recall", "anything", "--db", str(db_path), "--limit", "0"],
            stdout=io.StringIO(),
            stderr=err_limit,
        )
        == 1
    )
    assert "Error:" in err_limit.getvalue()


def test_cli_mcp_subcommand_delegates_to_v3_stdio(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_mcp.db"
    req = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8")
        + b"\n"
    )

    mcp_out_ro = io.BytesIO()
    assert (
        main(
            ["mcp", "--db", str(db_path), "--workspace", "w1"],
            mcp_stdin=io.BytesIO(req),
            mcp_stdout=mcp_out_ro,
        )
        == 0
    )
    tools_ro = {
        t["name"]
        for t in json.loads(mcp_out_ro.getvalue().decode("utf-8"))["result"]["tools"]
    }
    assert tools_ro == {"memory_search", "memory_get", "memory_history", "memory_stats"}

    mcp_out_rw = io.BytesIO()
    assert (
        main(
            ["mcp", "--db", str(db_path), "--workspace", "w1", "--allow-write"],
            mcp_stdin=io.BytesIO(req),
            mcp_stdout=mcp_out_rw,
        )
        == 0
    )
    tools_rw = {
        t["name"]
        for t in json.loads(mcp_out_rw.getvalue().decode("utf-8"))["result"]["tools"]
    }
    assert tools_rw == {
        "memory_search",
        "memory_get",
        "memory_history",
        "memory_stats",
        "memory_remember",
        "memory_forget",
    }
