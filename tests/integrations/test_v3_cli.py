"""Tests for the lightweight pure-stdlib MnemoCore v3 CLI."""

from __future__ import annotations

import io
import json
import os
import stat
from pathlib import Path

import pytest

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
    assert tools_ro == {
        "memory_search",
        "memory_get",
        "memory_history",
        "memory_stats",
        "memory_verify",
        "memory_manifest",
        "memory_blocks_list",
    }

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
        "memory_verify",
        "memory_manifest",
        "memory_blocks_list",
        "memory_remember",
        "memory_forget",
        "memory_record_outcome",
        "memory_block_append",
        "memory_block_replace",
    }


def test_cli_verify_manifest_blocks_export_import(tmp_path: Path) -> None:
    src_db = tmp_path / "src.db"
    dst_db = tmp_path / "dst.db"
    bundle_file = tmp_path / "bundle.json"

    out_rem = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(src_db),
                "--json",
                "remember",
                "Keep WAL mode enabled.",
            ],
            stdout=out_rem,
            stderr=io.StringIO(),
        )
        == 0
    )

    out_blk_set = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(src_db),
                "--json",
                "blocks",
                "set",
                "rules",
                "Run pytest first.",
                "--description",
                "ci rule",
            ],
            stdout=out_blk_set,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_blk_set.getvalue())["version"] == 1

    out_blk_app = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(src_db),
                "--json",
                "blocks",
                "append",
                "rules",
                "Verify chain.",
                "--expected-version",
                "1",
            ],
            stdout=out_blk_app,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_blk_app.getvalue())["version"] == 2

    out_blk_list = io.StringIO()
    assert (
        main(
            ["--db", str(src_db), "--json", "blocks", "list"],
            stdout=out_blk_list,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_blk_list.getvalue())["blocks"][0]["value"] == (
        "Run pytest first.\nVerify chain."
    )

    out_verify = io.StringIO()
    assert (
        main(
            ["--db", str(src_db), "--json", "verify"],
            stdout=out_verify,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_verify.getvalue())["valid"] is True

    out_manifest = io.StringIO()
    assert (
        main(
            ["--db", str(src_db), "--json", "manifest"],
            stdout=out_manifest,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_manifest.getvalue())["format"] == "mnemocore-manifest-1"

    out_export = io.StringIO()
    assert (
        main(
            ["--db", str(src_db), "--json", "export", "--output", str(bundle_file)],
            stdout=out_export,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_export.getvalue())["memories"] == 1

    out_import = io.StringIO()
    assert (
        main(
            ["--db", str(dst_db), "--json", "import", str(bundle_file)],
            stdout=out_import,
            stderr=io.StringIO(),
        )
        == 0
    )
    rep = json.loads(out_import.getvalue())
    assert rep["imported"] == 1
    assert rep["blocks_imported"] == 1


def test_cli_export_import_signing_rescope_and_secret_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    src_db = tmp_path / "cli_sec_src.db"
    dst_db = tmp_path / "cli_sec_dst.db"
    rescope_db = tmp_path / "cli_rescope_dst.db"
    bundle_file = tmp_path / "signed_bundle.json"

    secret_token = "sk-" + "proj-" + ("AbCdEfGh1234567890" * 2)

    assert (
        main(
            [
                "--db",
                str(src_db),
                "--workspace",
                "proj-a",
                "remember",
                f"Accidental secret {secret_token}",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )

    # Default export blocks secrets (M1).
    err_secret = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(src_db),
                "--workspace",
                "proj-a",
                "export",
                "--output",
                str(bundle_file),
            ],
            stdout=io.StringIO(),
            stderr=err_secret,
        )
        == 1
    )
    assert not bundle_file.exists()

    # Clean signed export in proj-a.
    clean_db = tmp_path / "cli_clean_src.db"
    assert (
        main(
            [
                "--db",
                str(clean_db),
                "--workspace",
                "proj-a",
                "remember",
                "Clean signed architectural note.",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    monkeypatch.setenv("MNEMOCORE_TEST_HMAC_KEY", "cli-test-signing-key")
    assert (
        main(
            [
                "--db",
                str(clean_db),
                "--workspace",
                "proj-a",
                "--json",
                "export",
                "--output",
                str(bundle_file),
                "--signing-key-env",
                "MNEMOCORE_TEST_HMAC_KEY",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    assert bundle_file.exists()
    if os.name != "nt":
        assert stat.S_IMODE(bundle_file.stat().st_mode) == 0o600

    # Wrong signing key fails (M3).
    monkeypatch.setenv("MNEMOCORE_BAD_HMAC_KEY", "wrong-key")
    assert (
        main(
            [
                "--db",
                str(dst_db),
                "--workspace",
                "proj-a",
                "import",
                str(bundle_file),
                "--signing-key-env",
                "MNEMOCORE_BAD_HMAC_KEY",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 1
    )

    # Cross-scope import fails by default (M2), succeeds with --allow-rescope.
    assert (
        main(
            [
                "--db",
                str(rescope_db),
                "--workspace",
                "proj-b",
                "import",
                str(bundle_file),
                "--signing-key-env",
                "MNEMOCORE_TEST_HMAC_KEY",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 1
    )
    out_rescope = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(rescope_db),
                "--workspace",
                "proj-b",
                "--json",
                "import",
                str(bundle_file),
                "--allow-rescope",
                "--signing-key-env",
                "MNEMOCORE_TEST_HMAC_KEY",
            ],
            stdout=out_rescope,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_rescope.getvalue())["imported"] == 1
