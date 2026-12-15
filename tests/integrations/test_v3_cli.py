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
        "memory_compile_cache_context",
        "memory_trace_downstream",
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
        "memory_compile_cache_context",
        "memory_trace_downstream",
        "memory_remember",
        "memory_forget",
        "memory_quarantine",
        "memory_restore",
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
    verify_payload = json.loads(out_verify.getvalue())
    assert verify_payload["chain"]["valid"] is True
    assert verify_payload["commitments"]["valid"] is True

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


def test_cli_compile_context_quarantine_restore_and_trace_downstream(
    tmp_path: Path,
) -> None:
    from mnemocore.agent_memory import (
        MemoryKind,
        MemoryScope,
        SourceTrust,
        SyncAgentMemory,
    )

    db_path = tmp_path / "cli_v6.db"
    scope = MemoryScope(
        tenant_id="local",
        user_id="default",
        agent_id="default",
        project_id="proj-v6",
    )
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        mem.upsert_block("rules", "Always run pytest before merge.")
        # No caller-supplied provenance (rejected since P1-1); a source without
        # provenance fails closed to EXTERNAL_UNTRUSTED in derive_provenance.
        src = mem.remember(
            "External vendor outage report at 09:00 UTC.",
            kind=MemoryKind.FACT,
        )
        derived = mem.remember_derived(
            "Summary: external outage reported at 09:00 UTC.",
            source_memory_ids=[src.id],
            requested_trust=SourceTrust.USER_DIRECT,
        )
        assert derived.metadata["provenance"]["source_trust"] == "external_untrusted"

    # compile-context --query --json
    out_ctx = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--workspace",
                "proj-v6",
                "--json",
                "compile-context",
                "--query",
                "vendor outage",
            ],
            stdout=out_ctx,
            stderr=io.StringIO(),
        )
        == 0
    )
    ctx_payload = json.loads(out_ctx.getvalue())
    assert ctx_payload["pinned_block_count"] == 1
    assert ctx_payload["observation_count"] == 2
    assert "<!-- mnemocore:cache-breakpoint -->" in ctx_payload["full_prompt"]

    # trace-downstream --json
    out_trace = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--workspace",
                "proj-v6",
                "--json",
                "trace-downstream",
                src.id,
            ],
            stdout=out_trace,
            stderr=io.StringIO(),
        )
        == 0
    )
    trace_payload = json.loads(out_trace.getvalue())
    assert trace_payload["affected_ids"] == [derived.id]
    assert trace_payload["depth_by_id"][derived.id] == 1

    # quarantine -> excluded from compile-context & recall -> restore -> visible again
    out_q = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--workspace",
                "proj-v6",
                "--json",
                "quarantine",
                src.id,
                "--reason",
                "suspect_source",
            ],
            stdout=out_q,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_q.getvalue())["status"] == "quarantined"

    out_ctx_q = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--workspace",
                "proj-v6",
                "--json",
                "compile-context",
            ],
            stdout=out_ctx_q,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_ctx_q.getvalue())["observation_ids"] == [derived.id]

    out_r = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--workspace",
                "proj-v6",
                "--json",
                "restore",
                src.id,
                "--reason",
                "verified_safe",
            ],
            stdout=out_r,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out_r.getvalue())["status"] == "active"


def test_cli_version_recall_kind_pre_truncation_and_error_exit_codes(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    import pytest

    from mnemocore._version import __version__
    from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory

    # 1. --version exits cleanly with 0 and prints current version.
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0

    proc = subprocess.run(
        [sys.executable, "-m", "mnemocore.cli.v3_cli", "--version"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")},
        check=False,
    )
    assert proc.returncode == 0
    assert __version__ in proc.stdout

    # 2. recall --kind filters BEFORE truncation even when >5 distracting other-kind hits exist.
    db_path = tmp_path / "cli_kind.db"
    scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="default", project_id="kind-proj"
    )
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        for idx in range(8):
            mem.remember(
                f"Deploy target pipeline run log entry #{idx}.",
                kind=MemoryKind.OBSERVATION,
            )
        target_fact = mem.remember(
            "Deploy target uses canary rollout in production.",
            kind=MemoryKind.FACT,
        )

    out_kind = io.StringIO()
    assert (
        main(
            [
                "--db",
                str(db_path),
                "--workspace",
                "kind-proj",
                "--json",
                "recall",
                "Deploy target",
                "--limit",
                "1",
                "--kind",
                "fact",
            ],
            stdout=out_kind,
            stderr=io.StringIO(),
        )
        == 0
    )
    kind_payload = json.loads(out_kind.getvalue())
    assert kind_payload["count"] == 1
    assert kind_payload["results"][0]["id"] == target_fact.id
    assert kind_payload["results"][0]["kind"] == "fact"

    # 3. Handled errors (missing ID / missing bundle file / BundleError) print to stderr and return 1.
    for argv in (
        ["quarantine", "missing-id", "--reason", "test", "--db", str(db_path)],
        ["restore", "missing-id", "--db", str(db_path)],
        ["import", str(tmp_path / "does_not_exist.json"), "--db", str(db_path)],
    ):
        err_buf = io.StringIO()
        rc = main(argv, stdout=io.StringIO(), stderr=err_buf)
        assert rc == 1
        assert "Error:" in err_buf.getvalue()


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5])
def test_cli_recall_kind_pre_filters_before_limit(tmp_path: Path, limit: int) -> None:
    """P2-7: recall --kind must pre-filter at the runtime, so small limits still
    return kind-only hits even when many higher-scoring other-kind records exist."""
    from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory

    db_path = tmp_path / f"cli_kind_l{limit}.db"
    scope = MemoryScope(
        tenant_id="local",
        user_id="default",
        agent_id="default",
        project_id="kind-limits",
    )
    with SyncAgentMemory.open(db_path, scope=scope) as mem:
        for idx in range(8):
            mem.remember(
                f"deploy pipeline noise observation {idx}",
                kind=MemoryKind.OBSERVATION,
            )
        fact_ids = {
            mem.remember(
                f"deploy canary rollout fact number {idx}",
                kind=MemoryKind.FACT,
            ).id
            for idx in range(5)
        }

    out = io.StringIO()
    rc = main(
        [
            "--db",
            str(db_path),
            "--workspace",
            "kind-limits",
            "--json",
            "recall",
            "deploy canary",
            "--limit",
            str(limit),
            "--kind",
            "fact",
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    payload = json.loads(out.getvalue())
    assert payload["count"] == limit
    assert {r["kind"] for r in payload["results"]} == {"fact"}
    assert {r["id"] for r in payload["results"]} <= fact_ids


def test_cli_rejects_memory_db_path_cleanly(tmp_path: Path) -> None:
    """P2-15: --db :memory: is rejected with a clear error and exit code 1."""
    err_buf = io.StringIO()
    rc = main(["--db", ":memory:", "stats"], stdout=io.StringIO(), stderr=err_buf)
    assert rc == 1
    assert ":memory:" in err_buf.getvalue()
    assert "persistent SQLite file path" in err_buf.getvalue()
    assert not (tmp_path / ":memory:.lock").exists()
    # Also when the db flag comes after the subcommand.
    err_buf2 = io.StringIO()
    rc2 = main(["stats", "--db", ":memory:"], stdout=io.StringIO(), stderr=err_buf2)
    assert rc2 == 1
    assert ":memory:" in err_buf2.getvalue()


def _run_cli_json(db_path: Path, *argv: str) -> tuple[int, dict, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = main(
        ["--db", str(db_path), "--workspace", "proj", "--json", *argv],
        stdout=out,
        stderr=err,
    )
    return rc, (json.loads(out.getvalue()) if rc == 0 else {}), err.getvalue()


def test_cli_compile_context_shares_mcp_options_and_output(tmp_path: Path) -> None:
    import asyncio

    from mnemocore.agent_memory import (
        MemoryKind,
        MemoryScope,
        OutcomeSource,
        SyncAgentMemory,
    )
    from mnemocore.mcp.v3_stdio import V3StdioMCPServer

    db_path = tmp_path / "ctx.db"
    scope = MemoryScope(
        tenant_id="local", user_id="default", agent_id="default", project_id="proj"
    )
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        harmful = memory.remember(
            "Stale deploy trick for postgres.", kind=MemoryKind.FACT
        )
        memory.remember("Port 5432 is the primary postgres.", kind=MemoryKind.FACT)
        for index in (1, 2):
            memory.record_outcome(
                harmful.id,
                f"t-{index}",
                -1.0,
                source=OutcomeSource.COUNTERFACTUAL,
                model_id="model-b",
            )

    def _mcp(model_id: str | None, arguments: dict) -> dict:
        async def _go() -> dict:
            server = await V3StdioMCPServer.open(
                db_path, scope=scope, model_id=model_id
            )
            try:
                payload = await server.call_tool(
                    "memory_compile_cache_context", arguments
                )
            finally:
                await server.close()
            return {k: v for k, v in payload.items() if k not in ("scope", "trust")}

        return asyncio.run(_go())

    # Default CLI output is unchanged and identical to the MCP tool defaults.
    rc, plain, err = _run_cli_json(db_path, "compile-context", "--query", "postgres")
    assert rc == 0, err
    assert "Stale deploy trick" in plain["full_prompt"]
    assert plain == _mcp(None, {"query": "postgres"})

    # --model applies the same per-model hiding as the MCP --model flag.
    rc, hidden, err = _run_cli_json(
        db_path, "compile-context", "--query", "postgres", "--model", "model-b"
    )
    assert rc == 0, err
    assert "Stale deploy trick" not in hidden["full_prompt"]
    assert "Port 5432" in hidden["full_prompt"]
    assert hidden == _mcp("model-b", {"query": "postgres"})

    # Config flags use the shared bounds.
    rc, tuned, err = _run_cli_json(
        db_path,
        "compile-context",
        "--tail-token-budget",
        "50",
        "--max-pinned-lines",
        "5",
    )
    assert rc == 0, err
    assert tuned == _mcp(None, {"tail_token_budget": 50, "max_pinned_lines": 5})
    rc, _, err = _run_cli_json(db_path, "compile-context", "--max-pinned-bytes", "0")
    assert rc == 1
    assert "'max_pinned_bytes' must be an integer between 1 and" in err


def test_cli_mcp_subcommand_forwards_every_stdio_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mnemocore.mcp import v3_stdio

    db_path = tmp_path / "cli_mcp_flags.db"
    captured: list[str] = []

    def _fake_stdio_main(argv: list[str], **kwargs: object) -> int:
        captured.extend(argv)
        return 0

    monkeypatch.setattr(v3_stdio, "main", _fake_stdio_main)
    rc = main(
        [
            "--db",
            str(db_path),
            "mcp",
            "--workspace",
            "w1",
            "--admission",
            "strict",
            "--memory-review=assisted",
            "--review-approved-ids",
            "mem-1,mem-2",
            "--max-payload-bytes=4096",
            "--allow-write",
        ]
    )
    assert rc == 0
    assert "--workspace=w1" in captured
    for expected in (
        "--admission",
        "strict",
        "--memory-review=assisted",
        "--review-approved-ids",
        "mem-1,mem-2",
        "--max-payload-bytes=4096",
        "--allow-write",
    ):
        assert expected in captured

    # Non-mcp commands still reject unknown flags instead of forwarding them.
    with pytest.raises(SystemExit) as excinfo:
        main(["stats", "--db", str(db_path), "--admission", "strict"])
    assert excinfo.value.code == 2


def test_cli_mcp_subcommand_runs_server_with_review_and_admission_flags(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cli_mcp_review.db"
    req = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8")
        + b"\n"
    )
    out = io.BytesIO()
    rc = main(
        [
            "mcp",
            "--db",
            str(db_path),
            "--workspace",
            "w1",
            "--admission",
            "strict",
            "--memory-review",
            "assisted",
            "--review-approved-ids",
            "mem-1",
        ],
        mcp_stdin=io.BytesIO(req),
        mcp_stdout=out,
    )
    assert rc == 0
    tools = {
        t["name"] for t in json.loads(out.getvalue().decode("utf-8"))["result"]["tools"]
    }
    # Assisted review mode swaps the tool surface for the review tools.
    assert "memory_review_next" in tools
    assert "memory_review_submit" in tools
    assert "memory_remember" not in tools


def test_cli_export_restricts_bundle_with_portable_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mnemocore.cli import v3_cli

    db_path = tmp_path / "perm.db"
    bundle_file = tmp_path / "bundle.json"
    assert (
        main(
            ["--db", str(db_path), "--workspace", "w", "remember", "A bundled fact."],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )

    calls: list[Path] = []
    sizes_at_restrict: list[int] = []
    real_restrict = v3_cli.restrict_bundle_file_permissions

    def _recording_restrict(path: Path) -> None:
        calls.append(path)
        sizes_at_restrict.append(path.stat().st_size)
        real_restrict(path)

    monkeypatch.setattr(v3_cli, "restrict_bundle_file_permissions", _recording_restrict)
    rc = main(
        [
            "--db",
            str(db_path),
            "--workspace",
            "w",
            "--json",
            "export",
            "--output",
            str(bundle_file),
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert bundle_file.exists()
    # The staged temp file is restricted once, while still empty, before any
    # bundle bytes are written; the ACL / mode travels with it on rename.
    assert len(calls) == 1 and calls[0].parent == bundle_file.parent
    assert calls[0] != bundle_file
    assert sizes_at_restrict == [0]
    assert not list(tmp_path.glob(".bundle.json.*.tmp"))

    if os.name == "nt":
        import getpass
        import subprocess

        listing = subprocess.run(
            ["icacls", str(bundle_file)],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
        ).stdout
        assert "(I)" not in listing  # inherited ACEs removed
        assert getpass.getuser() in listing and "(F)" in listing
    else:
        assert stat.S_IMODE(bundle_file.stat().st_mode) == 0o600


def test_cli_export_fails_closed_when_acl_cannot_be_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mnemocore.agent_memory import BundleError
    from mnemocore.cli import v3_cli

    db_path = tmp_path / "perm_fail.db"
    bundle_file = tmp_path / "bundle.json"
    assert (
        main(
            ["--db", str(db_path), "--workspace", "w", "remember", "Another fact."],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )

    def _failing_restrict(path: Path) -> None:
        raise BundleError("failed to restrict bundle file ACLs")

    monkeypatch.setattr(v3_cli, "restrict_bundle_file_permissions", _failing_restrict)
    err = io.StringIO()
    rc = main(
        [
            "--db",
            str(db_path),
            "--workspace",
            "w",
            "export",
            "--output",
            str(bundle_file),
        ],
        stdout=io.StringIO(),
        stderr=err,
    )
    assert rc == 1
    assert "failed to restrict bundle file ACLs" in err.getvalue()
    assert not bundle_file.exists()
    assert not list(tmp_path.glob(".bundle.json.*.tmp"))


def test_verify_and_manifest_refuse_a_missing_database(tmp_path: Path) -> None:
    """An integrity check must not report a file it just created as valid."""
    missing = tmp_path / "typo.db"
    for command in ("verify", "manifest"):
        err = io.StringIO()
        code = main([command, "--db", str(missing)], stdout=io.StringIO(), stderr=err)
        assert code == 1
        assert "does not exist" in err.getvalue()
        assert not missing.exists()


def test_onboard_answers_stdin_enforces_the_byte_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented 256 KiB stdin cap is a byte cap, not a character cap."""
    filler = b"x" * (256 * 1024 + 1)
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(filler)))
    err = io.StringIO()
    code = main(
        ["onboard", "--answers", "-", "--apply", "--db", str(tmp_path / "on.db")],
        stdout=io.StringIO(),
        stderr=err,
    )
    assert code == 1
    assert "exceeds maximum size" in err.getvalue()


def test_cli_text_output_never_emits_terminal_escape_sequences(tmp_path: Path) -> None:
    """Untrusted stored content must not reach the terminal as raw escapes.

    Regression: ``recall``/``remember``/``blocks list`` interpolated stored text
    verbatim, so a hostile write could plant ANSI/OSC sequences (screen clearing,
    window-title spoofing, OSC 52 clipboard writes) that execute on the next
    command. ``--json`` output escapes control characters already.
    """
    db_path = tmp_path / "cli-escapes.db"
    payload = "\x1b[2J\x1b]0;pwned\x07sqlite cache eviction"
    assert (
        main(
            ["--db", str(db_path), "remember", payload, "--kind", "fact"],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    assert (
        main(
            [
                "--db",
                str(db_path),
                "blocks",
                "set",
                "persona",
                "be nice \x1b]0;pwned\x07",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )

    for argv in (
        ["--db", str(db_path), "recall", "sqlite"],
        ["--db", str(db_path), "blocks", "list"],
    ):
        text_out = io.StringIO()
        assert main(argv, stdout=text_out, stderr=io.StringIO()) == 0
        written = text_out.getvalue()
        assert "\x1b" not in written
        assert "\x07" not in written
        assert "sqlite cache eviction" in written or "persona" in written

    json_out = io.StringIO()
    assert (
        main(
            ["--db", str(db_path), "--json", "recall", "sqlite"],
            stdout=json_out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(json_out.getvalue())["count"] >= 1
