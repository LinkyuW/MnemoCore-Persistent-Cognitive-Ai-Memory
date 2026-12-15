"""Lightweight pure-stdlib CLI for MnemoCore v3 AgentMemory and stdio MCP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import stat
import sys
import uuid
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from mnemocore._surface import (
    build_context_config,
    collect_stats_sync,
    compile_context,
    list_all_sync,
    run_sync,
    serialize_block,
    serialize_history_entry,
    serialize_recall_hit,
    serialize_record,
    serialize_scope,
    validate_identifier_text,
)
from mnemocore._version import __version__
from mnemocore.agent_memory import (
    AgentMemoryError,
    BundleError,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.agent_memory.portable import restrict_bundle_file_permissions
from mnemocore.agent_memory.untrusted import strip_invisible
from mnemocore.hybrid import DreamError, DreamProviderError, SyncHybridMemoryRuntime
from mnemocore.mcp import v3_stdio
from mnemocore.mcp.v3_stdio import DEFAULT_DB_PATH

_MAX_IMPORT_BUNDLE_BYTES = 100 * 1024 * 1024
_MAX_ONBOARD_ANSWERS_BYTES = 256 * 1024
_MAX_LIMIT = 1000


def _read_bounded_answers_text(answers_arg: str) -> str:
    if answers_arg == "-":
        # Read bytes where possible: text-mode stdin translates CRLF to LF, so a
        # character cap can let through roughly twice the documented byte cap.
        # Streams without a byte buffer (e.g. io.StringIO in embedders/tests)
        # still get the same byte-accurate check after encoding.
        buffer = getattr(sys.stdin, "buffer", None)
        if buffer is not None:
            raw_bytes = buffer.read(_MAX_ONBOARD_ANSWERS_BYTES + 1)
        else:
            raw_bytes = sys.stdin.read(_MAX_ONBOARD_ANSWERS_BYTES + 1).encode("utf-8")
        if len(raw_bytes) > _MAX_ONBOARD_ANSWERS_BYTES:
            raise ValueError(
                f"--answers stdin exceeds maximum size of {_MAX_ONBOARD_ANSWERS_BYTES} bytes"
            )
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"--answers stdin must be valid UTF-8: {error}") from error
    path = Path(answers_arg)
    try:
        lstat_res = path.lstat()
    except OSError as error:
        raise FileNotFoundError(f"--answers file not found: {answers_arg}") from error
    if stat.S_ISLNK(lstat_res.st_mode):
        raise ValueError(f"--answers path must not be a symlink: {answers_arg}")
    if not stat.S_ISREG(lstat_res.st_mode):
        raise ValueError(f"--answers path must be a regular file: {answers_arg}")
    if lstat_res.st_size > _MAX_ONBOARD_ANSWERS_BYTES:
        raise ValueError(
            f"--answers file exceeds maximum size of {_MAX_ONBOARD_ANSWERS_BYTES} bytes"
        )
    return path.read_text(encoding="utf-8")


def _read_existing_scope_state_readonly(
    db_path: str, scope: MemoryScope, *, candidate_budget: int = 5_000
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Inspect existing blocks & memories strictly read-only without creating/migrating."""
    path = Path(db_path)
    if not path.exists():
        return [], [], []
    resolved = path.resolve()
    uri = f"{resolved.as_uri()}?mode=ro"
    blocks: list[dict[str, Any]] = []
    active_contents: list[str] = []
    quarantined_contents: list[str] = []
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            tables = {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if "memory_blocks" in tables:
                if "memory_block_owners" in tables:
                    block_rows = conn.execute(
                        """
                        SELECT b.label, b.value, b.read_only, o.owner_agent_id
                        FROM memory_blocks AS b
                        LEFT JOIN memory_block_owners AS o
                          ON o.scope_key = b.scope_key AND o.label = b.label
                        WHERE b.scope_key = ?
                        """,
                        (scope.scope_key,),
                    ).fetchall()
                else:
                    block_rows = conn.execute(
                        """
                        SELECT label, value, read_only, NULL AS owner_agent_id
                        FROM memory_blocks
                        WHERE scope_key = ?
                        """,
                        (scope.scope_key,),
                    ).fetchall()
                for row in block_rows:
                    blocks.append(
                        {
                            "label": row["label"],
                            "value": row["value"],
                            "read_only": bool(row["read_only"]),
                            "owner_agent_id": row["owner_agent_id"],
                        }
                    )
            if "memories" in tables:
                for row in conn.execute(
                    """
                    SELECT content FROM memories
                    WHERE scope_key = ? AND status = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (scope.scope_key, MemoryStatus.ACTIVE.value, candidate_budget),
                ).fetchall():
                    active_contents.append(str(row["content"]))
                for row in conn.execute(
                    """
                    SELECT content FROM memories
                    WHERE scope_key = ? AND status = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (scope.scope_key, MemoryStatus.QUARANTINED.value, candidate_budget),
                ).fetchall():
                    quarantined_contents.append(str(row["content"]))
    except sqlite3.Error as error:
        raise AgentMemoryError(
            f"failed to inspect existing database read-only: {error}"
        ) from error
    return blocks, active_contents, quarantined_contents


def _add_common_options(
    parser: argparse.ArgumentParser, *, suppress_defaults: bool = False
) -> None:
    default_val = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument(
        "--db",
        default=default_val,
        help=f"Path to local SQLite memory database (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--tenant", default=default_val, help="Exact tenant scope ID (default: local)."
    )
    parser.add_argument(
        "--user", default=default_val, help="Exact user scope ID (default: default)."
    )
    parser.add_argument(
        "--agent", default=default_val, help="Exact agent scope ID (default: default)."
    )
    parser.add_argument(
        "--workspace",
        default=default_val,
        help="Optional project/workspace scope ID.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=default_val,
        help="Emit machine-readable JSON output.",
    )


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="mnemocore-v3",
        description="Lightweight local-first CLI for MnemoCore v3 bitemporal AgentMemory.",
    )
    root.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    _add_common_options(root)

    subparsers = root.add_subparsers(dest="command", required=True)

    p_remember = subparsers.add_parser("remember", help="Persist a new memory.")
    _add_common_options(p_remember, suppress_defaults=True)
    p_remember.add_argument("content", help="Memory content text.")
    p_remember.add_argument(
        "--kind",
        default="observation",
        choices=[k.value for k in MemoryKind],
        help="Memory kind (default: observation).",
    )
    p_remember.add_argument(
        "--confidence",
        type=float,
        default=1.0,
        help="Confidence score in [0.0, 1.0] (default: 1.0).",
    )
    p_remember.add_argument(
        "--metadata",
        default=None,
        help="Optional JSON object string for memory metadata.",
    )
    p_remember.add_argument(
        "--idempotency-key",
        default=None,
        help="Optional idempotency key for deduplicating writes.",
    )

    p_recall = subparsers.add_parser(
        "recall", help="Search memories using hybrid lexical + HDV retrieval."
    )
    _add_common_options(p_recall, suppress_defaults=True)
    p_recall.add_argument("query", help="Search query text.")
    p_recall.add_argument(
        "--limit", type=int, default=10, help="Maximum hits to return (default: 10)."
    )
    p_recall.add_argument(
        "--kind",
        default=None,
        choices=[k.value for k in MemoryKind],
        help="Optional memory kind filter.",
    )

    p_history = subparsers.add_parser(
        "history", help="Show audit/event history for a memory ID."
    )
    _add_common_options(p_history, suppress_defaults=True)
    p_history.add_argument("memory_id", help="Memory record ID.")

    p_stats = subparsers.add_parser(
        "stats", help="Show memory counts by status and kind for the bound scope."
    )
    _add_common_options(p_stats, suppress_defaults=True)

    p_mcp = subparsers.add_parser(
        "mcp",
        help="Run the zero-daemon v3 stdio MCP server.",
        description=(
            "Run the zero-daemon v3 stdio MCP server. Scope and --db options are "
            "shared with the other commands; every other option is forwarded "
            "unchanged to the stdio server's own parser:"
        ),
        epilog=v3_stdio.build_parser().format_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_common_options(p_mcp, suppress_defaults=True)

    p_verify = subparsers.add_parser(
        "verify", help="Verify the SHA-256 hash-chained audit journal for the scope."
    )
    _add_common_options(p_verify, suppress_defaults=True)

    p_manifest = subparsers.add_parser(
        "manifest", help="Emit the content-free self-hashing store manifest."
    )
    _add_common_options(p_manifest, suppress_defaults=True)

    p_dream = subparsers.add_parser(
        "dream",
        help="Plan a bounded, offline memory-dreaming pass (no model calls).",
    )
    _add_common_options(p_dream, suppress_defaults=True)
    p_dream.add_argument(
        "--similarity",
        type=float,
        default=None,
        help=(
            "Clustering threshold in (0, 1]: both BinaryHDV similarity and "
            "content-token Jaccard must reach it (default: 0.70 or MNEMOCORE_DREAM_SIMILARITY)."
        ),
    )
    p_dream.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Clusters per dream batch, recorded in the plan (default: 16 or MNEMOCORE_DREAM_BATCH_SIZE).",
    )
    p_dream.add_argument(
        "--max-clusters",
        type=int,
        default=None,
        help="Maximum consolidated clusters per plan (default: 200 or MNEMOCORE_DREAM_MAX_CLUSTERS).",
    )
    p_dream.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="Budget ceiling for one dream run in USD (default: 0.05 or MNEMOCORE_DREAM_MAX_USD).",
    )
    p_dream.add_argument(
        "--model",
        default=None,
        help="Model profile used for cost estimation (default: gpt-4.1-nano or MNEMOCORE_DREAM_MODEL).",
    )
    p_dream.add_argument(
        "--include-superseded",
        action="store_true",
        default=None,
        help="Include SUPERSEDED records as consolidation candidates.",
    )

    p_onboard = subparsers.add_parser(
        "onboard",
        help="Plan or apply guided scope onboarding (dry-run by default).",
    )
    _add_common_options(p_onboard, suppress_defaults=True)
    p_onboard.add_argument(
        "--answers",
        required=True,
        help="Path to a JSON answers document, or '-' to read it from stdin.",
    )
    p_onboard.add_argument(
        "--apply",
        action="store_true",
        help="Write the planned pinned blocks and seed facts (default: plan only).",
    )

    p_export = subparsers.add_parser(
        "export", help="Export a portable hash-verified memory bundle."
    )
    _add_common_options(p_export, suppress_defaults=True)
    p_export.add_argument(
        "--output",
        default=None,
        help="Optional output JSON file path (prints to stdout when omitted).",
    )
    p_export.add_argument(
        "--no-blocks",
        action="store_true",
        help="Exclude pinned memory blocks from the exported bundle.",
    )
    p_export.add_argument(
        "--no-utility",
        action="store_true",
        help="Exclude utility ledger statistics from the exported bundle.",
    )
    p_export.add_argument(
        "--allow-secrets",
        action="store_true",
        help="Allow exporting memories flagged by secret detection (disabled by default).",
    )
    p_export.add_argument(
        "--signing-key-env",
        default=None,
        help="Environment variable name containing the HMAC-SHA256 bundle signing key.",
    )

    p_import = subparsers.add_parser(
        "import", help="Verify and import a portable memory bundle into the scope."
    )
    _add_common_options(p_import, suppress_defaults=True)
    p_import.add_argument("bundle_path", help="Path to portable bundle JSON file.")
    p_import.add_argument(
        "--trust-ledger",
        action="store_true",
        help="Import utility ledger statistics from the bundle (disabled by default).",
    )
    p_import.add_argument(
        "--allow-rescope",
        action="store_true",
        help="Allow importing a bundle whose recorded scope differs from target scope.",
    )
    p_import.add_argument(
        "--signing-key-env",
        default=None,
        help="Environment variable name containing the HMAC-SHA256 bundle verification key.",
    )

    p_blocks = subparsers.add_parser(
        "blocks", help="Manage pinned core memory blocks in the bound scope."
    )
    _add_common_options(p_blocks, suppress_defaults=True)
    blocks_sub = p_blocks.add_subparsers(dest="blocks_command", required=True)

    p_blocks_list = blocks_sub.add_parser("list", help="List pinned memory blocks.")
    _add_common_options(p_blocks_list, suppress_defaults=True)

    p_blocks_set = blocks_sub.add_parser(
        "set", help="Create or replace a pinned block."
    )
    _add_common_options(p_blocks_set, suppress_defaults=True)
    p_blocks_set.add_argument("label", help="Block label.")
    p_blocks_set.add_argument("value", help="Block text value.")
    p_blocks_set.add_argument("--description", default="", help="Optional description.")
    p_blocks_set.add_argument(
        "--char-limit",
        type=int,
        default=4000,
        help="Maximum block characters (default: 4000).",
    )
    p_blocks_set.add_argument(
        "--read-only",
        action="store_true",
        help="Mark block read-only (immutable directive).",
    )

    p_blocks_append = blocks_sub.add_parser(
        "append", help="Append text to an existing mutable pinned block."
    )
    _add_common_options(p_blocks_append, suppress_defaults=True)
    p_blocks_append.add_argument("label", help="Block label.")
    p_blocks_append.add_argument("text", help="Text to append.")
    p_blocks_append.add_argument(
        "--expected-version",
        type=int,
        default=None,
        help="Optional CAS expected version.",
    )

    p_compile = subparsers.add_parser(
        "compile-context",
        help="Compile a prompt-cache-stable context from blocks, active records, and optional query.",
    )
    _add_common_options(p_compile, suppress_defaults=True)
    p_compile.add_argument(
        "--query",
        default=None,
        help="Optional query for dynamic tail recall.",
    )
    p_compile.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum dynamic tail hits when --query is set (default: 10).",
    )
    p_compile.add_argument(
        "--model",
        default=None,
        help="Optional caller model ID; records hidden for it are excluded.",
    )
    for _flag, _label in (
        ("max-pinned-bytes", "UTF-8 bytes for pinned core blocks"),
        ("max-pinned-lines", "lines for pinned core blocks"),
        ("observation-token-budget", "token budget for the observation prefix"),
        ("tail-token-budget", "token budget for the dynamic tail"),
    ):
        p_compile.add_argument(
            f"--{_flag}",
            type=int,
            default=None,
            help=f"Maximum {_label} (default: library default).",
        )

    p_quarantine = subparsers.add_parser(
        "quarantine",
        help="Quarantine an active memory record from default recall, export, and review.",
    )
    _add_common_options(p_quarantine, suppress_defaults=True)
    p_quarantine.add_argument("memory_id", help="Memory record ID to quarantine.")
    p_quarantine.add_argument(
        "--reason", required=True, help="Required quarantine reason."
    )

    p_restore = subparsers.add_parser(
        "restore", help="Restore a quarantined memory record back to active status."
    )
    _add_common_options(p_restore, suppress_defaults=True)
    p_restore.add_argument("memory_id", help="Memory record ID to restore.")
    p_restore.add_argument(
        "--reason", default=None, help="Optional restoration reason."
    )

    p_trace = subparsers.add_parser(
        "trace-downstream",
        help="Trace all memories transitively derived from a root memory ID.",
    )
    _add_common_options(p_trace, suppress_defaults=True)
    p_trace.add_argument("memory_id", help="Root memory record ID.")

    return root


# Integrity commands must never create a database: on a mistyped or moved path
# they would otherwise report a freshly created empty file as a valid chain
# ("Chain valid=True entries=0") and exit 0.
_EXISTING_DB_REQUIRED_COMMANDS = frozenset({"manifest", "verify"})


def _resolve_common(args: argparse.Namespace) -> tuple[str, MemoryScope, bool]:
    db_path = args.db if args.db is not None else DEFAULT_DB_PATH
    if db_path == ":memory:":
        raise ValueError(
            "--db ':memory:' is not supported; provide a persistent SQLite file path"
        )
    if Path(db_path).is_dir():
        raise ValueError(
            f"--db path points to a directory, expected a SQLite database file: {db_path}"
        )
    if (
        getattr(args, "command", None) in _EXISTING_DB_REQUIRED_COMMANDS
        and not Path(db_path).exists()
    ):
        raise ValueError(
            f"--db database file does not exist: {db_path} "
            f"('{args.command}' never creates one; check the path)"
        )
    tenant = args.tenant if args.tenant is not None else "local"
    user = args.user if args.user is not None else "default"
    agent = args.agent if args.agent is not None else "default"
    workspace = args.workspace
    as_json = bool(args.json) if args.json is not None else False
    scope = MemoryScope(
        tenant_id=tenant,
        user_id=user,
        agent_id=agent,
        project_id=workspace,
    )
    return db_path, scope, as_json


def _read_signing_key_from_env(env_var: str | None) -> str | None:
    if env_var is None:
        return None
    val = os.environ.get(env_var)
    if not val:
        raise ValueError(
            f"Signing key environment variable {env_var!r} is unset or empty"
        )
    return val


def _write_restricted_text(path: Path, content: str) -> None:
    """Atomically write *content* as UTF-8, restricted to the current user.

    Uses ``0600`` on POSIX and a current-user-only ACL on Windows (fails closed
    with :class:`BundleError` if the ACL cannot be applied).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    encoded = content.encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        # Create the file empty and restrict it before any content is written,
        # so bundle bytes never sit under inherited (broader) Windows ACEs.
        os.close(os.open(tmp_path, flags, 0o600))
        restrict_bundle_file_permissions(tmp_path)
        fd = os.open(tmp_path, os.O_WRONLY | getattr(os, "O_BINARY", 0))
        try:
            view = memoryview(encoded)
            written = 0
            while written < len(encoded):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        # The ACL / mode travels with the file on rename within a directory.
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _terminal_safe(line: str) -> str:
    """Strip invisible/control characters before writing a line to a terminal.

    Stored content and pinned block values are untrusted by contract
    (``agent_memory.untrusted``); without this guard a hostile write can plant
    ANSI/OSC escape sequences (screen clearing, window-title spoofing, OSC 52
    clipboard writes) that would execute in the operator's terminal on the next
    ``recall``/``remember``/``blocks list``. ``--json`` output is unaffected
    because ``json.dumps`` already escapes control characters.
    """
    return strip_invisible(line, preserve_newlines=True)


def _emit(
    out: TextIO, payload: Any, *, as_json: bool, text_lines: Sequence[str]
) -> None:
    if as_json:
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        for line in text_lines:
            out.write(_terminal_safe(line) + "\n")
    out.flush()


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    mcp_stdin: BinaryIO | None = None,
    mcp_stdout: BinaryIO | None = None,
) -> int:
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr

    parser = build_parser()
    args, forwarded_args = parser.parse_known_args(
        list(argv) if argv is not None else None
    )
    if forwarded_args and args.command != "mcp":
        parser.error(f"unrecognized arguments: {' '.join(forwarded_args)}")

    try:
        db_path, scope, as_json = _resolve_common(args)

        if args.command == "mcp":
            mcp_argv = [
                f"--db={db_path}",
                f"--tenant={scope.tenant_id}",
                f"--user={scope.user_id}",
                f"--agent={scope.agent_id}",
            ]
            if scope.project_id is not None:
                mcp_argv.append(f"--workspace={scope.project_id}")
            mcp_argv.extend(forwarded_args)
            return int(v3_stdio.main(mcp_argv, stdin=mcp_stdin, stdout=mcp_stdout))

        if args.command == "remember":
            metadata = None
            if args.metadata is not None:
                parsed_meta = json.loads(args.metadata)
                if not isinstance(parsed_meta, dict):
                    raise ValueError("--metadata must be a JSON object")
                metadata = parsed_meta

            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = memory.remember(
                    args.content,
                    kind=MemoryKind(args.kind),
                    metadata=metadata,
                    confidence=args.confidence,
                    idempotency_key=args.idempotency_key,
                )
            payload = serialize_record(record)
            _emit(
                out,
                payload,
                as_json=as_json,
                text_lines=[
                    f"Remembered {record.id} [{record.kind.value}] (status={record.status.value}): {record.content}"
                ],
            )
            return 0

        if args.command == "recall":
            if not 1 <= args.limit <= _MAX_LIMIT:
                raise ValueError(f"--limit must be between 1 and {_MAX_LIMIT}")
            with SyncHybridMemoryRuntime.open(db_path, scope=scope) as runtime:
                kind_filter = MemoryKind(args.kind) if args.kind is not None else None
                hits = runtime.recall(
                    scope, args.query, limit=args.limit, kind=kind_filter
                )
            payload = {
                "scope": serialize_scope(scope),
                "count": len(hits),
                "results": [serialize_recall_hit(hit) for hit in hits],
            }
            lines = (
                [
                    f"{hit.memory.id} [{hit.memory.kind.value}] score={hit.score:.3f}: {hit.memory.content}"
                    for hit in hits
                ]
                if hits
                else ["No matching memories found."]
            )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "history":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                entries = memory.history(args.memory_id)
            payload = {
                "memory_id": args.memory_id,
                "count": len(entries),
                "history": [serialize_history_entry(entry) for entry in entries],
            }
            lines = [
                f"{entry.created_at.isoformat()} {entry.action.value} -> {entry.status.value} ({entry.id})"
                for entry in entries
            ]
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "stats":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                payload = collect_stats_sync(memory, scope)
            lines = [
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} "
                f"agent={scope.agent_id} workspace={scope.project_id or '-'}",
                f"Total records: {payload['total']}",
                "By status: "
                + ", ".join(f"{k}={v}" for k, v in payload["by_status"].items()),
            ]
            if payload["active_by_kind"]:
                lines.append(
                    "Active by kind: "
                    + ", ".join(
                        f"{k}={v}" for k, v in sorted(payload["active_by_kind"].items())
                    )
                )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "dream":
            from mnemocore.hybrid.dream import DreamBudget, DreamSettings, plan_dream
            from mnemocore.hybrid.dream_providers import resolve_model

            settings = DreamSettings.from_env()
            similarity = (
                args.similarity
                if args.similarity is not None
                else settings.similarity_threshold
            )
            batch_size = (
                args.batch_size if args.batch_size is not None else settings.batch_size
            )
            max_clusters = (
                args.max_clusters
                if args.max_clusters is not None
                else settings.max_clusters
            )
            include_superseded = (
                bool(args.include_superseded)
                if args.include_superseded is not None
                else settings.include_superseded
            )
            model_name = (
                args.model
                if args.model is not None
                else (settings.model or "gpt-4.1-nano")
            )
            max_usd = (
                args.max_usd if args.max_usd is not None else settings.budget.max_usd
            )

            model_profile = resolve_model(model_name)
            # Validates --max-usd while preserving env-configured token/call ceilings.
            budget = DreamBudget(
                max_input_tokens=settings.budget.max_input_tokens,
                max_output_tokens=settings.budget.max_output_tokens,
                max_usd=max_usd,
                max_calls=settings.budget.max_calls,
            )

            candidate_budget = 5_000
            records: list[Any] = []
            statuses = (
                (MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED)
                if include_superseded
                else (MemoryStatus.ACTIVE,)
            )
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                for status in statuses:
                    if len(records) >= candidate_budget:
                        break
                    records.extend(
                        list_all_sync(
                            memory,
                            status=status,
                            max_records=candidate_budget - len(records),
                            page_size=500,
                        )
                    )

            plan = plan_dream(
                records,
                similarity_threshold=similarity,
                batch_size=batch_size,
                max_clusters=max_clusters,
                include_superseded=include_superseded,
                model=model_profile,
                max_records=candidate_budget,
            )
            payload = plan.as_dict()
            estimated_usd = plan.estimated_usd or 0.0
            # within_budget must reflect every ceiling run_dream enforces, not
            # only USD: the output-token reservation usually binds first.
            limits = {
                "usd": estimated_usd <= budget.max_usd,
                "input_tokens": plan.estimated_input_tokens <= budget.max_input_tokens,
                "output_tokens": plan.estimated_output_tokens
                <= budget.max_output_tokens,
                "calls": len(plan.clusters) <= budget.max_calls,
            }
            payload["budget"] = {
                "max_usd": budget.max_usd,
                "max_input_tokens": budget.max_input_tokens,
                "max_output_tokens": budget.max_output_tokens,
                "max_calls": budget.max_calls,
                "within_limits": limits,
                "within_budget": all(limits.values()),
            }
            payload["dreaming"] = {
                "enabled": settings.enabled,
                "provider": settings.provider,
                "note": (
                    "model-backed dreaming is enabled"
                    if settings.enabled
                    else "disabled; planning is offline and read-only"
                ),
            }
            lines = [
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} "
                f"agent={scope.agent_id} workspace={scope.project_id or '-'}",
                f"Records considered: {plan.considered_records} "
                f"(exact duplicates collapsed: {plan.skipped_exact_duplicates})",
                f"Consolidatable clusters: {len(plan.clusters)} "
                f"| conflicts held back: {len(plan.conflicts)}",
                f"Model: {plan.model_name} | estimated tokens in/out: "
                f"{plan.estimated_input_tokens}/{plan.estimated_output_tokens} "
                f"| estimated cost: ${estimated_usd:.4f} "
                f"(budget ${budget.max_usd:.2f})",
                "Within budget: "
                + (
                    "yes"
                    if all(limits.values())
                    else "no (exceeds: "
                    + ", ".join(name for name, ok in limits.items() if not ok)
                    + ")"
                ),
                "Planning only: no model calls were made and nothing was written.",
                (
                    f"Dreaming: enabled (provider={settings.provider})"
                    if settings.enabled
                    else "Dreaming: disabled (planning is offline and read-only; "
                    "set MNEMOCORE_DREAM=1 to opt in)"
                ),
            ]
            for conflict in plan.conflicts[:5]:
                lines.append(
                    f"  conflict {conflict.cluster_id} ({conflict.kind.value}): "
                    f"{conflict.reason} across {len(conflict.member_ids)} records"
                )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "onboard":
            from mnemocore.onboarding import (
                ONBOARDING_SCHEMA_VERSION,
                OnboardingAnswers,
                OnboardingReceipt,
                apply_onboarding,
                plan_onboarding,
            )

            raw_answers = _read_bounded_answers_text(args.answers)
            try:
                parsed_answers = json.loads(raw_answers)
            except (json.JSONDecodeError, RecursionError) as error:
                raise AgentMemoryError(
                    f"--answers is not valid JSON: {error}"
                ) from error
            answers = OnboardingAnswers.from_mapping(parsed_answers)

            receipt: OnboardingReceipt | None = None
            verification: Any = None
            commitments: Any = None
            candidate_budget = 5_000

            if not args.apply:
                existing_blocks, existing_contents, quarantined_contents = (
                    _read_existing_scope_state_readonly(
                        db_path, scope, candidate_budget=candidate_budget
                    )
                )
                onboarding_plan = plan_onboarding(
                    answers,
                    existing_blocks=existing_blocks,
                    existing_contents=existing_contents,
                    quarantined_contents=quarantined_contents,
                    caller_agent_id=scope.agent_id,
                )
            else:
                with SyncAgentMemory.open(db_path, scope=scope) as memory:
                    existing_blocks_live = memory.list_blocks()
                    existing_contents = []
                    quarantined_contents = []
                    for status_filter, bucket in (
                        (MemoryStatus.ACTIVE, existing_contents),
                        (MemoryStatus.QUARANTINED, quarantined_contents),
                    ):
                        bucket.extend(
                            record.content
                            for record in list_all_sync(
                                memory,
                                status=status_filter,
                                max_records=candidate_budget,
                                page_size=500,
                            )
                        )
                    onboarding_plan = plan_onboarding(
                        answers,
                        existing_blocks=existing_blocks_live,
                        existing_contents=existing_contents,
                        quarantined_contents=quarantined_contents,
                        caller_agent_id=scope.agent_id,
                    )
                    if onboarding_plan.steps:

                        def _remember_seed_fact(text: str) -> Any:
                            digest = hashlib.sha256(
                                text.casefold().encode("utf-8")
                            ).hexdigest()[:24]
                            return memory.remember(
                                text,
                                kind=MemoryKind.FACT,
                                metadata={
                                    "source": "onboarding",
                                    "schema_version": ONBOARDING_SCHEMA_VERSION,
                                },
                                idempotency_key=f"onboard:v{ONBOARDING_SCHEMA_VERSION}:{digest}",
                            )

                        receipt = apply_onboarding(
                            onboarding_plan,
                            upsert_block=lambda label, value, **kwargs: (
                                memory.upsert_block(
                                    label,
                                    value,
                                    caller_agent_id=scope.agent_id,
                                    **kwargs,
                                )
                            ),
                            remember=_remember_seed_fact,
                        )
                        verification = memory.verify_chain()
                        commitments = memory.verify_commitments()

            payload = {
                "scope": serialize_scope(scope),
                "answers": answers.to_mapping(),
                "applied": bool(args.apply),
                "plan": onboarding_plan.as_dict(),
                "receipt": None if receipt is None else receipt.as_dict(),
                "verification": (
                    None
                    if verification is None
                    else {
                        "valid": verification.valid,
                        "entry_count": verification.entry_count,
                        "head_hash": verification.head_hash,
                    }
                ),
                "commitments": (None if commitments is None else asdict(commitments)),
            }
            lines = [
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} "
                f"agent={scope.agent_id} workspace={scope.project_id or '-'}",
                f"Planned writes: {onboarding_plan.writes} | "
                f"skipped: {len(onboarding_plan.skipped)}",
            ]
            for step in onboarding_plan.steps:
                lines.append(f"  {step.action} {step.target}: {step.reason}")
            for target, reason in onboarding_plan.skipped:
                lines.append(f"  skip {target}: {reason}")
            for warning in onboarding_plan.warnings:
                lines.append(f"  warning: {warning}")
            if not args.apply:
                lines.append(
                    "Dry-run: nothing was written. Re-run with --apply after review."
                )
            else:
                lines.append(
                    f"Applied {0 if receipt is None else len(receipt.applied)} write(s)."
                )
                if verification is not None:
                    lines.append(
                        f"Chain valid={verification.valid} "
                        f"entries={verification.entry_count}"
                    )
                if commitments is not None:
                    lines.append(
                        f"Commitments valid={commitments.valid} "
                        f"checked={commitments.checked_count}"
                    )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            if verification is not None and (
                not verification.valid
                or (commitments is not None and not commitments.valid)
            ):
                return 1
            return 0

        if args.command == "verify":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                verification = memory.verify_chain()
                commitments = memory.verify_commitments()
            payload = {
                "chain": asdict(verification),
                "commitments": asdict(commitments),
            }
            lines = [
                f"Chain valid={verification.valid} entries={verification.entry_count} "
                f"head_seq={verification.head_seq} head_hash={verification.head_hash}"
            ]
            if verification.error:
                lines.append(
                    f"Error: {verification.error} (seq={verification.broken_seq})"
                )
            lines.append(
                f"Commitments valid={commitments.valid} "
                f"checked={commitments.checked_count} "
                f"mismatched={len(commitments.mismatched_ids)} "
                f"missing={len(commitments.missing_ids)} "
                f"unanchored={len(commitments.unanchored_ids)} "
                f"blocks_checked={commitments.block_checked_count} "
                f"blocks_mismatched={len(commitments.block_mismatched_labels)}"
            )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0 if verification.valid and commitments.valid else 1

        if args.command == "manifest":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                manifest_obj = memory.manifest()
            payload = manifest_obj.to_dict()
            lines = [
                f"Manifest format={manifest_obj.format} schema={manifest_obj.schema_version} "
                f"journal_valid={manifest_obj.journal_valid} hash={manifest_obj.manifest_hash}"
            ]
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "export":
            signing_key = _read_signing_key_from_env(args.signing_key_env)
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                bundle = memory.export_bundle(
                    include_blocks=not args.no_blocks,
                    include_utility=not args.no_utility,
                    allow_secrets=bool(args.allow_secrets),
                    signing_key=signing_key,
                )
            if args.output is not None:
                _write_restricted_text(
                    Path(args.output),
                    json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
                )
                summary = {
                    "output": str(args.output),
                    "format": bundle["format"],
                    "body_sha256": bundle["body_sha256"],
                    "signed": "hmac_sha256" in bundle,
                    "memories": len(bundle["body"]["memories"]),
                    "blocks": len(bundle["body"]["blocks"]),
                }
                _emit(
                    out,
                    summary,
                    as_json=as_json,
                    text_lines=[
                        f"Exported {summary['memories']} memories and {summary['blocks']} blocks "
                        f"to {args.output} (sha256={summary['body_sha256']})"
                    ],
                )
            else:
                out.write(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")
                out.flush()
            return 0

        if args.command == "import":
            signing_key = _read_signing_key_from_env(args.signing_key_env)
            bundle_path = Path(args.bundle_path)
            st = bundle_path.stat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Bundle path is not a regular file: {bundle_path}")
            if st.st_size > _MAX_IMPORT_BUNDLE_BYTES:
                raise ValueError(
                    f"Bundle file exceeds maximum size of {_MAX_IMPORT_BUNDLE_BYTES} bytes"
                )
            raw_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                report = memory.import_bundle(
                    raw_bundle,
                    trust_ledger=bool(args.trust_ledger),
                    allow_rescope=bool(args.allow_rescope),
                    signing_key=signing_key,
                )
            payload = asdict(report)
            lines = [
                f"Imported={report.imported} skipped_existing={report.skipped_existing} "
                f"blocks_imported={report.blocks_imported} sha256={report.body_sha256}"
            ]
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0

        if args.command == "blocks":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                if args.blocks_command == "list":
                    blocks = memory.list_blocks()
                    payload = {
                        "scope": serialize_scope(scope),
                        "count": len(blocks),
                        "blocks": [serialize_block(b) for b in blocks],
                    }
                    lines = (
                        [
                            f"{b.label} (v{b.version}, read_only={b.read_only}): {b.value}"
                            for b in blocks
                        ]
                        if blocks
                        else ["No pinned blocks found."]
                    )
                    _emit(out, payload, as_json=as_json, text_lines=lines)
                    return 0
                if args.blocks_command == "set":
                    block = memory.upsert_block(
                        args.label,
                        args.value,
                        description=args.description,
                        char_limit=args.char_limit,
                        read_only=bool(args.read_only),
                        caller_agent_id=scope.agent_id,
                    )
                    payload = serialize_block(block)
                    _emit(
                        out,
                        payload,
                        as_json=as_json,
                        text_lines=[
                            f"Set block {block.label!r} v{block.version} (read_only={block.read_only})"
                        ],
                    )
                    return 0
                if args.blocks_command == "append":
                    block = memory.append_block(
                        args.label,
                        args.text,
                        expected_version=args.expected_version,
                        caller_agent_id=scope.agent_id,
                    )
                    payload = serialize_block(block)
                    _emit(
                        out,
                        payload,
                        as_json=as_json,
                        text_lines=[
                            f"Appended block {block.label!r} -> v{block.version}"
                        ],
                    )
                    return 0

        if args.command == "compile-context":
            if not 1 <= args.limit <= _MAX_LIMIT:
                raise ValueError(f"--limit must be between 1 and {_MAX_LIMIT}")
            model_id = (
                None
                if args.model is None
                else validate_identifier_text(args.model, "--model")
            )
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                compiled = run_sync(
                    memory,
                    lambda client: compile_context(
                        client,
                        scope,
                        config=build_context_config(
                            {
                                key: getattr(args, key)
                                for key in (
                                    "max_pinned_bytes",
                                    "max_pinned_lines",
                                    "observation_token_budget",
                                    "tail_token_budget",
                                )
                                if getattr(args, key) is not None
                            }
                        ),
                        query=args.query,
                        limit=args.limit,
                        model_id=model_id,
                    ),
                )
            _emit(
                out,
                compiled.to_dict(),
                as_json=as_json,
                text_lines=[compiled.full_prompt] if compiled.full_prompt else [],
            )
            return 0

        if args.command == "quarantine":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = memory.quarantine(args.memory_id, reason=args.reason)
            _emit(
                out,
                serialize_record(record),
                as_json=as_json,
                text_lines=[f"Quarantined {record.id} (status={record.status.value})"],
            )
            return 0

        if args.command == "restore":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                record = memory.restore(args.memory_id, reason=args.reason)
            _emit(
                out,
                serialize_record(record),
                as_json=as_json,
                text_lines=[f"Restored {record.id} (status={record.status.value})"],
            )
            return 0

        if args.command == "trace-downstream":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                blast = memory.trace_downstream(args.memory_id)
            affected_desc = (
                ", ".join(blast.affected_ids) if blast.affected_ids else "none"
            )
            _emit(
                out,
                blast.to_dict(),
                as_json=as_json,
                text_lines=[
                    f"Downstream from {blast.root_id}: {len(blast.affected_ids)} affected ({affected_desc})"
                ],
            )
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (
        AgentMemoryError,
        BundleError,
        DreamError,
        DreamProviderError,
        FileNotFoundError,
        OSError,
        RecursionError,
        ValueError,
        json.JSONDecodeError,
        sqlite3.Error,
    ) as exc:
        err.write(f"Error: {exc}\n")
        err.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
