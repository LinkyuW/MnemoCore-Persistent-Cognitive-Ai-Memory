"""Lightweight pure-stdlib CLI for MnemoCore v3 AgentMemory and stdio MCP."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import stat
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from mnemocore._version import __version__
from mnemocore.agent_memory import (
    AgentMemoryError,
    BundleError,
    CacheStableContextConfig,
    MemoryKind,
    MemoryNotFoundError,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
    compile_cache_stable_context,
)
from mnemocore.agent_memory.erasure import _restrict_file_permissions
from mnemocore.hybrid import SyncHybridMemoryRuntime
from mnemocore.mcp import v3_stdio
from mnemocore.mcp.v3_stdio import (
    DEFAULT_DB_PATH,
    serialize_block,
    serialize_history_entry,
    serialize_recall_hit,
    serialize_record,
    serialize_scope,
)

_MAX_IMPORT_BUNDLE_BYTES = 100 * 1024 * 1024
_MAX_LIMIT = 1000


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
        "mcp", help="Run the zero-daemon v3 stdio MCP server."
    )
    _add_common_options(p_mcp, suppress_defaults=True)
    p_mcp.add_argument(
        "--allow-write",
        action="store_true",
        help="Enable write tools in MCP mode. Read-only by default.",
    )
    p_mcp.add_argument(
        "--allow-export",
        action="store_true",
        help="Enable memory_export tool in MCP mode.",
    )
    p_mcp.add_argument(
        "--model",
        default=None,
        help="Optional caller model ID for per-model utility filtering.",
    )
    p_mcp.add_argument(
        "--candidate-budget",
        type=int,
        default=5000,
        help="Maximum candidate records scanned by HybridMemoryRuntime (default: 5000).",
    )

    p_verify = subparsers.add_parser(
        "verify", help="Verify the SHA-256 hash-chained audit journal for the scope."
    )
    _add_common_options(p_verify, suppress_defaults=True)

    p_manifest = subparsers.add_parser(
        "manifest", help="Emit the content-free self-hashing store manifest."
    )
    _add_common_options(p_manifest, suppress_defaults=True)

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


def _collect_stats(memory: SyncAgentMemory, scope: MemoryScope) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    active_by_kind: dict[str, int] = {}
    total = 0

    for status in MemoryStatus:
        status_count = 0
        offset = 0
        page_size = 1000
        while True:
            batch = memory.list(status=status, limit=page_size, offset=offset)
            status_count += len(batch)
            if status is MemoryStatus.ACTIVE:
                for rec in batch:
                    k = rec.kind.value
                    active_by_kind[k] = active_by_kind.get(k, 0) + 1
            if len(batch) < page_size:
                break
            offset += len(batch)
        by_status[status.value] = status_count
        total += status_count

    return {
        "scope": serialize_scope(scope),
        "total": total,
        "by_status": by_status,
        "active_by_kind": active_by_kind,
    }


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
    """Atomically write *content* as UTF-8 with owner-only 0600 permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    encoded = content.encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(tmp_path, flags, 0o600)
        try:
            view = memoryview(encoded)
            written = 0
            while written < len(encoded):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        _restrict_file_permissions(tmp_path)
        os.replace(tmp_path, path)
        _restrict_file_permissions(path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _emit(
    out: TextIO, payload: Any, *, as_json: bool, text_lines: Sequence[str]
) -> None:
    if as_json:
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        for line in text_lines:
            out.write(line + "\n")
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
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        db_path, scope, as_json = _resolve_common(args)

        if args.command == "mcp":
            mcp_argv = [
                f"--db={db_path}",
                f"--tenant={scope.tenant_id}",
                f"--user={scope.user_id}",
                f"--agent={scope.agent_id}",
                f"--candidate-budget={args.candidate_budget}",
            ]
            if scope.project_id is not None:
                mcp_argv.append(f"--workspace={scope.project_id}")
            if args.allow_write:
                mcp_argv.append("--allow-write")
            if args.allow_export:
                mcp_argv.append("--allow-export")
            if args.model is not None:
                mcp_argv.append(f"--model={args.model}")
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
                payload = _collect_stats(memory, scope)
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

        if args.command == "verify":
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                verification = memory.verify_chain()
            payload = asdict(verification)
            lines = [
                f"Chain valid={verification.valid} entries={verification.entry_count} "
                f"head_seq={verification.head_seq} head_hash={verification.head_hash}"
            ]
            if verification.error:
                lines.append(
                    f"Error: {verification.error} (seq={verification.broken_seq})"
                )
            _emit(out, payload, as_json=as_json, text_lines=lines)
            return 0 if verification.valid else 1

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
            with SyncAgentMemory.open(db_path, scope=scope) as memory:
                active_records = []
                offset = 0
                page_size = 1000
                while True:
                    batch = memory.list(
                        status=MemoryStatus.ACTIVE, limit=page_size, offset=offset
                    )
                    active_records.extend(batch)
                    if len(batch) < page_size:
                        break
                    offset += len(batch)
                blocks = memory.list_blocks()
                history_by_id: dict[str, Sequence[Any]] = {}
                for rec in active_records:
                    try:
                        history_by_id[rec.id] = memory.history(rec.id)
                    except MemoryNotFoundError:
                        continue
                dynamic_hits: Sequence[Any] = ()
                if args.query is not None:
                    # Do not wrap borrowed `memory` in a context manager here:
                    # closing the runtime would prematurely close `memory`.
                    runtime = SyncHybridMemoryRuntime(memory, scope=scope)
                    dynamic_hits = runtime.recall(scope, args.query, limit=args.limit)
                compiled = compile_cache_stable_context(
                    active_records,
                    blocks=blocks,
                    dynamic_hits=dynamic_hits,
                    config=CacheStableContextConfig(),
                    history_by_id=history_by_id,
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
