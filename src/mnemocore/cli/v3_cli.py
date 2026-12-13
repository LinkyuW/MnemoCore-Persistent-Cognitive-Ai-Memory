"""Lightweight pure-stdlib CLI for MnemoCore v3 AgentMemory and stdio MCP."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any, BinaryIO, TextIO

from mnemocore.agent_memory import (
    AgentMemoryError,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid import SyncHybridMemoryRuntime
from mnemocore.mcp import v3_stdio
from mnemocore.mcp.v3_stdio import (
    DEFAULT_DB_PATH,
    serialize_history_entry,
    serialize_recall_hit,
    serialize_record,
    serialize_scope,
)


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
        help="Enable write tools (memory_remember, memory_forget). Read-only by default.",
    )
    p_mcp.add_argument(
        "--candidate-budget",
        type=int,
        default=5000,
        help="Maximum candidate records scanned by HybridMemoryRuntime (default: 5000).",
    )

    return root


def _resolve_common(args: argparse.Namespace) -> tuple[str, MemoryScope, bool]:
    db_path = args.db if args.db is not None else DEFAULT_DB_PATH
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
                "--db",
                db_path,
                "--tenant",
                scope.tenant_id,
                "--user",
                scope.user_id,
                "--agent",
                scope.agent_id,
                "--candidate-budget",
                str(args.candidate_budget),
            ]
            if scope.project_id is not None:
                mcp_argv.extend(["--workspace", scope.project_id])
            if args.allow_write:
                mcp_argv.append("--allow-write")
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
            if args.limit < 1:
                raise ValueError("--limit must be >= 1")
            with SyncHybridMemoryRuntime.open(db_path, scope=scope) as runtime:
                fetch_limit = (
                    max(args.limit * 5, 50) if args.kind is not None else args.limit
                )
                hits = runtime.recall(scope, args.query, limit=fetch_limit)
                if args.kind is not None:
                    hits = tuple(h for h in hits if h.memory.kind.value == args.kind)[
                        : args.limit
                    ]
                else:
                    hits = hits[: args.limit]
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
                f"Scope: tenant={scope.tenant_id} user={scope.user_id} agent={scope.agent_id} workspace={scope.project_id or '-'}",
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

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (AgentMemoryError, ValueError, json.JSONDecodeError) as exc:
        err.write(f"Error: {exc}\n")
        err.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
