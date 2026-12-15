#!/usr/bin/env python3
"""Generate documentation facts from code and verify they never drift.

Facts that mirror code (MCP tool list, CLI subcommands, key constants, SQLite
schema tables) are written between marker comments in Markdown files:

    <!-- BEGIN GENERATED: mcp-tools -->
    ...generated content...
    <!-- END GENERATED: mcp-tools -->

A marker pair that starts and ends on the same line is an inline block (used for
single values such as the HDV bit width inside a sentence).

Usage (stdlib only, offline, deterministic, LF-normalised):

    PYTHONPATH=src python scripts/docs/gen_reference.py           # rewrite blocks
    PYTHONPATH=src python scripts/docs/gen_reference.py --check   # exit 1 + diff if stale

``--check`` also fails on an unbalanced or unknown marker, on hard-coded HDV bit
widths in prose that disagree with ``BinaryHDV.bits``, and when an MCP tool is
missing from docs/API.md.
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import re
import sqlite3
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".claude",
        ".github",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".hypothesis",
    }
)

_TOKEN_RE = re.compile(r"<!-- (BEGIN|END) GENERATED: ([a-z0-9-]+) -->")
_BLOCK_RE = re.compile(
    r"<!-- BEGIN GENERATED: (?P<name>[a-z0-9-]+) -->"
    r"(?P<body>.*?)"
    r"<!-- END GENERATED: (?P=name) -->",
    re.DOTALL,
)
_HDV_PROSE_RE = re.compile(
    r"(?<![\w.])(\d[\d,]*)-bit\s+(?:`?BinaryHDV`?|(?:binary\s+)?hypervector)",
    re.IGNORECASE,
)
_HDV_FORMULA_RE = re.compile(r"bit_count\(\)\s*/\s*(\d[\d,]*)")


class GenError(RuntimeError):
    """Raised when code and the generator disagree (fix the generator or the code)."""


def _ensure_importable() -> None:
    try:
        import mnemocore  # noqa: F401
    except ImportError:  # pragma: no cover - convenience for bare checkouts
        sys.path.insert(0, str(ROOT / "src"))


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(_cell(c) for c in row) + " |" for row in rows)
    return lines


def _first_sentence(text: str) -> str:
    flat = " ".join(text.split())
    match = re.search(r"(?<=[.!?])\s", flat)
    sentence = flat[: match.start()] if match else flat
    return sentence if sentence.endswith((".", "!", "?")) else sentence + "."


def _num(value: Any) -> str:
    if value is None:
        return "none"
    return repr(value) if isinstance(value, float) else str(value)


# ---------------------------------------------------------------------------
# mcp-tools
# ---------------------------------------------------------------------------


def gen_mcp_tools() -> str:
    _ensure_importable()
    from mnemocore.mcp import v3_stdio as m

    everything = m._tool_definitions(
        allow_write=True, allow_export=True, memory_review_mode="off"
    )
    review = m._review_tool_definitions()
    assisted = m._tool_definitions(
        allow_write=True, allow_export=True, memory_review_mode="assisted"
    )
    if [t["name"] for t in assisted] != [t["name"] for t in review]:
        raise GenError("assisted review mode must expose exactly the review tools")

    groups = (
        ("read-only", "none (default)", m.READ_ONLY_TOOL_NAMES),
        ("write", "`--allow-write`", m.WRITE_TOOL_NAMES),
        ("export", "`--allow-export`", m.EXPORT_TOOL_NAMES),
        (
            "review (proposals only)",
            "`--memory-review assisted` (requires `--workspace`)",
            m.REVIEW_TOOL_NAMES,
        ),
    )
    rows: list[list[str]] = []
    seen: set[str] = set()
    for tool in everything + review:
        name = tool["name"]
        matches = [g for g in groups if name in g[2]]
        if len(matches) != 1:
            raise GenError(f"MCP tool {name!r} must be in exactly one access group")
        seen.add(name)
        mode, flag, _ = matches[0]
        rows.append([f"`{name}`", mode, flag, _first_sentence(tool["description"])])
    declared = set().union(*(g[2] for g in groups))
    if declared != seen:
        raise GenError(
            f"tool name sets drifted from definitions: {sorted(declared ^ seen)}"
        )
    order = {g[0]: i for i, g in enumerate(groups)}
    rows.sort(key=lambda r: (order[r[1]], r[0]))
    lines = _table(["Tool", "Mode", "Enabled by", "Description"], rows)
    lines.append("")
    lines.append(
        "In `--memory-review assisted` mode only the review tools are served; every other tool is disabled."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# cli-commands
# ---------------------------------------------------------------------------


class _Command(NamedTuple):
    path: tuple[str, ...]
    help: str
    args: list[str]


def _walk_cli() -> list[_Command]:
    _ensure_importable()
    import argparse as ap

    from mnemocore.cli.v3_cli import build_parser

    root = build_parser()
    common = {
        a.dest for a in root._actions if a.option_strings and a.dest not in ("version",)
    }
    out: list[_Command] = []

    def visit(parser: ap.ArgumentParser, prefix: tuple[str, ...]) -> None:
        for action in parser._actions:
            if not isinstance(action, ap._SubParsersAction):
                continue
            helps = {ca.dest: (ca.help or "") for ca in action._choices_actions}
            for name, sub in action.choices.items():
                args: list[str] = []
                options: list[str] = []
                for a in sub._actions:
                    if isinstance(a, (ap._SubParsersAction, ap._HelpAction)):
                        continue
                    if a.option_strings:
                        if a.dest in common:
                            continue
                        options.append(max(a.option_strings, key=len))
                    else:
                        args.append(f"<{a.dest}>")
                if "forwarded" in (sub.description or ""):
                    # The subcommand forwards unknown options to the stdio MCP
                    # server's own parser (for example `mnemocore-v3 mcp`).
                    from mnemocore.mcp.v3_stdio import build_parser as mcp_parser

                    options += [
                        max(a.option_strings, key=len)
                        for a in mcp_parser()._actions
                        if a.option_strings
                        and a.dest not in common
                        and not isinstance(a, ap._HelpAction)
                    ]
                out.append(
                    _Command(prefix + (name,), helps.get(name, ""), args + options)
                )
                visit(sub, prefix + (name,))

    visit(root, ())
    return out


def gen_cli_commands() -> str:
    rows = [
        [
            f"`mnemocore-v3 {' '.join(c.path)}`",
            " ".join(f"`{a}`" for a in c.args) or "-",
            c.help,
        ]
        for c in _walk_cli()
    ]
    note = (
        "Scope and output options (`--db`, `--tenant`, `--user`, `--agent`, "
        "`--workspace`, `--json`) apply to every command and are omitted from the "
        "options column."
    )
    _ensure_importable()
    from mnemocore.cli.v3_cli import build_parser

    root_opts = {o for a in build_parser()._actions for o in a.option_strings}
    for flag in ("--db", "--tenant", "--user", "--agent", "--workspace", "--json"):
        if flag not in root_opts:
            raise GenError(
                f"common CLI option {flag} no longer exists; update the note"
            )
    return "\n".join(
        _table(["Command", "Arguments and options", "Description"], rows) + ["", note]
    )


def gen_cli_command_names() -> str:
    top = [c.path[0] for c in _walk_cli() if len(c.path) == 1]
    return " / ".join(f"`{n}`" for n in top)


# ---------------------------------------------------------------------------
# constants (and small inline facts)
# ---------------------------------------------------------------------------


def _hdv_bits() -> int:
    _ensure_importable()
    from mnemocore.hybrid.retrieval import BinaryHDV

    return int(BinaryHDV.bits)


def gen_hdv_bits() -> str:
    return str(_hdv_bits())


def _source_trust_order() -> str:
    _ensure_importable()
    from mnemocore.agent_memory.provenance import SourceTrust

    tiers: dict[int, list[str]] = {}
    for member in SourceTrust:
        tiers.setdefault(member.rank, []).append(member.name)
    return " < ".join(
        " = ".join(f"`{n}`" for n in names) for _, names in sorted(tiers.items())
    )


def gen_source_trust_order() -> str:
    return _source_trust_order()


def _kind_half_lives() -> list[tuple[str, float | None]]:
    _ensure_importable()
    from mnemocore.hybrid.retrieval import DecayConfig

    mapping = DecayConfig.kind_aware().kind_half_lives_days or {}
    # Longest-lived first, immortal (None) kinds last; name breaks ties.
    return sorted(mapping.items(), key=lambda kv: (kv[1] is None, kv[1] or 0.0, kv[0]))


def gen_zero_decay_kinds() -> str:
    kinds = [f"`{k}`" for k, v in _kind_half_lives() if v is None]
    return " / ".join(kinds)


def gen_decay_half_lives_inline() -> str:
    return ", ".join(
        f"`{k}` {_num(v)} days" for k, v in _kind_half_lives() if v is not None
    )


def gen_decay_half_lives() -> str:
    rows = [
        [f"`{k}`", "none (zero decay)" if v is None else _num(v)]
        for k, v in _kind_half_lives()
    ]
    return "\n".join(_table(["`MemoryKind`", "Half-life (days)"], rows))


def gen_constants() -> str:
    _ensure_importable()
    import dataclasses

    from mnemocore.agent_memory import (
        AgentMemory,
        CacheStableContextConfig,
        ReviewBudget,
    )
    from mnemocore.agent_memory.schema import SCHEMA_VERSION
    from mnemocore.hybrid import runtime as rt
    from mnemocore.hybrid.retrieval import DecayConfig
    from mnemocore.mcp import v3_stdio as m

    parser = m.build_parser()
    parser_budget = parser.get_default("candidate_budget")
    if parser_budget != rt.DEFAULT_CANDIDATE_BUDGET:
        raise GenError(
            f"--candidate-budget default {parser_budget} != DEFAULT_CANDIDATE_BUDGET {rt.DEFAULT_CANDIDATE_BUDGET}"
        )
    if parser.get_default("max_payload_bytes") != m.MAX_PAYLOAD_BYTES:
        raise GenError("--max-payload-bytes default drifted from MAX_PAYLOAD_BYTES")

    def defaults(cls: type, names: list[str] | None = None) -> str:
        fields = [
            f
            for f in dataclasses.fields(cls)
            if f.default is not dataclasses.MISSING
            and (names is None or f.name in names)
        ]
        return ", ".join(f"`{f.name}={_num(f.default)}`" for f in fields)

    decay = DecayConfig()
    token_budget = inspect.signature(AgentMemory.compile_context).parameters[
        "token_budget"
    ]
    half_lives = ", ".join(f"`{k}={_num(v)}`" for k, v in _kind_half_lives())
    rows = [
        ["`BinaryHDV` width", f"{_hdv_bits()} bits", "`BinaryHDV.bits`"],
        [
            "SQLite schema version",
            str(SCHEMA_VERSION),
            "`agent_memory.schema.SCHEMA_VERSION`",
        ],
        [
            "Default database path (`mnemocore-v3`, `mnemocore-mcp`)",
            f"`{m.DEFAULT_DB_PATH}`",
            "`mcp.v3_stdio.DEFAULT_DB_PATH`",
        ],
        [
            "Candidate budget (default / maximum)",
            f"{rt.DEFAULT_CANDIDATE_BUDGET} / {rt.MAX_CANDIDATE_BUDGET}",
            "`hybrid.runtime.DEFAULT_CANDIDATE_BUDGET`, `MAX_CANDIDATE_BUDGET`",
        ],
        [
            "Maximum JSON-RPC payload (default)",
            f"{m.MAX_PAYLOAD_BYTES} bytes",
            "`mcp.v3_stdio.MAX_PAYLOAD_BYTES`",
        ],
        [
            "`compile_context` token budget (default)",
            _num(token_budget.default),
            "`AgentMemory.compile_context(token_budget=...)`",
        ],
        [
            "Cache-stable context defaults",
            defaults(
                CacheStableContextConfig,
                [
                    "max_pinned_bytes",
                    "max_pinned_lines",
                    "observation_token_budget",
                    "tail_token_budget",
                ],
            ),
            "`CacheStableContextConfig`",
        ],
        ["Assisted review budget defaults", defaults(ReviewBudget), "`ReviewBudget`"],
        [
            "Decay defaults (fallback half-life in days, floor, access boost)",
            f"`half_life_days={_num(decay.half_life_days)}`, "
            f"`floor={_num(decay.floor)}`, `access_boost={_num(decay.access_boost)}`",
            "`DecayConfig`",
        ],
        [
            "Kind-aware decay half-lives in days (`DecayConfig.kind_aware()`)",
            half_lives,
            "`DEFAULT_KIND_HALF_LIVES_DAYS`",
        ],
        [
            "`SourceTrust` order (lowest to highest)",
            _source_trust_order(),
            "`SourceTrust.rank`",
        ],
    ]
    return "\n".join(_table(["Constant", "Value", "Source"], rows))


# ---------------------------------------------------------------------------
# schema-tables
# ---------------------------------------------------------------------------


def _describe_db(path: Path) -> dict[str, tuple[str, list[str]]]:
    """Return {table: (kind, columns)} for user-visible tables, excluding FTS shadows."""
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        entries = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY name"
        ).fetchall()
        virtual = {
            name
            for name, sql in entries
            if sql and sql.lstrip().upper().startswith("CREATE VIRTUAL TABLE")
        }
        out: dict[str, tuple[str, list[str]]] = {}
        for name, sql in entries:
            if any(name.startswith(f"{v}_") for v in virtual):
                continue
            columns = [row[1] for row in conn.execute(f'PRAGMA table_info("{name}")')]
            kind = "table"
            if name in virtual:
                module = re.search(r"USING\s+(\w+)", sql or "", re.IGNORECASE)
                kind = (
                    f"{module.group(1).upper() if module else 'virtual'} virtual table"
                )
            out[name] = (kind, columns)
        return out
    finally:
        conn.close()


def _schema_tables() -> tuple[
    int, dict[str, tuple[str, list[str]]], dict[str, tuple[str, list[str]]]
]:
    _ensure_importable()
    from mnemocore.agent_memory import MemoryScope, SyncAgentMemory
    from mnemocore.agent_memory.schema import SCHEMA_VERSION
    from mnemocore.hybrid.projection_store import ScopedProjectionStore

    scope = MemoryScope(tenant_id="docs", user_id="docs", agent_id="docs")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        base = Path(tmp)
        main_path = base / "main.db"
        memory = SyncAgentMemory.open(main_path, scope=scope)
        try:
            fresh = _describe_db(main_path)
            # Optional tables are created lazily by the public API that needs them.
            memory.upsert_block(
                "docs", "docs", owner_agent_id="docs", caller_agent_id="docs"
            )
        finally:
            memory.close()
        full = _describe_db(main_path)
        for name in sorted(set(full) - set(fresh)):
            full[name] = (
                f"{full[name][0]} (optional, created on first use)",
                full[name][1],
            )

        sidecar_path = base / "main.db.hybrid.db"
        store = ScopedProjectionStore(scope, db_path=sidecar_path)
        try:
            store.load_embeddings("docs")  # first access creates the sidecar schema
        finally:
            store.close()
        sidecar = _describe_db(sidecar_path)
    return SCHEMA_VERSION, full, sidecar


def gen_schema_tables() -> str:
    version, main, sidecar = _schema_tables()

    def render(tables: dict[str, tuple[str, list[str]]]) -> list[str]:
        rows = [
            [f"`{name}`", kind, ", ".join(f"`{c}`" for c in cols)]
            for name, (kind, cols) in sorted(tables.items())
        ]
        return _table(["Table", "Kind", "Columns"], rows)

    lines = [
        f"**Main database** (`SCHEMA_VERSION = {version}`, FTS5 shadow tables omitted):",
        "",
    ]
    lines += render(main)
    lines += ["", "**Hybrid projection sidecar** (`<db>.hybrid.db`, rebuildable):", ""]
    lines += render(sidecar)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# registry and block engine
# ---------------------------------------------------------------------------


class _Gen(NamedTuple):
    fn: Callable[[], str]
    inline: bool


GENERATORS: dict[str, _Gen] = {
    "mcp-tools": _Gen(gen_mcp_tools, False),
    "cli-commands": _Gen(gen_cli_commands, False),
    "constants": _Gen(gen_constants, False),
    "schema-tables": _Gen(gen_schema_tables, False),
    "decay-half-lives": _Gen(gen_decay_half_lives, False),
    "decay-half-lives-inline": _Gen(gen_decay_half_lives_inline, True),
    "cli-command-names": _Gen(gen_cli_command_names, True),
    "hdv-bits": _Gen(gen_hdv_bits, True),
    "source-trust-order": _Gen(gen_source_trust_order, True),
    "zero-decay-kinds": _Gen(gen_zero_decay_kinds, True),
}


def _iter_markdown(root: Path) -> list[Path]:
    found: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        for entry in sorted(current.iterdir()):
            if entry.is_dir():
                if entry.name not in _SKIP_DIRS:
                    stack.append(entry)
            elif entry.suffix == ".md":
                found.append(entry)
    return sorted(found)


def _read(path: Path) -> tuple[str, str]:
    """Return (LF-normalised text, original newline style)."""
    raw = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    return raw.replace("\r\n", "\n"), newline


def _validate_markers(text: str, label: str) -> list[str]:
    errors: list[str] = []
    open_name: str | None = None
    for match in _TOKEN_RE.finditer(text):
        kind, name = match.group(1), match.group(2)
        if name not in GENERATORS:
            errors.append(f"{label}: unknown generated block {name!r}")
        if kind == "BEGIN":
            if open_name is not None:
                errors.append(f"{label}: BEGIN {name} inside unclosed {open_name}")
            open_name = name
        else:
            if open_name != name:
                errors.append(f"{label}: END {name} without matching BEGIN")
            open_name = None
    if open_name is not None:
        errors.append(f"{label}: BEGIN {open_name} has no END")
    return errors


def _render(text: str, cache: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group("name")
        gen = GENERATORS[name]
        if name not in cache:
            cache[name] = gen.fn().replace("\r\n", "\n").strip("\n")
        body = cache[name]
        if gen.inline:
            if "\n" in body:
                raise GenError(f"inline block {name!r} produced multiple lines")
            return (
                f"<!-- BEGIN GENERATED: {name} -->{body}<!-- END GENERATED: {name} -->"
            )
        return (
            f"<!-- BEGIN GENERATED: {name} -->\n{body}\n<!-- END GENERATED: {name} -->"
        )

    return _BLOCK_RE.sub(repl, text)


def _lint_prose(root: Path, bits: int) -> list[str]:
    """Flag hard-coded HDV widths in prose that contradict the code."""
    candidates = [root / "README.md"]
    candidates += sorted((root / "docs").glob("*.md"))
    candidates += sorted((root / "integrations").rglob("*.md"))
    errors: list[str] = []
    for path in candidates:
        if not path.is_file():
            continue
        text, _ = _read(path)
        label = path.relative_to(root).as_posix()
        for regex in (_HDV_PROSE_RE, _HDV_FORMULA_RE):
            for match in regex.finditer(text):
                if int(match.group(1).replace(",", "")) != bits:
                    line = text.count("\n", 0, match.start()) + 1
                    errors.append(
                        f"{label}:{line}: says {match.group(1)} bits but "
                        f"BinaryHDV.bits is {bits}; use the hdv-bits generated block"
                    )
    return errors


def _lint_api_tools(root: Path) -> list[str]:
    """Every MCP tool served by the stdio server must be documented in docs/API.md."""
    api = root / "docs" / "API.md"
    if not api.is_file():
        return []
    _ensure_importable()
    from mnemocore.mcp import v3_stdio as m

    text, _ = _read(api)
    names = {
        t["name"] for t in m._tool_definitions(allow_write=True, allow_export=True)
    }
    names |= {t["name"] for t in m._review_tool_definitions()}
    return [
        f"docs/API.md: MCP tool `{name}` is served by the stdio server but not documented"
        for name in sorted(names)
        if f"`{name}`" not in text
    ]


def run(root: Path = ROOT, *, check: bool) -> tuple[int, str]:
    """Regenerate (or verify) all blocks under *root*. Returns (exit_code, report)."""
    report: list[str] = []
    errors: list[str] = []
    cache: dict[str, str] = {}
    changed: list[str] = []
    for path in _iter_markdown(root):
        text, newline = _read(path)
        if "GENERATED:" not in text:
            continue
        label = path.relative_to(root).as_posix()
        problems = _validate_markers(text, label)
        if problems:
            errors.extend(problems)
            continue
        new_text = _render(text, cache)
        if new_text == text:
            continue
        changed.append(label)
        if check:
            report.extend(
                difflib.unified_diff(
                    text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{label}",
                    tofile=f"b/{label} (generated)",
                )
            )
        else:
            path.write_bytes(new_text.replace("\n", newline).encode("utf-8"))
    errors.extend(_lint_prose(root, _hdv_bits()))
    errors.extend(_lint_api_tools(root))
    out: list[str] = []
    if check and changed:
        out.append("Stale generated documentation blocks in: " + ", ".join(changed))
        out.append(
            "Run: PYTHONPATH=src python scripts/docs/gen_reference.py   (then commit)"
        )
        out.append("".join(report))
    elif not check and changed:
        out.append("Updated: " + ", ".join(changed))
    if errors:
        out.append("Documentation fact errors:")
        out.extend(f"  {e}" for e in errors)
    if not out:
        out.append("Generated documentation blocks are up to date.")
    code = 1 if errors or (check and changed) else 0
    return code, "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; exit 1 and print a unified diff if any block is stale.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root (default: this checkout).",
    )
    args = parser.parse_args(argv)
    try:
        code, report = run(args.root.resolve(), check=args.check)
    except GenError as exc:
        print(f"gen_reference: {exc}", file=sys.stderr)
        return 1
    print(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
