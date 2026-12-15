#!/usr/bin/env python3
"""Check every relative Markdown link in the repository.

Pure stdlib, zero network: it only resolves links against the working tree, so
it is safe in CI and offline. Exits non-zero when a relative link or image
target does not exist, which keeps documentation honest as files move.

Usage:
    python scripts/ops/check_links.py            # check the repository root
    python scripts/ops/check_links.py --path docs  # check one subtree
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

# The target is captured up to the closing parenthesis so legal Markdown such as
# ``[x](my file.md)`` (spaces) or ``[x](a%20b.md)`` is checked too; an optional
# ``"title"`` suffix is stripped afterwards.
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]*)\)")
_TITLE_SUFFIX_RE = re.compile(r'\s+(?:"[^"]*"|\'[^\']*\')\s*$')
_SKIP_PREFIXES = ("http://", "https://", "mailto:", "#", "<")
_SKIP_FILES = frozenset(
    {"CHANGELOG.md"}
)  # historical entries may reference moved files


def _iter_markdown(root: Path) -> list[Path]:
    return [
        path
        for path in sorted(root.rglob("*.md"))
        if ".git" not in path.parts and "node_modules" not in path.parts
    ]


def check(root: Path) -> list[tuple[Path, str]]:
    """Return (file, target) pairs for every unresolved relative link."""
    broken: list[tuple[Path, str]] = []
    for path in _iter_markdown(root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in _LINK_RE.finditer(text):
            target = _TITLE_SUFFIX_RE.sub("", match.group(1)).strip()
            if not target or target.startswith(_SKIP_PREFIXES):
                continue
            target = unquote(target).split("#", 1)[0].strip()
            if not target or target.startswith("/"):
                continue
            if path.name in _SKIP_FILES:
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                broken.append((path, target))
    return broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path",
        default=".",
        help="Repository subtree to scan (default: current directory).",
    )
    args = parser.parse_args(argv)

    root = Path(args.path)
    if not root.exists():
        print(f"error: {root} does not exist", file=sys.stderr)
        return 2

    broken = check(root)
    for path, target in broken:
        print(f"{path}: broken relative link -> {target}")
    print(f"checked {len(_iter_markdown(root))} markdown files; {len(broken)} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
