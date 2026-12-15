"""Documentation facts generated from code must match the checked-in Markdown.

Runs ``scripts/docs/gen_reference.py --check`` in-process (offline, stdlib only)
so that the MCP tool list, CLI command table, constants, and SQLite schema
tables in the docs can never drift from the code.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "docs" / "gen_reference.py"


@pytest.fixture(scope="module")
def gen() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_reference", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen_reference"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("gen_reference", None)


def test_checked_in_docs_match_generated_blocks(gen: ModuleType) -> None:
    code, report = gen.run(ROOT, check=True)
    assert code == 0, report


def test_every_generator_is_used_by_some_document(gen: ModuleType) -> None:
    used: set[str] = set()
    for path in gen._iter_markdown(ROOT):
        text, _ = gen._read(path)
        used.update(match.group(2) for match in gen._TOKEN_RE.finditer(text))
    assert used == set(gen.GENERATORS), sorted(used ^ set(gen.GENERATORS))


def test_generation_is_deterministic(gen: ModuleType) -> None:
    for name, generator in gen.GENERATORS.items():
        assert generator.fn() == generator.fn(), name
        assert "\r" not in generator.fn(), name
        assert "\u2014" not in generator.fn(), name


def test_stale_block_is_reported_then_repaired_preserving_crlf(
    gen: ModuleType,
    tmp_path: Path,
) -> None:
    doc = tmp_path / "doc.md"
    stale = b"<!-- BEGIN GENERATED: hdv-bits -->4096<!-- END GENERATED: hdv-bits -->"
    doc.write_bytes(b"Width: " + stale + b" bits\r\n")
    code, report = gen.run(tmp_path, check=True)
    assert code == 1
    assert "-Width: <!-- BEGIN GENERATED: hdv-bits -->4096" in report
    assert doc.read_bytes().count(b"4096") == 1  # --check never writes

    code, _ = gen.run(tmp_path, check=False)
    assert code == 0
    repaired = doc.read_bytes()
    assert b"<!-- BEGIN GENERATED: hdv-bits -->256<!-- END" in repaired
    assert repaired.endswith(b"bits\r\n")
    assert gen.run(tmp_path, check=True)[0] == 0


@pytest.mark.parametrize(
    "text",
    [
        "<!-- BEGIN GENERATED: no-such-block -->x<!-- END GENERATED: no-such-block -->\n",
        "<!-- BEGIN GENERATED: hdv-bits -->256\n",
        "<!-- END GENERATED: hdv-bits -->\n",
    ],
)
def test_malformed_markers_fail_check(
    gen: ModuleType,
    tmp_path: Path,
    text: str,
) -> None:
    (tmp_path / "doc.md").write_text(text, encoding="utf-8", newline="\n")
    code, report = gen.run(tmp_path, check=True)
    assert code == 1
    assert "Documentation fact errors" in report


def test_hardcoded_hdv_width_in_prose_is_rejected(
    gen: ModuleType,
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    text = "Uses 4,096-bit `BinaryHDV` vectors.\n"
    (docs / "ARCH.md").write_text(text, encoding="utf-8")
    code, report = gen.run(tmp_path, check=True)
    assert code == 1
    assert "4,096" in report and "BinaryHDV.bits" in report
