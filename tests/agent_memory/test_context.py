"""Tests for the conservative token estimator and context pack compilation."""

from __future__ import annotations

import math

import pytest

from mnemocore.agent_memory.context import compile_context_pack, estimate_tokens
from mnemocore.agent_memory.errors import ValidationError
from mnemocore.agent_memory.models import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    RecallResult,
)

_SCOPE = MemoryScope(
    tenant_id="local",
    user_id="dev-1",
    agent_id="coding-agent",
    project_id="mnemocore-v6",
)


# ---------------------------------------------------------------------------
# P2-17: estimate_tokens must be an upper-ish bound, not len/4 for CJK/emoji
# ---------------------------------------------------------------------------


def test_estimate_tokens_ascii_unchanged_legacy_behavior():
    # Pure ASCII keeps the exact historical ceil(len/4) value.
    assert estimate_tokens("") == 1
    assert estimate_tokens("hi") == 1
    assert estimate_tokens("hello world") == math.ceil(11 / 4) == 3
    assert estimate_tokens("a" * 100) == 25
    assert estimate_tokens("x" * 25_600) == 6_400


def test_estimate_tokens_non_ascii_surcharge_math_pinned():
    # CJK / wide chars: 1 token per char floor.
    assert estimate_tokens("日本語") == 3
    assert estimate_tokens("ａｂ") == 2  # fullwidth latin (east_asian_width F)
    # Emoji / pictographs (category So): 3 tokens per char.
    assert estimate_tokens("🚀") == 3
    assert estimate_tokens("🚀🎉🔥") == 9
    # Other non-ASCII: 2 tokens per char.
    assert estimate_tokens("é") == 2
    assert estimate_tokens("Привет") == 12
    # Mixed: ceil(ascii/4) + surcharges.
    assert estimate_tokens("a日🚀") == 1 + 1 + 3


def test_estimate_tokens_is_upper_bound_vs_cl100k_when_tiktoken_available():
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("cl100k_base")
    samples = {
        "cjk": "日本語のテキストです。これはテストです。" * 5,
        "hangul": "한국어 텍스트입니다." * 10,
        "emoji": "🚀🎉🔥" * 20,
        "emoji_zwj": "👨‍👩‍👧‍👦" * 10,
        "mixed_cjk_emoji": "見積もり 🚀 日本語コメント" * 10,
        "ascii_prose": "The quick brown fox jumps over the lazy dog. " * 10,
    }
    for name, sample in samples.items():
        real = len(enc.encode(sample))
        est = estimate_tokens(sample)
        assert est >= real, f"{name}: estimate {est} < cl100k {real}"


def test_estimate_tokens_rejects_non_string():
    with pytest.raises(TypeError):
        estimate_tokens(123)  # type: ignore[arg-type]


def test_estimate_tokens_never_zero():
    assert estimate_tokens("") == 1
    assert estimate_tokens("\n") == 1
    assert estimate_tokens("日") == 1


# ---------------------------------------------------------------------------
# compile_context_pack still behaves (budget uses the estimator)
# ---------------------------------------------------------------------------


def _rec(rec_id: str, content: str, kind: MemoryKind = MemoryKind.FACT) -> MemoryRecord:
    from datetime import datetime, timezone

    ts = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)
    return MemoryRecord(
        id=rec_id,
        scope=_SCOPE,
        kind=kind,
        content=content,
        observed_at=ts,
        created_at=ts,
        updated_at=ts,
    )


def test_compile_context_pack_budget_uses_conservative_estimate():
    results = {
        "semantic": [
            RecallResult(memory=_rec("f1", "short fact"), score=0.9, reason="match"),
            RecallResult(memory=_rec("f2", "x" * 400), score=0.8, reason="match"),
            RecallResult(memory=_rec("f3", "日本語" * 100), score=0.7, reason="match"),
        ]
    }
    pack = compile_context_pack("q", token_budget=30, results_by_level=results)
    # f1 fits (10 est tokens); f2 needs 100; CJK f3 needs 300 -> only f1 selected.
    assert [item.receipt.memory_id for item in pack.semantic] == ["f1"]
    assert pack.estimated_tokens == estimate_tokens("short fact")

    with pytest.raises(ValidationError):
        compile_context_pack("", token_budget=10, results_by_level={})
    with pytest.raises(ValidationError):
        compile_context_pack("q", token_budget=0, results_by_level={})
