"""Deterministic, dependency-free context compilation for agent memory."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence

from .errors import ValidationError
from .models import (
    ContextItem,
    ContextPack,
    MemoryKind,
    MemoryReceipt,
    MemoryStatus,
    RecallResult,
)

_ASCII_SYMBOLS = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
_ASCII_SYMBOL_SET = frozenset(_ASCII_SYMBOLS)
_STRIP_ASCII_SYMBOLS = str.maketrans("", "", _ASCII_SYMBOLS)

CONTEXT_LEVELS: tuple[tuple[str, tuple[MemoryKind, ...]], ...] = (
    ("core", (MemoryKind.PREFERENCE,)),
    ("working", (MemoryKind.OBSERVATION, MemoryKind.DECISION)),
    ("procedural", (MemoryKind.PROCEDURE,)),
    ("episodic", (MemoryKind.EPISODE,)),
    ("semantic", (MemoryKind.FACT, MemoryKind.SUMMARY)),
)


def estimate_tokens(content: str) -> int:
    """Return a deterministic conservative local estimate without a tokenizer.

    The estimate is an upper-ish bound on real cl100k_base token counts, not a
    len/4 average.  The classic ``ceil(len / 4)`` heuristic badly under-counts
    non-ASCII text (measured 0.08x-0.45x of real cl100k for emoji/CJK/mixed
    code) and symbol/punctuation-dense ASCII (e.g. minified JSON or operator
    runs), so those carry conservative surcharges:

    - Normal ASCII prose: ``ceil(n / 4)`` (cl100k averages ~4 ASCII chars/token);
    - Symbol/punctuation-dense ASCII (>25% ASCII punctuation/symbols):
      ``ceil(non_sym / 4) + sym`` so dense syntax cannot under-count budget;
    - CJK / wide / fullwidth characters (``east_asian_width`` in ``W``/``F``):
      1 token per char (cl100k measures ~0.8-1 per CJK char);
    - emoji / pictographs (Unicode category ``So``): 3 tokens per char
      (cl100k encodes most standalone emoji as ~3 tokens, e.g. ``🚀``);
    - every other non-ASCII char: 2 tokens per char (covers accented Latin
      and Cyrillic/Greek/etc., whose rare 2-token codepoints must not be
      under-counted).

    The result is always >= 1.  Normal ASCII prose keeps the exact historical
    ``ceil(len / 4)`` value.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    if content.isascii():
        length = len(content)
        if length == 0:
            return 1
        base = math.ceil(length / 4)
        sym = length - len(content.translate(_STRIP_ASCII_SYMBOLS))
        if sym * 4 > length:
            return max(base, math.ceil((length - sym) / 4) + sym)
        return base
    ascii_chars = 0
    ascii_symbols = 0
    wide_chars = 0
    emoji_chars = 0
    other_nonascii = 0
    for char in content:
        if ord(char) < 128:
            ascii_chars += 1
            if char in _ASCII_SYMBOL_SET:
                ascii_symbols += 1
        elif unicodedata.category(char) == "So":
            emoji_chars += 1
        elif unicodedata.east_asian_width(char) in ("W", "F"):
            wide_chars += 1
        else:
            other_nonascii += 1
    ascii_est = (
        math.ceil((ascii_chars - ascii_symbols) / 4) + ascii_symbols
        if ascii_symbols * 4 > ascii_chars
        else math.ceil(ascii_chars / 4)
    )
    estimate = ascii_est + wide_chars + 3 * emoji_chars + 2 * other_nonascii
    return max(1, estimate)


def compile_context_pack(
    query: str,
    *,
    token_budget: int,
    results_by_level: Mapping[str, Sequence[RecallResult]],
) -> ContextPack:
    """Select explainable recall results into a fixed-priority bounded briefing."""
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("query must not be blank")
    if (
        not isinstance(token_budget, int)
        or isinstance(token_budget, bool)
        or token_budget < 1
    ):
        raise ValidationError("token_budget must be a positive integer")
    if not isinstance(results_by_level, Mapping):
        raise ValidationError("results_by_level must be a mapping")

    remaining = token_budget
    selected: dict[str, list[ContextItem]] = {level: [] for level, _ in CONTEXT_LEVELS}
    seen_memory_ids: set[str] = set()
    for level, _ in CONTEXT_LEVELS:
        level_results = results_by_level.get(level, ())
        if isinstance(level_results, (str, bytes)) or not isinstance(
            level_results, Sequence
        ):
            raise ValidationError(
                f"results_by_level[{level!r}] must be a sequence of RecallResult"
            )
        for result in level_results:
            if not isinstance(result, RecallResult):
                raise ValidationError(
                    f"results_by_level[{level!r}] must contain only RecallResult instances"
                )
            memory = result.memory
            if memory.status is not MemoryStatus.ACTIVE:
                continue
            if memory.id in seen_memory_ids:
                continue
            token_count = estimate_tokens(memory.content)
            if token_count > remaining:
                continue
            selected[level].append(
                ContextItem(
                    content=memory.content,
                    receipt=MemoryReceipt(
                        memory_id=memory.id,
                        scope=memory.scope,
                        kind=memory.kind,
                        score=result.score,
                        score_components=result.score_components,
                        reason=result.reason,
                        evidence_ids=result.evidence_ids,
                        estimated_tokens=token_count,
                    ),
                )
            )
            seen_memory_ids.add(memory.id)
            remaining -= token_count

    return ContextPack(
        query=query,
        token_budget=token_budget,
        estimated_tokens=token_budget - remaining,
        core=tuple(selected["core"]),
        working=tuple(selected["working"]),
        episodic=tuple(selected["episodic"]),
        semantic=tuple(selected["semantic"]),
        procedural=tuple(selected["procedural"]),
    )
