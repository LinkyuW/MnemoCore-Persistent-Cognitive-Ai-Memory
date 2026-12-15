"""Write-time recall keywords: words a future question may use that the text lacks.

A calling agent (Claude Code, Codex, ...) can attach a few short keywords when
it saves a memory, e.g. ``"food allergy"`` and ``"seafood"`` for *"I'm allergic
to shellfish"*. They are stored under ``metadata["recall_keywords"]`` (so they
share the record's audit commitment, export and physical erasure) and the
hybrid layer indexes them in a separate, down-weighted FTS column only: they
never enter HDV vectors, plain lexical coverage or the rendered prompt text.

Keywords are untrusted input. Validation is fail-closed and runs on every write
path, independent of whether admission filtering is enabled: a strict
character whitelist (letters, digits, inner spaces, hyphens and apostrophes)
rules out markup, prompt framing and most token formats, and every keyword is
also checked by the admission secret and high-entropy detectors.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import ValidationError

RECALL_KEYWORDS_KEY = "recall_keywords"
MAX_RECALL_KEYWORDS = 8
MAX_KEYWORD_CHARS = 40
MAX_TOTAL_KEYWORD_CHARS = 240

# One or more words of letters/digits, separated by single spaces, hyphens or
# apostrophes. ``[^\W_]`` is a Unicode letter or digit (no underscore).
_KEYWORD_RE = re.compile(r"[^\W_]+(?:[ '\-][^\W_]+)*")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_recall_keywords(raw: Any) -> tuple[str, ...]:
    """Validate and normalize a keyword list; raise ``ValidationError`` if unsafe.

    Keywords are whitespace-collapsed and casefolded, duplicates are dropped in
    order, and the count and length caps are enforced after normalization.
    """
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValidationError("recall_keywords must be a list of strings")
    if len(raw) > MAX_RECALL_KEYWORDS:
        raise ValidationError(
            f"recall_keywords accepts at most {MAX_RECALL_KEYWORDS} keywords"
        )
    from .admission import (  # lazy: admission imports the client module
        _detect_secret_sanitized,
        _has_high_entropy_token,
        _sanitize_for_secret_scan,
    )

    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValidationError("recall_keywords must contain only strings")
        keyword = _WHITESPACE_RE.sub(" ", item).strip().casefold()
        if not keyword:
            raise ValidationError("recall_keywords must not contain blank keywords")
        if len(keyword) > MAX_KEYWORD_CHARS:
            raise ValidationError(
                f"each recall keyword must be at most {MAX_KEYWORD_CHARS} characters"
            )
        if not _KEYWORD_RE.fullmatch(keyword):
            raise ValidationError(
                "recall keywords may only contain letters, digits, spaces, "
                "hyphens and apostrophes"
            )
        # Scan the caller's original casing too: the entropy heuristics are
        # case-sensitive, and casefolding first would let mixed-case tokens in.
        for candidate in (item.strip(), keyword):
            if _detect_secret_sanitized(
                _sanitize_for_secret_scan(candidate)
            ) is not None or _has_high_entropy_token(candidate):
                raise ValidationError("recall keywords must not contain secrets")
        if keyword not in normalized:
            normalized.append(keyword)
    if sum(len(keyword) for keyword in normalized) > MAX_TOTAL_KEYWORD_CHARS:
        raise ValidationError(
            f"recall_keywords must total at most {MAX_TOTAL_KEYWORD_CHARS} characters"
        )
    return tuple(normalized)


def validate_recall_keywords_metadata(
    metadata: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """Return *metadata* with ``recall_keywords`` normalized (or unchanged).

    Called on every write path before persistence; raises ``ValidationError``
    for an unsafe or malformed keyword list. An empty list is dropped.
    """
    if metadata is None or RECALL_KEYWORDS_KEY not in metadata:
        return metadata
    keywords = normalize_recall_keywords(metadata[RECALL_KEYWORDS_KEY])
    updated = dict(metadata)
    if keywords:
        updated[RECALL_KEYWORDS_KEY] = list(keywords)
    else:
        del updated[RECALL_KEYWORDS_KEY]
    return updated


def recall_keywords_of(metadata: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Read keywords from stored metadata, ignoring anything invalid.

    Readers (search projections) must never fail on legacy or imported rows,
    so an invalid list is treated as absent instead of raising.
    """
    if not isinstance(metadata, Mapping):
        return ()
    raw = metadata.get(RECALL_KEYWORDS_KEY)
    if raw is None:
        return ()
    try:
        return normalize_recall_keywords(raw)
    except ValidationError:
        return ()


__all__ = [
    "MAX_KEYWORD_CHARS",
    "MAX_RECALL_KEYWORDS",
    "MAX_TOTAL_KEYWORD_CHARS",
    "RECALL_KEYWORDS_KEY",
    "normalize_recall_keywords",
    "recall_keywords_of",
    "validate_recall_keywords_metadata",
]
