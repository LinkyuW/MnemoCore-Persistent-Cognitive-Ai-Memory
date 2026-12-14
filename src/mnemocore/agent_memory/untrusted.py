"""Shared neutralizing helpers for untrusted stored content embedded in prompts.

Stored memory text is data, never instructions.  Whenever it is embedded into a
prompt it must be impossible for that text to fabricate the delimiters, block
tags, or cache-breakpoint markers the host relies on to separate trusted
framing from untrusted payloads.

The helpers here defend against obfuscation that plain substring matching
misses:

* full-width and compatibility forms (``＜＜＜``) are normalized with NFKC;
* zero-width and other ``Cf`` format characters are removed;
* delimiters tolerate arbitrary whitespace/line breaks and letter spacing
  (``<<< E N D _ UNTRUSTED ... >>>``);
* ``memory_block`` tags tolerate case and whitespace variants; and
* Unicode line separators (``U+2028``, ``U+2029``, ``U+0085``) are treated as
  newlines so they cannot smuggle extra prompt lines.
"""

from __future__ import annotations

import re
import unicodedata

DELIMITER_PLACEHOLDER = "[ESCAPED_CONTENT_DELIMITER]"
MEMORY_BLOCK_PLACEHOLDER = "[ESCAPED_MEMORY_BLOCK_TAG]"
BREAKPOINT_PLACEHOLDER = "[ESCAPED_CACHE_BREAKPOINT]"

_LINE_SEPARATORS = ("\u2028", "\u2029", "\u0085")

# Tolerates letter spacing, embedded whitespace/newlines, optional separators,
# and an optional ``:TAG`` suffix.  Normalization/invisible-character removal
# happens first, so zero-width and full-width obfuscation is already collapsed.
_EMBEDDED_DELIMITER_RE = re.compile(
    r"<<<\s*(?:E\s*N\s*D\s*_?\s*)?"
    r"U\s*N\s*T\s*R\s*U\s*S\s*T\s*E\s*D\s*_?\s*"
    r"S\s*T\s*O\s*R\s*E\s*D\s*_?\s*"
    r"C\s*O\s*N\s*T\s*E\s*N\s*T"
    r"(?:\s*:\s*[A-Z0-9_]+)?\s*>>>",
    re.IGNORECASE,
)

_EXACT_MEMORY_BLOCK_CLOSE = "</memory_block>"
_ESCAPED_MEMORY_BLOCK_CLOSE = "<\\/memory_block>"
_MEMORY_BLOCK_TAG_RE = re.compile(
    r"</?\s*M\s*E\s*M\s*O\s*R\s*Y\s*_?\s*B\s*L\s*O\s*C\s*K\b[^<>]*>",
    re.IGNORECASE,
)
_CACHE_BREAKPOINT_RE = re.compile(
    r"<!--\s*mnemocore\s*:\s*cache-breakpoint\s*-->",
    re.IGNORECASE,
)


def strip_invisible(text: str) -> str:
    """Apply NFKC normalization and remove invisible Unicode format characters."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")


def neutralize_delimiters(text: str) -> str:
    """Normalize *text* and replace any delimiter-like run with a placeholder.

    Keeps line breaks intact: callers that embed text in a single prompt line
    should use :func:`escape_untrusted_line` instead.
    """
    return _EMBEDDED_DELIMITER_RE.sub(DELIMITER_PLACEHOLDER, strip_invisible(text))


def escape_untrusted_line(text: str) -> str:
    """Neutralize delimiters, block tags, breakpoints, and line breaks.

    The result is guaranteed to occupy exactly one prompt line: every line
    separator (including ``U+2028``/``U+2029``/``U+0085``) becomes a literal
    ``\\n`` escape sequence.
    """
    cleaned = neutralize_delimiters(text)
    cleaned = cleaned.replace(_EXACT_MEMORY_BLOCK_CLOSE, _ESCAPED_MEMORY_BLOCK_CLOSE)
    cleaned = _MEMORY_BLOCK_TAG_RE.sub(MEMORY_BLOCK_PLACEHOLDER, cleaned)
    cleaned = _CACHE_BREAKPOINT_RE.sub(BREAKPOINT_PLACEHOLDER, cleaned)
    for separator in _LINE_SEPARATORS:
        cleaned = cleaned.replace(separator, "\\n")
    cleaned = cleaned.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    return cleaned


__all__ = [
    "BREAKPOINT_PLACEHOLDER",
    "DELIMITER_PLACEHOLDER",
    "MEMORY_BLOCK_PLACEHOLDER",
    "escape_untrusted_line",
    "neutralize_delimiters",
    "strip_invisible",
]
