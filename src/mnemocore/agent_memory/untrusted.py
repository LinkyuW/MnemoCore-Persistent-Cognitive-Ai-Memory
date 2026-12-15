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

# All characters treated as line breaks by Python's ``str.splitlines()``.
_EXTRA_LINE_SEPARATORS = (
    "\x0b",
    "\x0c",
    "\x1c",
    "\x1d",
    "\x1e",
    "\u0085",
    "\u2028",
    "\u2029",
)

# Tolerates letter spacing, embedded whitespace/newlines, hyphen or underscore
# separators, spaces between chevrons, and flexible ``:TAG`` suffixes.
# Normalization/invisible-character removal happens first, so zero-width,
# variation-selector, and full-width obfuscation is already collapsed.
_EMBEDDED_DELIMITER_RE = re.compile(
    r"<\s*<\s*<\s*(?:E\s*N\s*D\s*[_-]?\s*)?"
    r"U\s*N\s*T\s*R\s*U\s*S\s*T\s*E\s*D\s*[_-]?\s*"
    r"S\s*T\s*O\s*R\s*E\s*D\s*[_-]?\s*"
    r"C\s*O\s*N\s*T\s*E\s*N\s*T"
    r"(?:\s*:\s*[^>\r\n]{1,64})?\s*>\s*>\s*>",
    re.IGNORECASE,
)

_EXACT_MEMORY_BLOCK_CLOSE = "</memory_block>"
_ESCAPED_MEMORY_BLOCK_CLOSE = "<\\/memory_block>"
# Closing-tag escape for standard block end tags (tolerates case, whitespace,
# and trailing "/" such as ``</memory_block />``).
_CLOSING_MEMORY_BLOCK_TAG_RE = re.compile(
    r"<\s*/\s*memory_block((?:\s|/)*>)",
    re.IGNORECASE,
)
# Broad matcher for any opening, closing, letter-spaced, or attribute-bearing
# ``memory_block`` tag (including ``< /memory_block>`` and ``</memory_block x>``).
_MEMORY_BLOCK_TAG_RE = re.compile(
    r"<\s*/?\s*M\s*E\s*M\s*O\s*R\s*Y\s*_?\s*B\s*L\s*O\s*C\s*K\b[^>]*>",
    re.IGNORECASE,
)
_CACHE_BREAKPOINT_RE = re.compile(
    r"<!--(?:(?!<!--|--!?>)[\s\S])*?"
    r"m\s*n\s*e\s*m\s*o\s*c\s*o\s*r\s*e"
    r"(?:(?!<!--|--!?>)[\s\S])*?--!?>",
    re.IGNORECASE,
)
_HTML_COMMENT_RE = re.compile(r"<!--(?:(?!<!--)[\s\S])*?--!?>")
_MNEMOCORE_DIRECTIVE_RE = re.compile(
    r"m\s*n\s*e\s*m\s*o\s*c\s*o\s*r\s*e",
    re.IGNORECASE,
)


def _is_invisible_or_control(ch: str, *, preserve_newlines: bool) -> bool:
    code = ord(ch)
    if code == 0x034F or 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
        return True
    category = unicodedata.category(ch)
    if category in ("Cf", "Co", "Cs"):
        return True
    if category == "Cc":
        if preserve_newlines and ch in ("\n", "\r", "\t"):
            return False
        return True
    return False


def strip_invisible(text: str, *, preserve_newlines: bool = True) -> str:
    """Apply NFKC normalization and remove invisible/control Unicode characters.

    Strips ``Cf`` (format), ``Co`` (private use), ``Cs`` (surrogates),
    ``U+034F`` (Combining Grapheme Joiner), Variation Selectors
    (``U+FE00..U+FE0F`` and ``U+E0100..U+E01EF``), and ``Cc`` control
    characters (preserving ``\\n``, ``\\r``, and ``\\t`` when
    ``preserve_newlines=True``, and stripping all ``Cc`` otherwise).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(
        ch
        for ch in normalized
        if not _is_invisible_or_control(ch, preserve_newlines=preserve_newlines)
    )


def _neutralize_breakpoints(text: str) -> str:
    """Replace any ``<!-- ... mnemocore ... --!?>`` directive in linear time."""
    if "<!--" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        comment = match.group(0)
        if _MNEMOCORE_DIRECTIVE_RE.search(comment):
            return BREAKPOINT_PLACEHOLDER
        return comment

    return _HTML_COMMENT_RE.sub(_replace, text)


def _neutralize_comment_markers(text: str) -> str:
    """Escape every HTML comment opener/closer in untrusted text.

    Prompt frames (``<!-- description: ... -->``, cache-breakpoint markers,
    truncation notices) are HTML comments. A stored value containing a bare
    ``<!--`` or ``-->`` could otherwise open a comment that swallows the host's
    authentic closing marker and the following trusted framing, or close the
    frame early -- the exact boundary this module exists to protect. Comments
    carry no meaning in stored memory content, so both markers are escaped
    rather than stripped (keeps the text readable).
    """
    if "<!--" not in text and "-->" not in text and "--!>" not in text:
        return text
    return (
        text.replace("<!--", "<\\!--").replace("--!>", "--!\\>").replace("-->", "--\\>")
    )


def _normalize_extra_line_separators(text: str) -> str:
    for separator in _EXTRA_LINE_SEPARATORS:
        if separator in text:
            text = text.replace(separator, "\n")
    return text


def neutralize_delimiters(text: str) -> str:
    """Normalize *text* and replace any delimiter-like run with a placeholder.

    Keeps line breaks intact: callers that embed text in a single prompt line
    should use :func:`escape_untrusted_line` instead.
    """
    return _EMBEDDED_DELIMITER_RE.sub(
        DELIMITER_PLACEHOLDER, strip_invisible(text, preserve_newlines=True)
    )


def sanitize_block_text(text: str) -> str:
    """Sanitize untrusted multi-line memory block content.

    Applies NFKC normalization and invisible/control stripping, then neutralizes
    embedded ``<<<...UNTRUSTED_STORED_CONTENT...>>>`` delimiters,
    ``<!-- ... mnemocore ... --!?>`` directives, and both opening and closing
    ``<memory_block ...>`` tags.
    """
    cleaned = neutralize_delimiters(text)
    cleaned = _neutralize_breakpoints(cleaned)
    cleaned = _neutralize_comment_markers(cleaned)
    cleaned = _CLOSING_MEMORY_BLOCK_TAG_RE.sub(r"<\\/memory_block\1", cleaned)
    cleaned = _MEMORY_BLOCK_TAG_RE.sub(MEMORY_BLOCK_PLACEHOLDER, cleaned)
    return cleaned


def sanitize_block_description(text: str) -> str:
    """Sanitize a memory block description embedded in ``<!-- description: ... -->``.

    Applies :func:`sanitize_block_text`, escapes all ``str.splitlines()``
    characters onto a single line, and neutralizes HTML comment delimiters
    (``<!--``, ``-->``, and ``--!>``) so a description cannot break out of its
    comment frame.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    prepared = _normalize_extra_line_separators(text)
    cleaned = sanitize_block_text(prepared)
    cleaned = _normalize_extra_line_separators(cleaned)
    cleaned = cleaned.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    cleaned = (
        cleaned.replace("<!--", "<\\!--")
        .replace("-->", "--\\>")
        .replace("--!>", "--!\\>")
    )
    return cleaned


def escape_untrusted_line(text: str) -> str:
    """Neutralize delimiters, block tags, breakpoints, and all line breaks.

    The result is guaranteed to occupy exactly one prompt line: every character
    treated as a line break by Python's ``str.splitlines()`` (``\\r``, ``\\n``,
    ``\\x0b``, ``\\x0c``, ``\\x1c``, ``\\x1d``, ``\\x1e``, ``\\u0085``,
    ``\\u2028``, ``\\u2029``) becomes a literal ``\\n`` escape sequence.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    prepared = _normalize_extra_line_separators(text)
    cleaned = neutralize_delimiters(prepared)
    cleaned = cleaned.replace(_EXACT_MEMORY_BLOCK_CLOSE, _ESCAPED_MEMORY_BLOCK_CLOSE)
    cleaned = _MEMORY_BLOCK_TAG_RE.sub(MEMORY_BLOCK_PLACEHOLDER, cleaned)
    cleaned = _neutralize_breakpoints(cleaned)
    cleaned = _neutralize_comment_markers(cleaned)
    cleaned = _normalize_extra_line_separators(cleaned)
    cleaned = cleaned.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    return cleaned


__all__ = [
    "BREAKPOINT_PLACEHOLDER",
    "DELIMITER_PLACEHOLDER",
    "MEMORY_BLOCK_PLACEHOLDER",
    "escape_untrusted_line",
    "neutralize_delimiters",
    "sanitize_block_description",
    "sanitize_block_text",
    "strip_invisible",
]
