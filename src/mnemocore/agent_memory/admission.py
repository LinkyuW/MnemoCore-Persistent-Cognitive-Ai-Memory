"""Opt-in deterministic pre-write admission filter for AgentMemory.

Screens candidate memory text before persistence to keep scoped SQLite memory
free of secrets, raw stack traces, bulk code dumps, trivial chitchat, and
near-duplicate entries. Pure Python standard library plus MnemoCore's own
``BinaryHDV`` encoder.
"""

from __future__ import annotations

import base64
import itertools
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from .client import AgentMemory
from .conflicts import ContradictionConfig, detect_contradictions, find_contradictions
from .errors import MemoryConflictError, ScopeError, ValidationError
from .models import MemoryKind, MemoryRecord, MemoryScope, MemoryStatus, utc_now

_WHITESPACE_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"^[\s.,!?;:\-–—'\"()\[\]]+|[\s.,!?;:\-–—'\"()\[\]]+$")

# Generic secret/credential patterns. Reason tags never include matched text.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN\s+(?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----"
        ),
    ),
    (
        "uri_credential",
        re.compile(
            r"[a-zA-Z][a-zA-Z0-9+.-]{0,31}://[^\s:/@]{0,128}:[^\s/@]{1,128}@[^\s/]{1,253}"
        ),
    ),
    (
        "aws_access_key",
        re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    ),
    (
        "aws_secret_access_key",
        re.compile(
            r"(?i)\b(?:aws[_-]?)?secret[_-]?access[_-]?key\s*[:=]\s*"
            r"(?:['\"][A-Za-z0-9/+=]{16,}['\"]|[A-Za-z0-9/+=]{16,})"
        ),
    ),
    (
        "anthropic_api_key",
        re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    ),
    (
        "stripe_api_key",
        re.compile(r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),
    ),
    (
        "openai_api_key",
        re.compile(r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}"),
    ),
    (
        "github_token",
        re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    ),
    (
        "slack_token",
        re.compile(r"xox[a-zA-Z]-[A-Za-z0-9-]{10,}"),
    ),
    (
        "google_api_key",
        re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    ),
    (
        "huggingface_token",
        re.compile(r"hf_[A-Za-z0-9]{16,}"),
    ),
    (
        "pypi_token",
        re.compile(r"pypi-[A-Za-z0-9_-]{16,}"),
    ),
    (
        "npm_token",
        re.compile(r"npm_[A-Za-z0-9]{16,}"),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/]{20,}=*"),
    ),
    (
        "authorization_header",
        re.compile(
            r"(?i)\bAuthorization\s*:\s*(?:(?:Basic|Token|Digest|ApiKey|Bearer)"
            r"\s+[A-Za-z0-9._\-~+/=]{8,}|[A-Za-z0-9._\-~+/=]{12,})"
        ),
    ),
    (
        "jwt_token",
        re.compile(r"eyJ[A-Za-z0-9_-]{6,}\.eyJ[A-Za-z0-9_-]{6,}(?:\.[A-Za-z0-9_-]*)?"),
    ),
    (
        "generic_credential",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|secret[_-]?access[_-]?key|"
            r"access[_-]?token|auth[_-]?token|"
            r"refresh[_-]?token|client[_-]?secret|private[_-]?key|password|passwd|passphrase)"
            r"\s*[:=]\s*(?:['\"][^'\"\r\n]{8,}['\"]|[A-Za-z0-9._\-/+!@#$%^&*]{8,})"
        ),
    ),
    (
        "generic_credential",
        re.compile(
            r"(?i)\b(?:password|passwd|passphrase)\s*[:=]\s*"
            r"(?=[A-Za-z0-9._\-/+!@#$%^&* \t]{12,})"
            r"[A-Za-z0-9._\-/+!@#$%^&*]{2,}(?:[ \t]+[A-Za-z0-9._\-/+!@#$%^&*]{2,}){1,7}"
        ),
    ),
)

_URL_TOKEN_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://\S+$")
_DATA_URI_RE = re.compile(
    r"^data:[a-zA-Z0-9!#$&^_.+-]+/[a-zA-Z0-9!#$&^_.+-]+(?:;[a-zA-Z0-9._=-]+)*,\S*$",
    re.IGNORECASE,
)
_DIGEST_TOKEN_RE = re.compile(
    r"^(?:sha1|sha256|sha384|sha512|md5|blake2b|blake2s)[:=-][0-9a-fA-F]{16,128}$",
    re.IGNORECASE,
)
_HEX_TOKEN_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")
_CONFIG_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_REL_FILE_PATH_RE = re.compile(
    r"^(?:\.{0,2}/)?(?:[A-Za-z0-9_.-]{1,32}/){1,12}[A-Za-z0-9_.-]{1,64}\.[A-Za-z0-9]{1,8}$"
)
_SNAKE_KEBAB_IDENT_RE = re.compile(r"^[a-z0-9_-]+$")
_UUID_TOKEN_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HEX_CONTEXT_WORDS: frozenset[str] = frozenset(
    {
        "commit",
        "commits",
        "sha",
        "sha1",
        "sha256",
        "sha384",
        "sha512",
        "md5",
        "digest",
        "checksum",
        "hash",
        "head",
        "rev",
        "revision",
        "git",
        "tag",
        "ref",
        "tree",
        "blob",
        "parent",
        "merge",
        "cherry",
        "pick",
        "picked",
        "revert",
        "reverted",
        "etag",
        "etags",
        "integrity",
        "fingerprint",
        "body_sha256",
        "manifest_hash",
        "head_hash",
    }
)
_SECRET_CONTEXT_WORDS: frozenset[str] = frozenset(
    {
        "secret",
        "token",
        "key",
        "password",
        "passwd",
        "passphrase",
        "credential",
        "auth",
        "bearer",
        "hmac",
        "salt",
        "private",
        "api",
    }
)
_HIGH_ENTROPY_THRESHOLD = 3.5
_HIGH_ENTROPY_SINGLE_CLASS_THRESHOLD = 4.0
_HIGH_ENTROPY_MIN_LENGTH = 20

_PYTHON_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):")
_PYTHON_FRAME_RE = re.compile(r'^[ \t]*File "[^"]+", line \d+', re.MULTILINE)
_JS_JAVA_FRAME_RE = re.compile(
    r"^[ \t]+at[ \t]+(?:[\w.$<>]+[ \t]*\([^)]*:\d+(?::\d+)?\)|\S+:\d+:\d+)",
    re.MULTILINE,
)
_GO_PANIC_RE = re.compile(r"^(?:panic:|goroutine \d+ \[running\]:)", re.MULTILINE)
_RUST_PANIC_RE = re.compile(
    r"thread '[^']+' panicked at|stack backtrace:", re.IGNORECASE
)

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_CODE_LINE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:async\s+)?def\s+\w+\s*\(|"
    r"class\s+\w+[\s(:]|"
    r"import\s+\w+|"
    r"from\s+[\w.]+\s+import\s+|"
    r"function\s+\w+\s*\(|"
    r"(?:export\s+)?(?:const|let|var)\s+\w+\s*=|"
    r"return\s+.*;"
    r"|#include\s*[<\"].*[>\"]|"
    r"(?:if|for|while|switch)\s*\([^)]*\)\s*\{|"
    r"[\}\]]\s*;?$"
    r")"
)
_CODE_SYMBOLS = frozenset("{}[]();=<>/\\|")

_CHITCHAT_PHRASES: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "ok thanks",
        "okay thanks",
        "ok thank you",
        "okay thank you",
        "k",
        "kk",
        "yes",
        "yeah",
        "yep",
        "yup",
        "no",
        "nope",
        "nah",
        "sure",
        "sure thing",
        "thanks",
        "thank you",
        "thanks a lot",
        "thank you so much",
        "thx",
        "ty",
        "got it",
        "thanks got it",
        "ok got it",
        "sounds good",
        "looks good",
        "looks good to me",
        "lgtm",
        "great",
        "awesome",
        "cool",
        "nice",
        "perfect",
        "understood",
        "noted",
        "will do",
        "np",
        "no problem",
        "no worries",
        "youre welcome",
        "you're welcome",
        "welcome",
        "hi",
        "hello",
        "hello there",
        "hey",
        "hey there",
        "hi there",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "bye",
        "goodbye",
        "see you",
        "see ya",
        "later",
        "haha",
        "hahaha",
        "lol",
        "lmao",
        "please",
        "never mind",
        "nevermind",
    }
)


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_float(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True, slots=True)
class AdmissionConfig:
    """Configuration for deterministic pre-write memory admission filtering."""

    min_length: int = 8
    max_length: int = 8_000
    reject_secrets: bool = True
    reject_stack_traces: bool = True
    reject_code_dumps: bool = True
    reject_chitchat: bool = True
    dedup_enabled: bool = True
    dedup_threshold: float = 0.88
    max_code_symbol_ratio: float = 0.22
    min_code_dump_lines: int = 6
    dedup_candidate_limit: int = 200
    detect_contradictions: bool = False
    auto_supersede: bool = False
    contradiction_candidate_limit: int = 32
    contradiction_min_confidence: float = 0.65

    def __post_init__(self) -> None:
        if not _is_real_int(self.min_length) or self.min_length < 1:
            raise ValidationError("min_length must be a positive integer")
        if not _is_real_int(self.max_length) or self.max_length < self.min_length:
            raise ValidationError("max_length must be an integer >= min_length")
        if not _is_real_float(self.dedup_threshold) or not (
            0.5 <= self.dedup_threshold <= 1.0
        ):
            raise ValidationError(
                "dedup_threshold must be a finite float in [0.5, 1.0]"
            )
        if not _is_real_float(self.max_code_symbol_ratio) or not (
            0.0 < self.max_code_symbol_ratio <= 1.0
        ):
            raise ValidationError(
                "max_code_symbol_ratio must be a finite float in (0.0, 1.0]"
            )
        if not _is_real_int(self.min_code_dump_lines) or self.min_code_dump_lines < 2:
            raise ValidationError("min_code_dump_lines must be an integer >= 2")
        if (
            not _is_real_int(self.dedup_candidate_limit)
            or self.dedup_candidate_limit < 1
        ):
            raise ValidationError("dedup_candidate_limit must be a positive integer")
        if (
            not _is_real_int(self.contradiction_candidate_limit)
            or self.contradiction_candidate_limit < 1
        ):
            raise ValidationError(
                "contradiction_candidate_limit must be a positive integer"
            )
        if not _is_real_float(self.contradiction_min_confidence) or not (
            0.0 <= self.contradiction_min_confidence <= 1.0
        ):
            raise ValidationError(
                "contradiction_min_confidence must be a finite float in [0.0, 1.0]"
            )
        if not isinstance(self.detect_contradictions, bool):
            raise ValidationError("detect_contradictions must be a bool")
        if not isinstance(self.auto_supersede, bool):
            raise ValidationError("auto_supersede must be a bool")


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    """Outcome of evaluating one candidate memory text."""

    admitted: bool
    reason: str
    duplicate_of: str | None = None
    similarity: float | None = None
    contradiction_ids: tuple[str, ...] = ()
    superseded_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    """Outcome of ``admit_or_skip`` combining the decision and optional write."""

    decision: AdmissionDecision
    record: MemoryRecord | None = None

    @property
    def admitted(self) -> bool:
        return self.decision.admitted


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def _sanitize_for_secret_scan(text: str) -> str:
    """Normalize NFKC and strip Unicode evasion characters (preserving newlines/tabs)."""
    normalized = unicodedata.normalize("NFKC", text)
    chars: list[str] = []
    for ch in normalized:
        code = ord(ch)
        if code == 0x034F or 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Co", "Cs"):
            continue
        if cat == "Cc" and ch not in ("\n", "\r", "\t"):
            continue
        chars.append(ch)
    return "".join(chars)


def _shannon_entropy(token: str) -> float:
    length = len(token)
    if length == 0:
        return 0.0
    counts = Counter(token)
    return -sum(
        (count / length) * math.log2(count / length) for count in counts.values()
    )


def _is_high_entropy_candidate(token: str) -> bool:
    if len(token) < _HIGH_ENTROPY_MIN_LENGTH:
        return False
    if (
        _URL_TOKEN_RE.match(token)
        or _UUID_TOKEN_RE.match(token)
        or _DATA_URI_RE.match(token)
        or _DIGEST_TOKEN_RE.match(token)
        or _REL_FILE_PATH_RE.match(token)
    ):
        return False
    has_lower = any("a" <= ch <= "z" for ch in token)
    has_upper = any("A" <= ch <= "Z" for ch in token)
    digits = sum(1 for ch in token if "0" <= ch <= "9")
    has_digit = digits > 0
    if int(has_lower) + int(has_upper) + int(has_digit) < 2:
        return (
            len(token) >= 32
            and "_" not in token
            and "-" not in token
            and _shannon_entropy(token) > _HIGH_ENTROPY_SINGLE_CLASS_THRESHOLD
        )
    # Allow bounded lowercase snake_case / kebab-case identifiers with minor version tags (e.g. *_v3_*).
    if (
        not has_upper
        and digits <= 2
        and len(token) <= 64
        and ("_" in token or "-" in token)
        and _SNAKE_KEBAB_IDENT_RE.fullmatch(token)
    ):
        segments = [seg for seg in re.split(r"[_-]+", token) if seg]
        if 3 <= len(segments) <= 8 and all(1 <= len(seg) <= 16 for seg in segments):
            return False
    return _shannon_entropy(token) > _HIGH_ENTROPY_THRESHOLD


def _normalize_context_words(words: list[str]) -> set[str]:
    normalized_context: set[str] = set()
    for word in words:
        lowered = word.lower()
        normalized_context.add(lowered)
        for part in re.split(r"[^a-z0-9]+", lowered):
            if part:
                normalized_context.add(part)
        for part in re.split(r"[:/=-]+", lowered):
            if part:
                normalized_context.add(part)
    return normalized_context


def _is_commit_or_digest_hex(
    token: str,
    context_words: list[str],
    *,
    secret_context_words: list[str] | None = None,
) -> bool:
    if not _HEX_TOKEN_RE.fullmatch(token):
        return False
    secret_scope = (
        _normalize_context_words(secret_context_words)
        if secret_context_words is not None
        else _normalize_context_words(context_words)
    )
    if secret_scope & _SECRET_CONTEXT_WORDS:
        return False
    hex_scope = _normalize_context_words(context_words)
    return bool(hex_scope & _HEX_CONTEXT_WORDS)


def _decode_data_uri_payload(token: str) -> tuple[str, str] | None:
    """Return ``(media_type, decoded_text)`` for a ``data:`` URI, or ``None``."""
    if not _DATA_URI_RE.match(token):
        return None
    header, sep, body = token[5:].partition(",")
    if not sep or not body:
        return None
    header_lower = header.lower()
    media_type = header_lower.split(";", 1)[0].strip()
    is_base64 = ";base64" in header_lower or header_lower.endswith("base64")
    if is_base64:
        compact = re.sub(r"\s+", "", body)
        pad = (-len(compact)) % 4
        try:
            raw = base64.b64decode(compact + ("=" * pad), validate=False)
        except (ValueError, TypeError):
            return None
        if not raw:
            return None
        return (media_type, raw.decode("utf-8", errors="ignore"))
    return (media_type, unquote(body))


def _url_query_has_high_entropy(
    url: str,
    strip_chars: str,
    hex_context: list[str],
    secret_context: list[str],
) -> bool:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if not parsed.query:
        return False
    for param_key, param_val in parse_qsl(parsed.query, keep_blank_values=False):
        decoded_val = unquote(param_val).strip(strip_chars)
        if (
            not decoded_val
            or _URL_TOKEN_RE.match(decoded_val)
            or _UUID_TOKEN_RE.match(decoded_val)
            or _DIGEST_TOKEN_RE.match(decoded_val)
            or _REL_FILE_PATH_RE.match(decoded_val)
        ):
            continue
        if not _is_commit_or_digest_hex(
            decoded_val,
            [*hex_context, param_key],
            secret_context_words=[*secret_context, param_key],
        ) and _is_high_entropy_candidate(decoded_val):
            return True
    return False


def _data_uri_has_high_entropy_text(token: str) -> bool:
    decoded_pair = _decode_data_uri_payload(token)
    if decoded_pair is None:
        return False
    media_type, decoded_text = decoded_pair
    if not media_type.startswith(
        ("text/", "application/json", "application/x-www-form")
    ):
        return False
    if "\x00" in decoded_text:
        return False
    sanitized_decoded = _sanitize_for_secret_scan(decoded_text)
    return _has_high_entropy_token(sanitized_decoded, _scan_data_uris=False)


def _has_high_entropy_token(text: str, *, _scan_data_uris: bool = True) -> bool:
    strip_chars = ".,;!?'\"()[]{}`<>"
    words = text.split()
    for idx, raw_word in enumerate(words):
        candidate = raw_word.strip(strip_chars)
        if not candidate:
            continue
        # Exclude the candidate by *position*: `w is not raw_word` also dropped
        # earlier occurrences of an equal (interned) token.
        hex_lo, hex_hi = max(0, idx - 3), min(len(words), idx + 2)
        secret_lo, secret_hi = max(0, idx - 6), min(len(words), idx + 5)
        hex_context = [
            words[pos].strip(strip_chars) for pos in range(hex_lo, hex_hi) if pos != idx
        ]
        secret_context = [
            words[pos].strip(strip_chars)
            for pos in range(secret_lo, secret_hi)
            if pos != idx
        ]
        if _URL_TOKEN_RE.match(candidate):
            if _url_query_has_high_entropy(
                candidate, strip_chars, hex_context, secret_context
            ):
                return True
            continue
        if _DATA_URI_RE.match(candidate):
            if _scan_data_uris and _data_uri_has_high_entropy_text(candidate):
                return True
            continue
        if _DIGEST_TOKEN_RE.match(candidate) or _REL_FILE_PATH_RE.match(candidate):
            continue
        if "=" in candidate:
            lhs, rhs = candidate.split("=", 1)
            rhs_clean = rhs.strip(strip_chars)
            if rhs_clean.rstrip("=") and _CONFIG_KEY_RE.fullmatch(lhs):
                if _URL_TOKEN_RE.match(rhs_clean):
                    if _url_query_has_high_entropy(
                        rhs_clean,
                        strip_chars,
                        [*hex_context, lhs],
                        [*secret_context, lhs],
                    ):
                        return True
                elif _DATA_URI_RE.match(rhs_clean):
                    if _scan_data_uris and _data_uri_has_high_entropy_text(rhs_clean):
                        return True
                elif (
                    not _DIGEST_TOKEN_RE.match(rhs_clean)
                    and not _REL_FILE_PATH_RE.match(rhs_clean)
                    and not _is_commit_or_digest_hex(
                        rhs_clean,
                        [*hex_context, lhs],
                        secret_context_words=[*secret_context, lhs],
                    )
                    and _is_high_entropy_candidate(rhs_clean)
                ):
                    return True
                # Even when rhs is benign (e.g. `<secret>=1`), still inspect lhs.
                if not _is_commit_or_digest_hex(
                    lhs, hex_context, secret_context_words=secret_context
                ) and _is_high_entropy_candidate(lhs):
                    return True
                continue
        if not _is_commit_or_digest_hex(
            candidate, hex_context, secret_context_words=secret_context
        ) and _is_high_entropy_candidate(candidate):
            return True
    return False


_SPLIT_AWS_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(AKIA|ASIA)((?:\s+[0-9A-Z]{2,16}){1,8})"
)
_SPLIT_TOKEN_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(sk-ant-(?:api\d+-)?|sk-proj-|sk-live-|sk-test-|(?:sk|rk)_(?:live|test)_|"
    r"gh[pousr]_|github_pat_|xox[a-zA-Z]-|AIza|hf_|pypi-|npm_)"
    r"((?:\s+[A-Za-z0-9_-]{2,64}){1,8})"
)
_SPLIT_PROSE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "my",
        "your",
        "our",
        "for",
        "from",
        "with",
        "in",
        "on",
        "at",
        "to",
        "of",
        "by",
        "and",
        "or",
        "not",
        "used",
        "using",
        "token",
        "key",
        "secret",
        "prefix",
        "format",
        "note",
        "docs",
        "access",
        "personal",
        "naming",
        "specification",
        "placeholder",
        "example",
        "staging",
        "prod",
        "production",
    }
)


def _provider_min_body_length(prefix: str) -> int:
    if prefix.startswith("sk-ant-"):
        return max(1, 20 - (len(prefix) - len("sk-ant-")))
    if prefix.startswith(
        ("sk_live_", "sk_test_", "rk_live_", "rk_test_", "hf_", "pypi-", "npm_")
    ):
        return 16
    if prefix.startswith("xox"):
        return 10
    return 20


def _collapse_split_provider_tokens(sanitized: str) -> str:
    """Rejoin provider secret prefixes separated from token chunks by whitespace."""
    if not any(
        hint in sanitized
        for hint in (
            "sk-",
            "sk_live_",
            "sk_test_",
            "rk_live_",
            "rk_test_",
            "ghp_",
            "gho_",
            "ghu_",
            "ghs_",
            "ghr_",
            "github_pat_",
            "AKIA",
            "ASIA",
            "xox",
            "AIza",
            "hf_",
            "pypi-",
            "npm_",
        )
    ):
        return sanitized

    def _join_aws(match: re.Match[str]) -> str:
        prefix = match.group(1)
        body = re.sub(r"\s+", "", match.group(2))
        if len(body) >= 16:
            return f"{prefix}{body}"
        return match.group(0)

    def _join_provider(match: re.Match[str]) -> str:
        prefix = match.group(1)
        chunks = match.group(2).split()
        token_chunks: list[str] = []
        has_long_chunk = False
        idx = 0
        while idx < len(chunks):
            chunk = chunks[idx]
            lowered = chunk.lower()
            has_digit = any("0" <= ch <= "9" for ch in chunk)
            has_upper = any("A" <= ch <= "Z" for ch in chunk)
            has_lower = any("a" <= ch <= "z" for ch in chunk)
            is_definitely_token = (
                has_digit
                or (has_upper and has_lower)
                or "_" in chunk
                or "-" in chunk
                or (has_upper and not has_lower and len(chunk) >= 6)
                or (len(chunk) >= 12 and lowered not in _SPLIT_PROSE_STOPWORDS)
            )
            is_lowercase_alpha_token = (
                lowered not in _SPLIT_PROSE_STOPWORDS
                and not has_upper
                and not has_digit
                and (len(chunk) >= 8 or (has_long_chunk and len(chunk) >= 2))
            )
            if not (is_definitely_token or is_lowercase_alpha_token):
                break
            if len(chunk) >= 8:
                has_long_chunk = True
            token_chunks.append(chunk)
            idx += 1

        collapsed = "".join(token_chunks)
        if len(collapsed) < _provider_min_body_length(prefix):
            return match.group(0)
        remaining = chunks[idx:]
        suffix = f" {' '.join(remaining)}" if remaining else ""
        return f"{prefix}{collapsed}{suffix}"

    collapsed = _SPLIT_AWS_PREFIX_RE.sub(_join_aws, sanitized)
    return _SPLIT_TOKEN_PREFIX_RE.sub(_join_provider, collapsed)


def _match_secret_patterns(sanitized: str) -> str | None:
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(sanitized):
            return label
    rejoined = _collapse_split_provider_tokens(sanitized)
    if rejoined != sanitized:
        for label, pattern in _SECRET_PATTERNS:
            if pattern.search(rejoined):
                return label
    return None


def _detect_secret_sanitized(sanitized: str) -> str | None:
    matched = _match_secret_patterns(sanitized)
    if matched is not None:
        return matched

    # Also inspect decoded URL query parameters and data: URI payloads so
    # percent-encoding or base64 wrapping cannot bypass secret detection.
    strip_chars = ".,;!?'\"()[]{}`<>"
    for raw_word in sanitized.split():
        candidate = raw_word.strip(strip_chars)
        if not candidate:
            continue
        if (
            "=" in candidate
            and not _URL_TOKEN_RE.match(candidate)
            and not _DATA_URI_RE.match(candidate)
        ):
            _lhs, rhs = candidate.split("=", 1)
            candidate = rhs.strip(strip_chars)
        if _URL_TOKEN_RE.match(candidate):
            try:
                parsed = urlsplit(candidate)
            except ValueError:
                parsed = None
            if parsed is not None and parsed.query:
                unquoted_query = _sanitize_for_secret_scan(unquote(parsed.query))
                query_match = _match_secret_patterns(unquoted_query)
                if query_match is not None:
                    return query_match
                for param_key, param_val in parse_qsl(
                    parsed.query, keep_blank_values=False
                ):
                    pair_text = _sanitize_for_secret_scan(
                        f"{param_key}={unquote(param_val)}"
                    )
                    pair_match = _match_secret_patterns(pair_text)
                    if pair_match is not None:
                        return pair_match
        elif _DATA_URI_RE.match(candidate):
            decoded_pair = _decode_data_uri_payload(candidate)
            if decoded_pair is not None:
                _media_type, decoded_text = decoded_pair
                decoded_sanitized = _sanitize_for_secret_scan(decoded_text)
                if decoded_sanitized:
                    data_match = _match_secret_patterns(decoded_sanitized)
                    if data_match is not None:
                        return data_match
    return None


def _is_chitchat(text: str) -> bool:
    if "\n" in text:
        return False
    normalized = _normalize_text(text)
    cleaned = _TRAILING_PUNCT_RE.sub("", normalized)
    if cleaned in _CHITCHAT_PHRASES:
        return True
    clauses = [
        _TRAILING_PUNCT_RE.sub("", part).strip()
        for part in re.split(r"[,;!?.]+", normalized)
    ]
    non_empty = [clause for clause in clauses if clause]
    return (
        bool(non_empty)
        and len(non_empty) <= 3
        and all(clause in _CHITCHAT_PHRASES for clause in non_empty)
    )


def _is_stack_trace(text: str) -> bool:
    if _PYTHON_TRACEBACK_RE.search(text):
        return True
    if len(_PYTHON_FRAME_RE.findall(text)) >= 2:
        return True
    if len(_JS_JAVA_FRAME_RE.findall(text)) >= 2:
        return True
    if _GO_PANIC_RE.search(text) and text.count("\n") >= 2:
        return True
    if _RUST_PANIC_RE.search(text) and text.count("\n") >= 2:
        return True
    return False


def _is_code_dump(text: str, config: AdmissionConfig) -> bool:
    non_empty_lines = [line for line in text.splitlines() if line.strip()]
    if len(non_empty_lines) < config.min_code_dump_lines:
        return False

    fenced_blocks = _FENCED_CODE_RE.findall(text)
    if fenced_blocks:
        fenced_chars = sum(len(block) for block in fenced_blocks)
        if fenced_chars / max(len(text), 1) >= 0.60:
            return True

    code_like_lines = sum(
        1 for line in non_empty_lines if _CODE_LINE_PREFIX_RE.search(line)
    )
    if code_like_lines / len(non_empty_lines) >= 0.45:
        return True

    non_ws_chars = [ch for ch in text if not ch.isspace()]
    if len(non_ws_chars) >= 80:
        symbol_count = sum(1 for ch in non_ws_chars if ch in _CODE_SYMBOLS)
        if symbol_count / len(non_ws_chars) >= config.max_code_symbol_ratio:
            return True

    return False


def _iter_existing_pairs(
    existing_memories: Iterable[MemoryRecord | tuple[str, str]],
) -> Iterable[tuple[str, str]]:
    for item in existing_memories:
        if isinstance(item, MemoryRecord):
            if item.status != MemoryStatus.ACTIVE:
                continue
            yield item.id, item.content
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            and isinstance(item[1], str)
        ):
            yield item[0], item[1]
        else:
            raise ValidationError(
                "existing_memories items must be MemoryRecord or (id, content) tuples"
            )


def _find_near_duplicate(
    text: str,
    existing_memories: Iterable[MemoryRecord | tuple[str, str]],
    *,
    threshold: float,
    candidate_limit: int | None = None,
) -> tuple[str, float] | None:
    from mnemocore.hybrid.retrieval import BinaryHDV

    normalized_candidate = _normalize_text(text)
    candidate_vec = BinaryHDV.encode(normalized_candidate)
    bits = BinaryHDV.bits

    best_id: str | None = None
    best_similarity = -1.0

    pairs = _iter_existing_pairs(existing_memories)
    if candidate_limit is not None:
        pairs = itertools.islice(pairs, candidate_limit)

    for record_id, existing_content in pairs:
        normalized_existing = _normalize_text(existing_content)
        if normalized_existing == normalized_candidate:
            return record_id, 1.0

        existing_vec = BinaryHDV.encode(normalized_existing)
        similarity = 1.0 - (candidate_vec ^ existing_vec).bit_count() / bits
        if similarity >= threshold:
            if similarity > best_similarity or (
                similarity == best_similarity
                and (best_id is None or record_id < best_id)
            ):
                best_similarity = similarity
                best_id = record_id

    if best_id is None:
        return None
    return best_id, round(best_similarity, 6)


_MAX_METADATA_SECRET_DEPTH = 32


def _scan_metadata_for_secrets(
    value: Any,
    *,
    parent_key: str | None = None,
    _depth: int = 0,
) -> str | None:
    """Recursively scan metadata values for secrets/high-entropy tokens."""
    if _depth > _MAX_METADATA_SECRET_DEPTH:
        return "contains_secret:metadata_depth_exceeded"
    if isinstance(value, str):
        sanitized = _sanitize_for_secret_scan(value).strip()
        if not sanitized:
            return None
        matched = _detect_secret_sanitized(sanitized)
        if matched is not None:
            return f"contains_secret:{matched}"
        if parent_key:
            combined = _sanitize_for_secret_scan(f"{parent_key}={value}").strip()
            matched_pair = _detect_secret_sanitized(combined)
            if matched_pair is not None:
                return f"contains_secret:{matched_pair}"
            if _has_high_entropy_token(combined):
                return "high_entropy_token"
        elif _has_high_entropy_token(sanitized):
            return "high_entropy_token"
        return None
    if isinstance(value, Mapping):
        for k, v in value.items():
            key_str = k if isinstance(k, str) else None
            if key_str is not None:
                key_sanitized = _sanitize_for_secret_scan(key_str).strip()
                if key_sanitized:
                    key_match = _detect_secret_sanitized(key_sanitized)
                    if key_match is not None:
                        return f"contains_secret:{key_match}"
            reason = _scan_metadata_for_secrets(
                v, parent_key=key_str, _depth=_depth + 1
            )
            if reason is not None:
                return reason
        return None
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            reason = _scan_metadata_for_secrets(
                item, parent_key=parent_key, _depth=_depth + 1
            )
            if reason is not None:
                return reason
        return None
    return None


class AdmissionFilter:
    """Deterministic pre-write filter guarding AgentMemory against low-value writes."""

    def __init__(self, config: AdmissionConfig | None = None) -> None:
        self._config = config if config is not None else AdmissionConfig()

    @property
    def config(self) -> AdmissionConfig:
        return self._config

    def evaluate_content(self, text: str) -> AdmissionDecision:
        """Run content-only checks (length, secrets, chitchat, traces, code dumps)."""
        if not isinstance(text, str):
            raise ValidationError("text must be a str")

        stripped = text.strip()
        if not stripped:
            return AdmissionDecision(admitted=False, reason="empty_or_too_short")

        if len(stripped) > self._config.max_length:
            return AdmissionDecision(admitted=False, reason="exceeds_max_length")

        sanitized = _sanitize_for_secret_scan(stripped).strip()
        if not sanitized:
            return AdmissionDecision(admitted=False, reason="empty_or_too_short")

        # Check secrets before min_length/chitchat so short leaked tokens are still flagged accurately.
        if self._config.reject_secrets:
            secret_kind = _detect_secret_sanitized(sanitized)
            if secret_kind is not None:
                return AdmissionDecision(
                    admitted=False, reason=f"contains_secret:{secret_kind}"
                )

        if self._config.reject_chitchat and _is_chitchat(sanitized):
            return AdmissionDecision(admitted=False, reason="chitchat")

        if len(sanitized) < self._config.min_length:
            return AdmissionDecision(admitted=False, reason="empty_or_too_short")

        if self._config.reject_stack_traces and _is_stack_trace(sanitized):
            return AdmissionDecision(admitted=False, reason="stack_trace")

        if self._config.reject_code_dumps and _is_code_dump(sanitized, self._config):
            return AdmissionDecision(admitted=False, reason="code_dump")

        if self._config.reject_secrets and _has_high_entropy_token(sanitized):
            return AdmissionDecision(admitted=False, reason="high_entropy_token")

        return AdmissionDecision(admitted=True, reason="admitted")

    def evaluate_dedup(
        self,
        text: str,
        existing_memories: Iterable[MemoryRecord | tuple[str, str]] | None,
    ) -> AdmissionDecision:
        """Run near-duplicate check against ``existing_memories`` using BinaryHDV."""
        if not isinstance(text, str):
            raise ValidationError("text must be a str")
        if self._config.dedup_enabled and existing_memories is not None:
            duplicate = _find_near_duplicate(
                text,
                existing_memories,
                threshold=self._config.dedup_threshold,
                candidate_limit=self._config.dedup_candidate_limit,
            )
            if duplicate is not None:
                dup_id, similarity = duplicate
                return AdmissionDecision(
                    admitted=False,
                    reason="near_duplicate",
                    duplicate_of=dup_id,
                    similarity=similarity,
                )

        return AdmissionDecision(admitted=True, reason="admitted")

    def evaluate(
        self,
        text: str,
        existing_memories: Iterable[MemoryRecord | tuple[str, str]] | None = None,
    ) -> AdmissionDecision:
        """Evaluate candidate text, including optional BinaryHDV near-duplicate detection."""
        decision = self.evaluate_content(text)
        if not decision.admitted:
            return decision
        return self.evaluate_dedup(text, existing_memories)


def evaluate(
    text: str,
    existing_memories: Iterable[MemoryRecord | tuple[str, str]] | None = None,
    *,
    config: AdmissionConfig | None = None,
) -> AdmissionDecision:
    """Convenience helper to evaluate candidate memory text with an ``AdmissionFilter``."""
    return AdmissionFilter(config=config).evaluate(
        text, existing_memories=existing_memories
    )


async def admit_or_skip(
    memory: AgentMemory,
    scope: MemoryScope,
    content: str,
    *,
    kind: MemoryKind = MemoryKind.OBSERVATION,
    metadata: Mapping[str, Any] | None = None,
    idempotency_key: str | None = None,
    confidence: float = 1.0,
    observed_at: str | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    admission_filter: AdmissionFilter | None = None,
    config: AdmissionConfig | None = None,
) -> AdmissionResult:
    """Evaluate ``content`` and persist to ``memory`` only if admitted.

    Verifies exact scope alignment with ``memory`` before reading or writing.
    When rejected, no write occurs and ``AdmissionResult.record`` is ``None``.
    """
    if not isinstance(memory, AgentMemory):
        raise ValidationError("memory must be an AgentMemory")
    if not isinstance(scope, MemoryScope):
        raise ValidationError("scope must be a MemoryScope")
    if memory._scope != scope:  # noqa: SLF001
        raise ScopeError("admission scope does not match the AgentMemory scope")
    if admission_filter is not None and config is not None:
        raise ValidationError("Pass either admission_filter or config, not both")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValidationError("metadata must be a mapping or None")

    active_filter = (
        admission_filter if admission_filter is not None else AdmissionFilter(config)
    )

    content_decision = active_filter.evaluate_content(content)
    if not content_decision.admitted:
        return AdmissionResult(decision=content_decision, record=None)

    if active_filter.config.reject_secrets and metadata is not None:
        meta_secret_reason = _scan_metadata_for_secrets(metadata)
        if meta_secret_reason is not None:
            return AdmissionResult(
                decision=AdmissionDecision(admitted=False, reason=meta_secret_reason),
                record=None,
            )

    existing_records: list[MemoryRecord] | None = None
    if active_filter.config.dedup_enabled:
        existing_records = await memory.list(
            status=MemoryStatus.ACTIVE,
            limit=active_filter.config.dedup_candidate_limit,
        )

    decision = active_filter.evaluate_dedup(content, existing_records)
    check_conflicts = (
        active_filter.config.detect_contradictions
        or active_filter.config.auto_supersede
    )
    dup_contradictions: list[Any] = []
    if not decision.admitted:
        override_dup_as_conflict = False
        if (
            check_conflicts
            and decision.reason == "near_duplicate"
            and decision.duplicate_of is not None
            and existing_records is not None
        ):
            dup_rec = next(
                (r for r in existing_records if r.id == decision.duplicate_of), None
            )
            if dup_rec is not None:
                found_on_dup = find_contradictions(
                    content,
                    [dup_rec],
                    kind=kind,
                    config=ContradictionConfig(
                        min_confidence=active_filter.config.contradiction_min_confidence
                    ),
                )
                if found_on_dup:
                    override_dup_as_conflict = True
                    dup_contradictions.extend(found_on_dup)
                    decision = AdmissionDecision(admitted=True, reason="admitted")
        if not override_dup_as_conflict:
            return AdmissionResult(decision=decision, record=None)

    contradiction_ids: tuple[str, ...] = ()
    superseded_ids: tuple[str, ...] = ()
    supersede_conflict = False
    if check_conflicts:
        conflicts = list(
            await detect_contradictions(
                memory,
                scope,
                content,
                kind=kind,
                candidate_limit=active_filter.config.contradiction_candidate_limit,
                config=ContradictionConfig(
                    min_confidence=active_filter.config.contradiction_min_confidence
                ),
            )
        )
        seen_cids = {item.memory_id for item in conflicts}
        for extra in dup_contradictions:
            if extra.memory_id not in seen_cids:
                conflicts.append(extra)
                seen_cids.add(extra.memory_id)
        conflicts.sort(key=lambda item: (-item.confidence, item.memory_id))
        contradiction_ids = tuple(item.memory_id for item in conflicts)
        if (
            active_filter.config.auto_supersede
            and conflicts
            and kind is MemoryKind.FACT
            and valid_to is None
        ):
            fact_target = next(
                (item for item in conflicts if item.target_kind is MemoryKind.FACT),
                None,
            )
            if fact_target is not None:
                effective_at = valid_from or observed_at or utc_now().isoformat()
                try:
                    record = await memory.supersede(
                        fact_target.memory_id,
                        content,
                        effective_at=effective_at,
                        reason="write_time_contradiction",
                        metadata=metadata,
                        confidence=confidence,
                        idempotency_key=idempotency_key,
                    )
                    superseded_ids = (fact_target.memory_id,)
                    return AdmissionResult(
                        decision=AdmissionDecision(
                            admitted=True,
                            reason="admitted_superseded",
                            contradiction_ids=contradiction_ids,
                            superseded_ids=superseded_ids,
                        ),
                        record=record,
                    )
                except MemoryConflictError:
                    supersede_conflict = True

    record = await memory.remember(
        content,
        kind=kind,
        metadata=metadata,
        idempotency_key=idempotency_key,
        confidence=confidence,
        observed_at=observed_at,
        valid_from=valid_from,
        valid_to=valid_to,
    )
    if supersede_conflict:
        decision = AdmissionDecision(
            admitted=True,
            reason="admitted_supersede_conflict",
            contradiction_ids=contradiction_ids,
        )
    elif contradiction_ids:
        decision = AdmissionDecision(
            admitted=True,
            reason="admitted_with_contradictions",
            contradiction_ids=contradiction_ids,
        )
    return AdmissionResult(decision=decision, record=record)


__all__ = [
    "AdmissionConfig",
    "AdmissionDecision",
    "AdmissionFilter",
    "AdmissionResult",
    "admit_or_skip",
    "evaluate",
]
