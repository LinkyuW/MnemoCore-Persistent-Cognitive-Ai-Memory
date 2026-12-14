"""Opt-in deterministic pre-write admission filter for AgentMemory.

Screens candidate memory text before persistence to keep scoped SQLite memory
free of secrets, raw stack traces, bulk code dumps, trivial chitchat, and
near-duplicate entries. Pure Python standard library plus MnemoCore's own
``BinaryHDV`` encoder.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .client import AgentMemory
from .errors import ScopeError, ValidationError
from .models import MemoryKind, MemoryRecord, MemoryScope, MemoryStatus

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
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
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
_PYTHON_FRAME_RE = re.compile(r'^\s*File "[^"]+", line \d+', re.MULTILINE)
_JS_JAVA_FRAME_RE = re.compile(
    r"^\s+at\s+(?:[\w.$<>]+\s*\([^)]*:\d+(?::\d+)?\)|\S+:\d+:\d+)",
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


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    """Outcome of evaluating one candidate memory text."""

    admitted: bool
    reason: str
    duplicate_of: str | None = None
    similarity: float | None = None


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
    """Normalize NFKC and strip Unicode Cc/Cf evasion characters (preserving newlines/tabs)."""
    normalized = unicodedata.normalize("NFKC", text)
    chars: list[str] = []
    for ch in normalized:
        cat = unicodedata.category(ch)
        if cat == "Cf":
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


def _is_commit_or_digest_hex(token: str, context_words: list[str]) -> bool:
    if not _HEX_TOKEN_RE.fullmatch(token):
        return False
    normalized_context: set[str] = set()
    for word in context_words:
        lowered = word.lower()
        normalized_context.add(lowered)
        for part in re.split(r"[^a-z0-9]+", lowered):
            if part:
                normalized_context.add(part)
        for part in re.split(r"[:/=-]+", lowered):
            if part:
                normalized_context.add(part)
    if normalized_context & _SECRET_CONTEXT_WORDS:
        return False
    return bool(normalized_context & _HEX_CONTEXT_WORDS)


def _has_high_entropy_token(text: str) -> bool:
    strip_chars = ".,;!?'\"()[]{}`<>"
    words = text.split()
    for idx, raw_word in enumerate(words):
        candidate = raw_word.strip(strip_chars)
        if (
            not candidate
            or _URL_TOKEN_RE.match(candidate)
            or _DATA_URI_RE.match(candidate)
            or _DIGEST_TOKEN_RE.match(candidate)
            or _REL_FILE_PATH_RE.match(candidate)
        ):
            continue
        prev_context = [w.strip(strip_chars) for w in words[max(0, idx - 2) : idx]]
        if "=" in candidate:
            lhs, rhs = candidate.split("=", 1)
            rhs_clean = rhs.strip(strip_chars)
            if rhs_clean.rstrip("=") and _CONFIG_KEY_RE.fullmatch(lhs):
                if (
                    not _URL_TOKEN_RE.match(rhs_clean)
                    and not _DATA_URI_RE.match(rhs_clean)
                    and not _DIGEST_TOKEN_RE.match(rhs_clean)
                    and not _REL_FILE_PATH_RE.match(rhs_clean)
                    and not _is_commit_or_digest_hex(rhs_clean, [*prev_context, lhs])
                    and _is_high_entropy_candidate(rhs_clean)
                ):
                    return True
                continue
        if not _is_commit_or_digest_hex(
            candidate, prev_context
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


def _detect_secret(text: str) -> str | None:
    sanitized = _sanitize_for_secret_scan(text)
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(sanitized):
            return label
    rejoined = _collapse_split_provider_tokens(sanitized)
    if rejoined != sanitized:
        for label, pattern in _SECRET_PATTERNS:
            if pattern.search(rejoined):
                return label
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
) -> tuple[str, float] | None:
    from mnemocore.hybrid.retrieval import BinaryHDV

    normalized_candidate = _normalize_text(text)
    candidate_vec = BinaryHDV.encode(normalized_candidate)
    bits = BinaryHDV.bits

    best_id: str | None = None
    best_similarity = -1.0

    for record_id, existing_content in _iter_existing_pairs(existing_memories):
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
            secret_kind = _detect_secret(sanitized)
            if secret_kind is not None:
                return AdmissionDecision(
                    admitted=False, reason=f"contains_secret:{secret_kind}"
                )

        if self._config.reject_chitchat and _is_chitchat(stripped):
            return AdmissionDecision(admitted=False, reason="chitchat")

        if len(stripped) < self._config.min_length:
            return AdmissionDecision(admitted=False, reason="empty_or_too_short")

        if self._config.reject_stack_traces and _is_stack_trace(stripped):
            return AdmissionDecision(admitted=False, reason="stack_trace")

        if self._config.reject_code_dumps and _is_code_dump(stripped, self._config):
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
        if self._config.dedup_enabled and existing_memories is not None:
            duplicate = _find_near_duplicate(
                text,
                existing_memories,
                threshold=self._config.dedup_threshold,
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

    active_filter = (
        admission_filter if admission_filter is not None else AdmissionFilter(config)
    )

    content_decision = active_filter.evaluate_content(content)
    if not content_decision.admitted:
        return AdmissionResult(decision=content_decision, record=None)

    existing_records: list[MemoryRecord] | None = None
    if active_filter.config.dedup_enabled:
        existing_records = await memory.list(
            status=MemoryStatus.ACTIVE,
            limit=active_filter.config.dedup_candidate_limit,
        )

    decision = active_filter.evaluate_dedup(content, existing_records)
    if not decision.admitted:
        return AdmissionResult(decision=decision, record=None)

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
    return AdmissionResult(decision=decision, record=record)


__all__ = [
    "AdmissionConfig",
    "AdmissionDecision",
    "AdmissionFilter",
    "AdmissionResult",
    "admit_or_skip",
    "evaluate",
]
