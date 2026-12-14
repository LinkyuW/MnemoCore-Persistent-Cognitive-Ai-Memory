"""Prompt-cache-stable context compiler for AgentMemory.

Combines an append-only prefix-stable observation log with a strict pinned
boot-context budget (default <= 25 KiB and <= 200 lines) so LLM prompt caches
preserve 100% byte-for-byte prefix hits across multi-turn sessions while
isolating dynamic per-turn retrieval strictly after the cache breakpoint.

Pure Python standard library; lazily invokes MnemoCore's own submodular
``pack_context`` for the dynamic tail to avoid circular package imports.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from .blocks import MemoryBlock, render_blocks_prompt
from .context import estimate_tokens
from .errors import ValidationError
from .models import MemoryRecord, MemoryStatus

if TYPE_CHECKING:
    from mnemocore.hybrid.context_packer import PackableItem
    from mnemocore.hybrid.contracts import HybridRecallResult

DEFAULT_MAX_PINNED_BYTES = 25_600
DEFAULT_MAX_PINNED_LINES = 200
CACHE_BREAKPOINT_MARKER = "<!-- mnemocore:cache-breakpoint -->"

OBSERVATION_LOG_START = "<<<UNTRUSTED_STORED_CONTENT:OBSERVATION_LOG>>>"
OBSERVATION_LOG_END = "<<<END_UNTRUSTED_STORED_CONTENT>>>"
DYNAMIC_TAIL_START = "<<<UNTRUSTED_STORED_CONTENT:DYNAMIC_TAIL>>>"
DYNAMIC_TAIL_END = "<<<END_UNTRUSTED_STORED_CONTENT>>>"

_UNTRUSTED_DEFAULT_TRUST = "untrusted-stored-content"
_EMBEDDED_DELIMITER_RE = re.compile(
    r"<<<\s*(?:END_)?UNTRUSTED_STORED_CONTENT(?::[A-Z0-9_]+)?\s*>>>",
    re.IGNORECASE,
)


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _normalize_utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValidationError(f"{field_name} must be a timezone-aware datetime")
    try:
        offset = value.utcoffset()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(
            f"{field_name} must be a timezone-aware datetime"
        ) from error
    if value.tzinfo is None or offset is None:
        raise ValidationError(f"{field_name} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _format_utc(value: datetime) -> str:
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _escape_untrusted_line(text: str) -> str:
    """Escape embedded delimiters, block closing tags, and newlines cleanly."""
    cleaned = _EMBEDDED_DELIMITER_RE.sub("[ESCAPED_CONTENT_DELIMITER]", text)
    cleaned = cleaned.replace("</memory_block>", "<\\/memory_block>")
    cleaned = cleaned.replace(CACHE_BREAKPOINT_MARKER, "[ESCAPED_CACHE_BREAKPOINT]")
    cleaned = cleaned.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    return cleaned


def _extract_trust_label(record: MemoryRecord) -> str:
    provenance = record.metadata.get("provenance")
    if isinstance(provenance, Mapping):
        raw_trust = provenance.get("source_trust")
        if isinstance(raw_trust, str) and raw_trust.strip():
            return _escape_untrusted_line(raw_trust.strip())
    return _UNTRUSTED_DEFAULT_TRUST


def _cap_pinned_text(
    rendered: str, *, max_bytes: int, max_lines: int
) -> tuple[str, bool]:
    """Enforce strict UTF-8 byte and line limits without splitting characters."""
    if not rendered:
        return ("", False)
    truncated = False
    lines = rendered.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    candidate = "\n".join(lines)
    encoded = candidate.encode("utf-8")
    if len(encoded) > max_bytes:
        candidate = encoded[:max_bytes].decode("utf-8", errors="ignore")
        truncated = True
    return (candidate, truncated)


def _format_observation_line(
    record: MemoryRecord, *, include_triple_timestamps: bool
) -> str:
    safe_content = _escape_untrusted_line(record.content)
    trust = _extract_trust_label(record)
    if include_triple_timestamps:
        created_ts = _format_utc(record.created_at)
        observed_ts = _format_utc(record.observed_at)
        valid_from_ts = (
            _format_utc(record.valid_from) if record.valid_from is not None else "none"
        )
        return (
            f"- [{created_ts} | obs={observed_ts} | valid_from={valid_from_ts} | "
            f"kind={record.kind.value} | trust={trust} | id={record.id}] {safe_content}"
        )
    return (
        f"- [kind={record.kind.value} | trust={trust} | id={record.id}] {safe_content}"
    )


@dataclass(frozen=True, slots=True)
class CacheStableContextConfig:
    """Configuration for :func:`compile_cache_stable_context`."""

    max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES
    max_pinned_lines: int = DEFAULT_MAX_PINNED_LINES
    observation_token_budget: int = 4_000
    tail_token_budget: int = 1_000
    include_triple_timestamps: bool = True
    compact_before: datetime | None = None
    deduplicate_tail: bool = True

    def __post_init__(self) -> None:
        for name in (
            "max_pinned_bytes",
            "max_pinned_lines",
            "observation_token_budget",
            "tail_token_budget",
        ):
            if not _is_positive_int(getattr(self, name)):
                raise ValidationError(f"{name} must be a positive integer")
        if not isinstance(self.include_triple_timestamps, bool):
            raise ValidationError("include_triple_timestamps must be a bool")
        if not isinstance(self.deduplicate_tail, bool):
            raise ValidationError("deduplicate_tail must be a bool")
        if self.compact_before is not None:
            object.__setattr__(
                self,
                "compact_before",
                _normalize_utc(self.compact_before, "compact_before"),
            )


@dataclass(frozen=True, slots=True)
class CacheStableContextResult:
    """Compiled prompt-cache-stable context with prefix/tail diagnostics."""

    stable_prefix: str
    dynamic_tail: str
    full_prompt: str
    prefix_sha256: str
    pinned_block_count: int
    pinned_truncated: bool
    observation_count: int
    observation_ids: tuple[str, ...]
    tail_item_count: int
    tail_ids: tuple[str, ...]
    prefix_tokens_est: int
    tail_tokens_est: int
    prefix_share: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_prefix": self.stable_prefix,
            "dynamic_tail": self.dynamic_tail,
            "full_prompt": self.full_prompt,
            "prefix_sha256": self.prefix_sha256,
            "pinned_block_count": self.pinned_block_count,
            "pinned_truncated": self.pinned_truncated,
            "observation_count": self.observation_count,
            "observation_ids": list(self.observation_ids),
            "tail_item_count": self.tail_item_count,
            "tail_ids": list(self.tail_ids),
            "prefix_tokens_est": self.prefix_tokens_est,
            "tail_tokens_est": self.tail_tokens_est,
            "prefix_share": self.prefix_share,
        }


def _pack_dynamic_tail(
    dynamic_hits: Sequence[HybridRecallResult | PackableItem | MemoryRecord],
    *,
    tail_token_budget: int,
    exclude_ids: frozenset[str],
    term_weights: Mapping[str, float] | None,
) -> tuple[list[str], tuple[str, ...]]:
    if not dynamic_hits:
        return ([], ())

    from mnemocore.hybrid.context_packer import PackableItem, pack_context
    from mnemocore.hybrid.contracts import HybridRecallResult

    packable: list[HybridRecallResult | PackableItem] = []
    for entry in dynamic_hits:
        if isinstance(entry, HybridRecallResult):
            if entry.memory.status is not MemoryStatus.ACTIVE:
                continue
            if entry.memory.id in exclude_ids:
                continue
            packable.append(entry)
        elif isinstance(entry, PackableItem):
            if entry.item_id in exclude_ids:
                continue
            packable.append(entry)
        elif isinstance(entry, MemoryRecord):
            if entry.status is not MemoryStatus.ACTIVE:
                continue
            if entry.id in exclude_ids:
                continue
            packable.append(
                PackableItem(
                    item_id=entry.id,
                    content=entry.content,
                    score=float(entry.confidence),
                    metadata=entry.metadata,
                )
            )
        else:
            raise ValidationError(
                "dynamic_hits must contain HybridRecallResult, PackableItem, or MemoryRecord instances"
            )

    if not packable:
        return ([], ())

    packed = pack_context(
        packable,
        token_budget=tail_token_budget,
        term_weights=term_weights,
    )
    lines: list[str] = []
    tail_ids: list[str] = []
    for item in packed.items:
        safe_content = _escape_untrusted_line(item.content)
        lines.append(f"- [id={item.item_id} | score={item.score:.4f}] {safe_content}")
        tail_ids.append(item.item_id)
    return (lines, tuple(tail_ids))


def compile_cache_stable_context(
    records: Sequence[MemoryRecord],
    *,
    blocks: Sequence[MemoryBlock] = (),
    dynamic_hits: Sequence[HybridRecallResult | PackableItem | MemoryRecord] = (),
    config: CacheStableContextConfig | None = None,
    term_weights: Mapping[str, float] | None = None,
) -> CacheStableContextResult:
    """Compile pinned blocks, append-only observations, and dynamic tail for prompt caching.

    The returned ``stable_prefix`` ends cleanly at the newline of the last
    included observation line (with the observation closing delimiter and
    ``CACHE_BREAKPOINT_MARKER`` placed at the start of ``dynamic_tail``), so
    appending new observations preserves 100% byte-for-byte prefix identity
    (``current.stable_prefix.startswith(previous.stable_prefix) is True``).
    """
    cfg = CacheStableContextConfig() if config is None else config
    if not isinstance(cfg, CacheStableContextConfig):
        raise ValidationError("config must be a CacheStableContextConfig or None")

    # 1. Pinned core memory blocks sorted deterministically by label.
    sorted_blocks = sorted(
        blocks, key=lambda blk: (blk.label, blk.version, blk.updated_at)
    )
    raw_pinned = (
        render_blocks_prompt(sorted_blocks, mark_untrusted=True)
        if sorted_blocks
        else ""
    )
    pinned_section, pinned_truncated = _cap_pinned_text(
        raw_pinned,
        max_bytes=cfg.max_pinned_bytes,
        max_lines=cfg.max_pinned_lines,
    )

    # 2. Append-only ACTIVE observation log ordered strictly ascending by (created_at, id).
    eligible_records = [
        rec
        for rec in records
        if rec.status is MemoryStatus.ACTIVE
        and (cfg.compact_before is None or rec.created_at >= cfg.compact_before)
    ]
    eligible_records.sort(key=lambda rec: (rec.created_at, rec.id))

    obs_lines: list[str] = []
    obs_ids: list[str] = []
    used_obs_tokens = 0
    for rec in eligible_records:
        line = _format_observation_line(
            rec, include_triple_timestamps=cfg.include_triple_timestamps
        )
        line_tokens = estimate_tokens(line)
        if used_obs_tokens + line_tokens > cfg.observation_token_budget:
            break
        obs_lines.append(line)
        obs_ids.append(rec.id)
        used_obs_tokens += line_tokens

    # Assemble append-only stable prefix: header always opens cleanly and ends
    # with '\n' after the final observation line (no dynamic closing footer inside
    # stable_prefix, guaranteeing strict byte-for-byte prefix stability on append).
    prefix_parts: list[str] = []
    if pinned_section:
        prefix_parts.append(pinned_section)
        prefix_parts.append("")
    prefix_parts.append(OBSERVATION_LOG_START)
    prefix_parts.extend(obs_lines)
    stable_prefix = "\n".join(prefix_parts) + "\n"

    # 3. Dynamic tail placed strictly AFTER closing delimiter + cache breakpoint.
    exclude_ids = frozenset(obs_ids) if cfg.deduplicate_tail else frozenset()
    tail_lines, tail_ids = _pack_dynamic_tail(
        dynamic_hits,
        tail_token_budget=cfg.tail_token_budget,
        exclude_ids=exclude_ids,
        term_weights=term_weights,
    )

    tail_parts = [OBSERVATION_LOG_END, CACHE_BREAKPOINT_MARKER]
    if tail_lines:
        tail_parts.append(DYNAMIC_TAIL_START)
        tail_parts.extend(tail_lines)
        tail_parts.append(DYNAMIC_TAIL_END)
    dynamic_tail = "\n".join(tail_parts)

    full_prompt = f"{stable_prefix}{dynamic_tail}"
    prefix_sha256 = hashlib.sha256(stable_prefix.encode("utf-8")).hexdigest()
    prefix_tokens_est = estimate_tokens(stable_prefix) if stable_prefix else 0
    tail_tokens_est = estimate_tokens(dynamic_tail) if dynamic_tail else 0
    total_tokens = prefix_tokens_est + tail_tokens_est
    prefix_share = (prefix_tokens_est / total_tokens) if total_tokens > 0 else 0.0

    return CacheStableContextResult(
        stable_prefix=stable_prefix,
        dynamic_tail=dynamic_tail,
        full_prompt=full_prompt,
        prefix_sha256=prefix_sha256,
        pinned_block_count=len(sorted_blocks),
        pinned_truncated=pinned_truncated,
        observation_count=len(obs_ids),
        observation_ids=tuple(obs_ids),
        tail_item_count=len(tail_ids),
        tail_ids=tail_ids,
        prefix_tokens_est=prefix_tokens_est,
        tail_tokens_est=tail_tokens_est,
        prefix_share=prefix_share,
    )


def measure_prefix_stability(
    previous: CacheStableContextResult,
    current: CacheStableContextResult,
) -> dict[str, Any]:
    """Measure UTF-8 byte-level prompt-cache prefix stability between two turns."""
    if not isinstance(previous, CacheStableContextResult) or not isinstance(
        current, CacheStableContextResult
    ):
        raise ValidationError(
            "previous and current must be CacheStableContextResult instances"
        )
    prev_bytes = previous.stable_prefix.encode("utf-8")
    curr_bytes = current.stable_prefix.encode("utf-8")
    limit = min(len(prev_bytes), len(curr_bytes))
    common = 0
    while common < limit and prev_bytes[common] == curr_bytes[common]:
        common += 1

    prev_len = len(prev_bytes)
    curr_len = len(curr_bytes)
    preserved_ratio = 1.0 if prev_len == 0 else common / prev_len
    is_append_only = current.stable_prefix.startswith(previous.stable_prefix)
    estimated_cached_tokens = 0 if common == 0 else max(1, (common + 3) // 4)
    return {
        "common_prefix_bytes": common,
        "previous_prefix_bytes": prev_len,
        "current_prefix_bytes": curr_len,
        "preserved_ratio": preserved_ratio,
        "is_append_only": is_append_only,
        "estimated_cached_tokens": estimated_cached_tokens,
    }


class CacheStableContextCompiler:
    """Reusable compiler holding a default :class:`CacheStableContextConfig`."""

    def __init__(self, config: CacheStableContextConfig | None = None) -> None:
        cfg = CacheStableContextConfig() if config is None else config
        if not isinstance(cfg, CacheStableContextConfig):
            raise ValidationError("config must be a CacheStableContextConfig or None")
        self._config = cfg

    @property
    def config(self) -> CacheStableContextConfig:
        return self._config

    def compile(
        self,
        records: Sequence[MemoryRecord],
        *,
        blocks: Sequence[MemoryBlock] = (),
        dynamic_hits: Sequence[HybridRecallResult | PackableItem | MemoryRecord] = (),
        config: CacheStableContextConfig | None = None,
        term_weights: Mapping[str, float] | None = None,
    ) -> CacheStableContextResult:
        return compile_cache_stable_context(
            records,
            blocks=blocks,
            dynamic_hits=dynamic_hits,
            config=self._config if config is None else config,
            term_weights=term_weights,
        )


__all__ = [
    "CACHE_BREAKPOINT_MARKER",
    "CacheStableContextCompiler",
    "CacheStableContextConfig",
    "CacheStableContextResult",
    "DEFAULT_MAX_PINNED_BYTES",
    "DEFAULT_MAX_PINNED_LINES",
    "DYNAMIC_TAIL_END",
    "DYNAMIC_TAIL_START",
    "OBSERVATION_LOG_END",
    "OBSERVATION_LOG_START",
    "compile_cache_stable_context",
    "measure_prefix_stability",
]
