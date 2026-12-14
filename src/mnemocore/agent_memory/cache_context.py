"""Prompt-cache-stable context compiler for AgentMemory.

Combines an append-only prefix-stable observation log with a strict pinned
boot-context budget (default <= 25 KiB and <= 200 lines) so LLM prompt caches
preserve byte-for-byte prefix hits across multi-turn sessions while isolating
dynamic per-turn retrieval strictly after the cache breakpoint.

Prefix stability is guaranteed ONLY for pure appends: new ACTIVE observations
(and untouched pinned blocks) are appended after the previous
``stable_prefix``, so ``current.stable_prefix.startswith(previous.stable_prefix)``
stays ``True`` and :func:`measure_prefix_stability` reports
``preserved_ratio == 1.0``.  The prefix is NOT stable when existing content
changes.  :attr:`CacheStableContextResult.prefix_invalidated` flags the
operations that break it, all of which are detectable from the compile inputs:

- quarantine / forget / supersede / contradict of a supplied record (any
  non-ACTIVE record in the input drops its observation line);
- restore of a quarantined record (the re-added line is marked with a
  ``quarantined:<ts>:<reason>`` caveat, detectable via ``history_by_id``
  QUARANTINED entries or a ``quarantined:`` provenance caveat);
- compaction cutoffs (``compact_before`` drops earlier observations);
- pinned block rewrites (any block with ``version > 1`` has changed rendered
  bytes; even an identical rewrite bumps the version attribute);
- backdated imports (a record whose ``created_at`` sorts before an
  already-seen record inserts mid-log) and caller-side filtering such as
  ``hidden_for`` — these are only visible across turns, via
  :func:`measure_prefix_stability` (``is_append_only is False``).

Pure Python standard library; lazily invokes MnemoCore's own submodular
``pack_context`` for the dynamic tail to avoid circular package imports.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from .blocks import MemoryBlock, render_blocks_prompt
from .context import estimate_tokens
from .errors import ValidationError
from .models import (
    MemoryEventType,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryRecord,
    MemoryStatus,
)
from .untrusted import escape_untrusted_line as _escape_untrusted_line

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

# Explicit, trusted-framing truncation notices emitted in the dynamic tail
# (never inside ``stable_prefix``, so prefix bytes stay append-only).  Every
# dropped item is accounted for here together with the boolean flags and
# included-vs-supplied counts on ``CacheStableContextResult``.
TRUNCATION_NOTICE_PREFIX = "<!-- mnemocore:truncation "

_UNTRUSTED_DEFAULT_TRUST = "untrusted-stored-content"
_QUARANTINE_CAVEAT_PREFIX = "quarantined:"


def _truncation_notice(kind: str, kept: int, supplied: int) -> str:
    """Render one explicit truncation notice for the dynamic tail."""
    return f"{TRUNCATION_NOTICE_PREFIX}{kind} kept={kept} of={supplied} -->"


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


def _extract_provenance_view(
    record: MemoryRecord,
) -> tuple[str, str | None, tuple[str, ...]]:
    """Return ``(trust_label, origin, caveats)`` from record provenance metadata.

    Fails closed: a missing or malformed provenance envelope yields the default
    untrusted trust label, no origin, and no caveats.  Raw values are returned
    unescaped; callers escape via :func:`escape_untrusted_line` at render time.
    """
    provenance = record.metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        return (_UNTRUSTED_DEFAULT_TRUST, None, ())
    raw_trust = provenance.get("source_trust")
    trust = (
        raw_trust.strip()
        if isinstance(raw_trust, str) and raw_trust.strip()
        else _UNTRUSTED_DEFAULT_TRUST
    )
    raw_origin = provenance.get("origin")
    origin = (
        raw_origin.strip()
        if isinstance(raw_origin, str) and raw_origin.strip()
        else None
    )
    caveats: list[str] = []
    raw_caveats = provenance.get("caveats", ())
    if isinstance(raw_caveats, Sequence) and not isinstance(raw_caveats, (str, bytes)):
        seen: set[str] = set()
        for item in raw_caveats:
            if isinstance(item, str) and item.strip() and item.strip() not in seen:
                seen.add(item.strip())
                caveats.append(item.strip())
    return (trust, origin, tuple(caveats))


def _extract_trust_label(record: MemoryRecord) -> str:
    trust, _origin, _caveats = _extract_provenance_view(record)
    return _escape_untrusted_line(trust)


def quarantine_restore_caveat(entry: MemoryHistoryEntry) -> str:
    """Format the ``quarantined:<ts>:<reason>`` caveat for a QUARANTINED history entry.

    Appended to an observation line when a record was restored to ACTIVE after
    quarantine, so the prompt never silently forgets the quarantine event.
    """
    if not isinstance(entry, MemoryHistoryEntry):
        raise ValidationError("entry must be a MemoryHistoryEntry")
    reason = entry.details.get("reason") if isinstance(entry.details, Mapping) else None
    clean_reason = (
        reason.strip() if isinstance(reason, str) and reason.strip() else "unspecified"
    )
    return f"{_QUARANTINE_CAVEAT_PREFIX}{_format_utc(entry.created_at)}:{clean_reason}"


def _latest_quarantine_caveat(
    history: Sequence[MemoryHistoryEntry] | None,
) -> str | None:
    """Return the newest ``quarantined:<ts>:<reason>`` caveat from *history*, if any."""
    if not history:
        return None
    quarantined = [
        entry
        for entry in history
        if isinstance(entry, MemoryHistoryEntry)
        and entry.action is MemoryEventType.QUARANTINED
    ]
    if not quarantined:
        return None
    latest = max(quarantined, key=lambda entry: (entry.created_at, entry.id))
    return quarantine_restore_caveat(latest)


_MEMORY_BLOCK_CLOSE_TAG = "</memory_block>"


def _cap_pinned_section(
    rendered: str,
    supplied_count: int,
    *,
    max_bytes: int,
    max_lines: int,
) -> tuple[str, bool, int]:
    """Enforce strict UTF-8 byte and line limits without splitting characters.

    Returns ``(section, truncated, included_blocks)``.  When the byte/line cap
    would cut a block in half, the section is cut back to the last complete
    ``</memory_block>`` so the pinned prefix never ends with an unclosed block
    tag; the dropped trailing blocks are reported via ``truncated`` and the
    included-vs-supplied counts (and an explicit truncation notice emitted by
    the caller), never dropped silently.
    """
    if not rendered:
        return ("", False, 0)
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
    if truncated:
        last_close = candidate.rfind(_MEMORY_BLOCK_CLOSE_TAG)
        if last_close != -1:
            candidate = candidate[: last_close + len(_MEMORY_BLOCK_CLOSE_TAG)]
        elif candidate:
            # The very first block did not fit: keep the section well-formed
            # (empty) rather than emitting an unclosed <memory_block> tag.
            candidate = ""
    included = candidate.count(_MEMORY_BLOCK_CLOSE_TAG) if candidate else 0
    if included > supplied_count:
        included = supplied_count
    return (candidate, truncated, included)


def _render_caveat_field(
    caveats: Sequence[str], *, max_caveats: int, max_caveat_chars: int
) -> str:
    """Render budgeted, escaped caveats; never silently drop the remainder."""
    rendered: list[str] = []
    for caveat in list(caveats)[:max_caveats]:
        safe = _escape_untrusted_line(caveat)
        if len(safe) > max_caveat_chars:
            safe = safe[:max_caveat_chars] + "...(cut)"
        rendered.append(safe)
    hidden = len(caveats) - len(rendered)
    if hidden > 0:
        rendered.append(f"+{hidden} more")
    return ";".join(rendered)


def _format_observation_line(
    record: MemoryRecord,
    *,
    include_triple_timestamps: bool,
    max_caveats: int,
    max_caveat_chars: int,
    extra_caveats: Sequence[str] = (),
) -> str:
    safe_content = _escape_untrusted_line(record.content)
    safe_id = _escape_untrusted_line(record.id)
    kind_raw = (
        record.kind.value if isinstance(record.kind, MemoryKind) else str(record.kind)
    )
    safe_kind = _escape_untrusted_line(kind_raw)
    trust_raw, origin, caveats = _extract_provenance_view(record)
    fields: list[str] = []
    if include_triple_timestamps:
        created_ts = _format_utc(record.created_at)
        observed_ts = _format_utc(record.observed_at)
        valid_from_ts = (
            _format_utc(record.valid_from) if record.valid_from is not None else "none"
        )
        fields.append(f"{created_ts} | obs={observed_ts} | valid_from={valid_from_ts}")
    fields.append(f"kind={safe_kind}")
    fields.append(f"trust={_escape_untrusted_line(trust_raw)}")
    if origin is not None:
        fields.append(f"origin={_escape_untrusted_line(origin)}")
    all_caveats = [*caveats, *extra_caveats]
    if all_caveats:
        fields.append(
            "caveats="
            + _render_caveat_field(
                all_caveats,
                max_caveats=max_caveats,
                max_caveat_chars=max_caveat_chars,
            )
        )
    fields.append(f"id={safe_id}")
    return f"- [{' | '.join(fields)}] {safe_content}"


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
    max_caveats_per_record: int = 8
    max_caveat_chars: int = 200

    def __post_init__(self) -> None:
        for name in (
            "max_pinned_bytes",
            "max_pinned_lines",
            "observation_token_budget",
            "tail_token_budget",
            "max_caveats_per_record",
            "max_caveat_chars",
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
    """Compiled prompt-cache-stable context with prefix/tail diagnostics.

    ``pinned_block_count`` counts blocks actually INCLUDED in
    ``stable_prefix`` (complete ``<memory_block>`` elements);
    ``pinned_blocks_supplied`` counts the blocks passed in.  Likewise
    ``observation_count`` / ``tail_item_count`` count included items and the
    ``*_supplied`` fields count what was eligible before budget truncation.
    ``prefix_invalidated`` is True when the inputs show history that breaks
    byte-for-byte prefix stability (see the module docstring for the exact
    list of invalidating operations).
    """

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
    prefix_invalidated: bool = False
    pinned_blocks_supplied: int = 0
    observation_count_supplied: int = 0
    observation_truncated: bool = False
    tail_items_supplied: int = 0
    tail_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_prefix": self.stable_prefix,
            "dynamic_tail": self.dynamic_tail,
            "full_prompt": self.full_prompt,
            "prefix_sha256": self.prefix_sha256,
            "pinned_block_count": self.pinned_block_count,
            "pinned_blocks_supplied": self.pinned_blocks_supplied,
            "pinned_truncated": self.pinned_truncated,
            "observation_count": self.observation_count,
            "observation_count_supplied": self.observation_count_supplied,
            "observation_truncated": self.observation_truncated,
            "observation_ids": list(self.observation_ids),
            "tail_item_count": self.tail_item_count,
            "tail_items_supplied": self.tail_items_supplied,
            "tail_truncated": self.tail_truncated,
            "tail_ids": list(self.tail_ids),
            "prefix_tokens_est": self.prefix_tokens_est,
            "tail_tokens_est": self.tail_tokens_est,
            "prefix_share": self.prefix_share,
            "prefix_invalidated": self.prefix_invalidated,
        }


def _pack_dynamic_tail(
    dynamic_hits: Sequence[HybridRecallResult | PackableItem | MemoryRecord],
    *,
    tail_token_budget: int,
    exclude_ids: frozenset[str],
    term_weights: Mapping[str, float] | None,
) -> tuple[list[str], tuple[str, ...], int, bool]:
    """Pack the dynamic tail; returns (lines, ids, supplied, truncated)."""
    if not dynamic_hits:
        return ([], (), 0, False)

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
        return ([], (), 0, False)

    packed = pack_context(
        packable,
        token_budget=tail_token_budget,
        term_weights=term_weights,
    )
    lines: list[str] = []
    tail_ids: list[str] = []
    for item in packed.items:
        safe_content = _escape_untrusted_line(item.content)
        safe_item_id = _escape_untrusted_line(item.item_id)
        lines.append(f"- [id={safe_item_id} | score={item.score:.4f}] {safe_content}")
        tail_ids.append(item.item_id)
    supplied = len(packable)
    included = len(tail_ids)
    truncated = included < supplied
    return (lines, tuple(tail_ids), supplied, truncated)


def compile_cache_stable_context(
    records: Sequence[MemoryRecord],
    *,
    blocks: Sequence[MemoryBlock] = (),
    dynamic_hits: Sequence[HybridRecallResult | PackableItem | MemoryRecord] = (),
    config: CacheStableContextConfig | None = None,
    term_weights: Mapping[str, float] | None = None,
    history_by_id: Mapping[str, Sequence[MemoryHistoryEntry]] | None = None,
) -> CacheStableContextResult:
    """Compile pinned blocks, append-only observations, and dynamic tail for prompt caching.

    The returned ``stable_prefix`` ends cleanly at the newline of the last
    included observation line (with the observation closing delimiter and
    ``CACHE_BREAKPOINT_MARKER`` placed at the start of ``dynamic_tail``), so
    PURE APPENDS of new ACTIVE observations preserve byte-for-byte prefix
    identity (``current.stable_prefix.startswith(previous.stable_prefix) is
    True``).  Any mutation of existing content — quarantine/forget/restore/
    supersede/contradict, block rewrites, compaction cutoffs, backdated imports,
    or caller-side filtering such as ``hidden_for`` — invalidates the prefix;
    ``CacheStableContextResult.prefix_invalidated`` reports when the supplied
    inputs show such history (see the module docstring for the exact list).

    Provenance ``origin`` and ``caveats`` from ``record.metadata['provenance']``
    are rendered on each observation line (escaped and budgeted via
    ``max_caveats_per_record`` / ``max_caveat_chars``).  When ``history_by_id``
    maps a record ID to its :class:`MemoryHistoryEntry` sequence and contains a
    QUARANTINED entry for an ACTIVE (i.e. restored) record, a
    ``quarantined:<ts>:<reason>`` caveat is appended to its line.

    Truncation is never silent: the result carries ``*_truncated`` flags plus
    included-vs-supplied counts, and explicit ``mnemocore:truncation`` notices
    are emitted in the dynamic tail.
    """
    cfg = CacheStableContextConfig() if config is None else config
    if not isinstance(cfg, CacheStableContextConfig):
        raise ValidationError("config must be a CacheStableContextConfig or None")
    if history_by_id is not None and not isinstance(history_by_id, Mapping):
        raise ValidationError("history_by_id must be a mapping or None")

    # 1. Pinned core memory blocks sorted deterministically by label.
    sorted_blocks = sorted(
        blocks, key=lambda blk: (blk.label, blk.version, blk.updated_at)
    )
    raw_pinned = (
        render_blocks_prompt(sorted_blocks, mark_untrusted=True)
        if sorted_blocks
        else ""
    )
    pinned_blocks_supplied = len(sorted_blocks)
    pinned_section, pinned_truncated, pinned_included = _cap_pinned_section(
        raw_pinned,
        pinned_blocks_supplied,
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
    observation_count_supplied = len(eligible_records)

    obs_lines: list[str] = []
    obs_ids: list[str] = []
    used_obs_tokens = 0
    for rec in eligible_records:
        restore_caveat = _latest_quarantine_caveat(
            history_by_id.get(rec.id) if history_by_id is not None else None
        )
        extra_caveats = (restore_caveat,) if restore_caveat is not None else ()
        line = _format_observation_line(
            rec,
            include_triple_timestamps=cfg.include_triple_timestamps,
            max_caveats=cfg.max_caveats_per_record,
            max_caveat_chars=cfg.max_caveat_chars,
            extra_caveats=extra_caveats,
        )
        line_tokens = estimate_tokens(line)
        if used_obs_tokens + line_tokens > cfg.observation_token_budget:
            # Keep the oldest observations (prefix-stable) and flag the rest as
            # explicitly truncated instead of dropping them silently.
            break
        obs_lines.append(line)
        obs_ids.append(rec.id)
        used_obs_tokens += line_tokens
    observation_truncated = len(obs_ids) < observation_count_supplied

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
    tail_lines, tail_ids, tail_items_supplied, tail_truncated = _pack_dynamic_tail(
        dynamic_hits,
        tail_token_budget=cfg.tail_token_budget,
        exclude_ids=exclude_ids,
        term_weights=term_weights,
    )

    tail_parts = [OBSERVATION_LOG_END, CACHE_BREAKPOINT_MARKER]
    # Explicit truncation notices live in the trusted dynamic tail so the
    # stable prefix bytes stay append-only.
    if pinned_truncated:
        tail_parts.append(
            _truncation_notice("pinned_blocks", pinned_included, pinned_blocks_supplied)
        )
    if observation_truncated:
        tail_parts.append(
            _truncation_notice("observations", len(obs_ids), observation_count_supplied)
        )
    if tail_truncated:
        tail_parts.append(
            _truncation_notice("tail_items", len(tail_ids), tail_items_supplied)
        )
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

    # 4. Prefix invalidation: any supplied input that proves the log/blocks are
    # not a pure append of what a previous turn would have compiled.
    prefix_invalidated = cfg.compact_before is not None
    if not prefix_invalidated:
        for rec in records:
            if rec.status is not MemoryStatus.ACTIVE:
                prefix_invalidated = True
                break
    if not prefix_invalidated:
        for blk in sorted_blocks:
            if blk.version > 1:
                prefix_invalidated = True
                break
    if not prefix_invalidated:
        for rec in eligible_records:
            if rec.superseded_at is not None:
                prefix_invalidated = True
                break
            _trust, _origin, caveats = _extract_provenance_view(rec)
            if any(c.startswith(_QUARANTINE_CAVEAT_PREFIX) for c in caveats):
                prefix_invalidated = True
                break
            if (
                history_by_id is not None
                and _latest_quarantine_caveat(history_by_id.get(rec.id)) is not None
            ):
                prefix_invalidated = True
                break

    return CacheStableContextResult(
        stable_prefix=stable_prefix,
        dynamic_tail=dynamic_tail,
        full_prompt=full_prompt,
        prefix_sha256=prefix_sha256,
        pinned_block_count=pinned_included,
        pinned_truncated=pinned_truncated,
        observation_count=len(obs_ids),
        observation_ids=tuple(obs_ids),
        tail_item_count=len(tail_ids),
        tail_ids=tail_ids,
        prefix_tokens_est=prefix_tokens_est,
        tail_tokens_est=tail_tokens_est,
        prefix_share=prefix_share,
        prefix_invalidated=prefix_invalidated,
        pinned_blocks_supplied=pinned_blocks_supplied,
        observation_count_supplied=observation_count_supplied,
        observation_truncated=observation_truncated,
        tail_items_supplied=tail_items_supplied,
        tail_truncated=tail_truncated,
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
        history_by_id: Mapping[str, Sequence[MemoryHistoryEntry]] | None = None,
    ) -> CacheStableContextResult:
        return compile_cache_stable_context(
            records,
            blocks=blocks,
            dynamic_hits=dynamic_hits,
            config=self._config if config is None else config,
            term_weights=term_weights,
            history_by_id=history_by_id,
        )


__all__ = [
    "CACHE_BREAKPOINT_MARKER",
    "TRUNCATION_NOTICE_PREFIX",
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
    "quarantine_restore_caveat",
]
