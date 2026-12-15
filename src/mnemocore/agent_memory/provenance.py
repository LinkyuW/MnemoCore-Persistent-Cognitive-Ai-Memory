"""OWASP ASI06 provenance tracking, monotonic taint propagation, and quarantine forensics.

Provides:
- ``SourceTrust`` ordered trust levels and fail-closed extraction helpers.
- ``Provenance`` immutable metadata carrier preventing trust laundering and
  authority collapse (preserving source caveats and ancestry across derivations).
- ``derive_provenance`` monotonic minimum-rank derivation helper.
- ``DownstreamBlastRadius`` cycle-safe BFS blast-radius inspection.
- Quarantine-reason sanitization. The SQLite quarantine / restore /
  derived-write / downstream-trace operations live in ``sqlite_provenance``.
"""

from __future__ import annotations

import unicodedata
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Optional

from .errors import ValidationError
from .models import MemoryRecord, MemoryStatus

MAX_ORIGIN_LENGTH = 256
MAX_CAVEAT_COUNT = 64
MAX_CAVEAT_LENGTH = 512


class SourceTrust(str, Enum):
    """Ordered trust levels for memory provenance (lowest rank = least trusted)."""

    EXTERNAL_UNTRUSTED = "external_untrusted"
    TOOL_OUTPUT = "tool_output"
    DERIVED_SUMMARY = "derived_summary"
    VERIFIED_CODE = "verified_code"
    USER_DIRECT = "user_direct"

    @property
    def rank(self) -> int:
        return _SOURCE_TRUST_RANKS[self]


_SOURCE_TRUST_RANKS: dict[SourceTrust, int] = {
    SourceTrust.EXTERNAL_UNTRUSTED: 1,
    SourceTrust.TOOL_OUTPUT: 2,
    SourceTrust.DERIVED_SUMMARY: 2,
    SourceTrust.VERIFIED_CODE: 3,
    SourceTrust.USER_DIRECT: 4,
}


def _has_control_or_format(text: str) -> bool:
    return any(unicodedata.category(ch) in ("Cc", "Cf") for ch in text)


def _sanitize_untrusted_provenance_text(value: str, max_length: int) -> str | None:
    """Fail-closed sanitizer for untrusted stored provenance fields (from_mapping)."""
    escaped = value.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    cleaned = "".join(
        ch for ch in escaped if unicodedata.category(ch) not in ("Cc", "Cf")
    ).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]
    return cleaned


def _dedupe_non_blank_strings(values: Sequence[Any]) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or cleaned in seen_set:
            continue
        seen_set.add(cleaned)
        seen.append(cleaned)
    return tuple(seen)


@dataclass(frozen=True, slots=True)
class Provenance:
    """Immutable provenance envelope stored under ``record.metadata['provenance']``.

    ``attested`` is True only when the record entered through a
    ``signing_key``-verified bundle import or was minted by
    ``remember_derived``; caller-asserted provenance is rejected on every
    write path, so ``attested`` can never be forged by request metadata.
    """

    source_trust: SourceTrust
    derived_from: tuple[str, ...] = ()
    origin: str | None = None
    caveats: tuple[str, ...] = ()
    attested: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source_trust, SourceTrust):
            try:
                coerced = SourceTrust(str(self.source_trust))
            except ValueError as error:
                raise ValidationError(
                    f"source_trust must be a valid SourceTrust, got {self.source_trust!r}"
                ) from error
            object.__setattr__(self, "source_trust", coerced)

        if not isinstance(self.attested, bool):
            raise ValidationError("attested must be a bool")

        if not isinstance(self.derived_from, Sequence) or isinstance(
            self.derived_from, (str, bytes)
        ):
            raise ValidationError("derived_from must be a sequence of strings")
        normalized_sources: list[str] = []
        source_seen: set[str] = set()
        for item in self.derived_from:
            if not isinstance(item, str) or not item.strip():
                raise ValidationError("derived_from entries must be non-blank strings")
            cleaned = item.strip()
            if cleaned not in source_seen:
                source_seen.add(cleaned)
                normalized_sources.append(cleaned)
        object.__setattr__(self, "derived_from", tuple(normalized_sources))

        if self.origin is not None:
            if not isinstance(self.origin, str):
                raise ValidationError("origin must be a string or None")
            cleaned_origin = self.origin.strip()
            if cleaned_origin:
                if len(cleaned_origin) > MAX_ORIGIN_LENGTH:
                    raise ValidationError(
                        f"origin must be at most {MAX_ORIGIN_LENGTH} characters"
                    )
                if _has_control_or_format(cleaned_origin):
                    raise ValidationError(
                        "origin must not contain control or format characters"
                    )
            object.__setattr__(
                self, "origin", cleaned_origin if cleaned_origin else None
            )

        if not isinstance(self.caveats, Sequence) or isinstance(
            self.caveats, (str, bytes)
        ):
            raise ValidationError("caveats must be a sequence of strings")
        normalized_caveats: list[str] = []
        caveat_seen: set[str] = set()
        for item in self.caveats:
            if not isinstance(item, str) or not item.strip():
                raise ValidationError("caveats entries must be non-blank strings")
            cleaned = item.strip()
            if len(cleaned) > MAX_CAVEAT_LENGTH:
                raise ValidationError(
                    f"caveats entries must be at most {MAX_CAVEAT_LENGTH} characters"
                )
            if _has_control_or_format(cleaned):
                raise ValidationError(
                    "caveats entries must not contain control or format characters"
                )
            if cleaned not in caveat_seen:
                caveat_seen.add(cleaned)
                normalized_caveats.append(cleaned)
        if len(normalized_caveats) > MAX_CAVEAT_COUNT:
            raise ValidationError(
                f"caveats must contain at most {MAX_CAVEAT_COUNT} entries"
            )
        object.__setattr__(self, "caveats", tuple(normalized_caveats))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_trust": self.source_trust.value,
            "derived_from": list(self.derived_from),
            "origin": self.origin,
            "caveats": list(self.caveats),
            "attested": self.attested,
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> Provenance:
        """Parse a provenance mapping, failing closed to ``EXTERNAL_UNTRUSTED``."""
        if not isinstance(mapping, Mapping):
            return cls(source_trust=SourceTrust.EXTERNAL_UNTRUSTED)

        raw_trust = mapping.get("source_trust")
        if isinstance(raw_trust, SourceTrust):
            trust = raw_trust
        elif isinstance(raw_trust, str):
            try:
                trust = SourceTrust(raw_trust.strip())
            except ValueError:
                trust = SourceTrust.EXTERNAL_UNTRUSTED
        else:
            trust = SourceTrust.EXTERNAL_UNTRUSTED

        raw_derived = mapping.get("derived_from", ())
        derived_from: tuple[str, ...]
        if isinstance(raw_derived, Sequence) and not isinstance(
            raw_derived, (str, bytes)
        ):
            derived_from = _dedupe_non_blank_strings(raw_derived)
        else:
            derived_from = ()

        raw_origin = mapping.get("origin")
        origin = (
            _sanitize_untrusted_provenance_text(raw_origin, MAX_ORIGIN_LENGTH)
            if isinstance(raw_origin, str)
            else None
        )

        raw_caveats = mapping.get("caveats", ())
        caveats_list: list[str] = []
        if isinstance(raw_caveats, Sequence) and not isinstance(
            raw_caveats, (str, bytes)
        ):
            seen_caveats: set[str] = set()
            for item in raw_caveats:
                if not isinstance(item, str):
                    continue
                sanitized = _sanitize_untrusted_provenance_text(item, MAX_CAVEAT_LENGTH)
                if sanitized is None or sanitized in seen_caveats:
                    continue
                seen_caveats.add(sanitized)
                caveats_list.append(sanitized)
                if len(caveats_list) >= MAX_CAVEAT_COUNT:
                    break
        caveats = tuple(caveats_list)

        raw_attested = mapping.get("attested", False)
        attested = raw_attested if isinstance(raw_attested, bool) else False

        return cls(
            source_trust=trust,
            derived_from=derived_from,
            origin=origin,
            caveats=caveats,
            attested=attested,
        )


def extract_provenance(record: MemoryRecord) -> Provenance | None:
    """Extract ``Provenance`` from ``record.metadata``, failing closed if malformed."""
    if not isinstance(record, MemoryRecord):
        raise TypeError("record must be a MemoryRecord")
    if "provenance" not in record.metadata:
        return None
    raw = record.metadata["provenance"]
    if raw is None:
        return None
    if isinstance(raw, Provenance):
        return raw
    if not isinstance(raw, Mapping):
        return Provenance(source_trust=SourceTrust.EXTERNAL_UNTRUSTED)
    return Provenance.from_mapping(raw)


def extract_trust(
    record: MemoryRecord,
    *,
    default: SourceTrust = SourceTrust.EXTERNAL_UNTRUSTED,
) -> SourceTrust:
    """Return ``record`` trust level, failing closed to ``EXTERNAL_UNTRUSTED``."""
    if not isinstance(default, SourceTrust):
        raise ValidationError("default must be a SourceTrust")
    provenance = extract_provenance(record)
    if provenance is None:
        return default
    return provenance.source_trust


def derive_provenance(
    sources: Sequence[MemoryRecord],
    *,
    requested_trust: SourceTrust = SourceTrust.DERIVED_SUMMARY,
    origin: str | None = None,
    extra_caveats: Sequence[str] = (),
) -> Provenance:
    """Compute monotonic derived provenance without trust laundering or caveat loss.

    The effective trust is never higher than the minimum trust rank across
    ``requested_trust`` and every source record's extracted trust. All source
    caveats and ``extra_caveats`` are preserved and deduplicated.
    """
    if not isinstance(requested_trust, SourceTrust):
        raise ValidationError("requested_trust must be a SourceTrust")
    if isinstance(extra_caveats, (str, bytes)) or not isinstance(
        extra_caveats, Sequence
    ):
        raise ValidationError("extra_caveats must be a sequence of strings")
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
        raise ValidationError("sources must be a sequence of MemoryRecord instances")

    source_list = tuple(sources)
    if not source_list:
        raise ValidationError(
            "sources must be a non-empty sequence of MemoryRecord instances"
        )
    derived_ids: list[str] = []
    seen_ids: set[str] = set()
    source_trusts: list[SourceTrust] = []
    caveats: list[str] = []
    seen_caveats: set[str] = set()

    for source in source_list:
        if not isinstance(source, MemoryRecord):
            raise TypeError("sources must contain only MemoryRecord instances")
        if source.id not in seen_ids:
            seen_ids.add(source.id)
            derived_ids.append(source.id)
        prov = extract_provenance(source)
        trust = (
            prov.source_trust if prov is not None else SourceTrust.EXTERNAL_UNTRUSTED
        )
        source_trusts.append(trust)
        if prov is not None:
            for caveat in prov.caveats:
                if caveat not in seen_caveats:
                    seen_caveats.add(caveat)
                    caveats.append(caveat)

    for raw_caveat in extra_caveats:
        if not isinstance(raw_caveat, str) or not raw_caveat.strip():
            raise ValidationError("extra_caveats entries must be non-blank strings")
        cleaned = raw_caveat.strip()
        if cleaned not in seen_caveats:
            seen_caveats.add(cleaned)
            caveats.append(cleaned)

    effective_trust = requested_trust
    if source_trusts:
        # Canonical tie-break: equal ranks (e.g. TOOL_OUTPUT vs DERIVED_SUMMARY)
        # resolve by enum name so the persisted label never depends on input order.
        min_source_trust = min(source_trusts, key=lambda t: (t.rank, t.name))
        if min_source_trust.rank < requested_trust.rank:
            effective_trust = min_source_trust

    return Provenance(
        source_trust=effective_trust,
        derived_from=tuple(derived_ids),
        origin=origin,
        caveats=tuple(caveats),
    )


@dataclass(frozen=True, slots=True)
class DownstreamBlastRadius:
    """Transitive derivation blast radius rooted at one memory ID."""

    root_id: str
    affected_ids: tuple[str, ...]
    depth_by_id: Mapping[str, int]
    active_affected_ids: tuple[str, ...]
    quarantined_affected_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "affected_ids", tuple(self.affected_ids))
        object.__setattr__(self, "active_affected_ids", tuple(self.active_affected_ids))
        object.__setattr__(
            self, "quarantined_affected_ids", tuple(self.quarantined_affected_ids)
        )
        object.__setattr__(
            self,
            "depth_by_id",
            MappingProxyType({str(k): int(v) for k, v in self.depth_by_id.items()}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "affected_ids": list(self.affected_ids),
            "depth_by_id": dict(self.depth_by_id),
            "active_affected_ids": list(self.active_affected_ids),
            "quarantined_affected_ids": list(self.quarantined_affected_ids),
        }


def _compute_blast_radius_from_graph(
    root: str,
    status_by_id: Mapping[str, MemoryStatus],
    children_by_parent: Mapping[str, set[str]],
) -> DownstreamBlastRadius:
    visited: set[str] = {root}
    depth_by_id: dict[str, int] = {}
    queue: deque[tuple[str, int]] = deque([(root, 0)])

    while queue:
        current, depth = queue.popleft()
        for child_id in sorted(children_by_parent.get(current, ())):
            if child_id in visited:
                continue
            visited.add(child_id)
            next_depth = depth + 1
            depth_by_id[child_id] = next_depth
            queue.append((child_id, next_depth))

    ordered_ids = tuple(
        sorted(depth_by_id.keys(), key=lambda mid: (depth_by_id[mid], mid))
    )
    active_ids = tuple(
        mid for mid in ordered_ids if status_by_id.get(mid) is MemoryStatus.ACTIVE
    )
    quarantined_ids = tuple(
        mid for mid in ordered_ids if status_by_id.get(mid) is MemoryStatus.QUARANTINED
    )
    return DownstreamBlastRadius(
        root_id=root,
        affected_ids=ordered_ids,
        depth_by_id=depth_by_id,
        active_affected_ids=active_ids,
        quarantined_affected_ids=quarantined_ids,
    )


def compute_blast_radius(
    root_id: str,
    records: Sequence[MemoryRecord],
    *,
    relation_edges: Sequence[tuple[str, str]] = (),
) -> DownstreamBlastRadius:
    """Run cycle-safe BFS from ``root_id`` across provenance and relation edges.

    ``relation_edges`` are ``(derived_memory_id, source_memory_id)`` pairs;
    both ``derived_from`` and ``supersedes`` relations follow this convention,
    so a superseded source's blast radius includes its replacement.
    """
    if not isinstance(root_id, str) or not root_id.strip():
        raise ValidationError("root_id must be a non-empty string")
    root = root_id.strip()

    status_by_id: dict[str, MemoryStatus] = {}
    children_by_parent: dict[str, set[str]] = {}

    for rec in records:
        status_by_id[rec.id] = rec.status
        prov = extract_provenance(rec)
        if prov is not None:
            for parent_id in prov.derived_from:
                children_by_parent.setdefault(parent_id, set()).add(rec.id)

    for derived_id, source_id in relation_edges:
        children_by_parent.setdefault(source_id, set()).add(derived_id)

    return _compute_blast_radius_from_graph(root, status_by_id, children_by_parent)


MAX_QUARANTINE_REASON_LENGTH = 1000


def _sanitize_quarantine_reason(reason: Any) -> Optional[str]:
    """Normalize a quarantine/restore reason, failing closed on abuse.

    - non-string (and non-None) values are rejected;
    - Unicode control/format characters (categories ``Cc`` and ``Cf``) are
      rejected so reasons cannot forge log/terminal output or inject bidi
      overrides;
    - the value is stripped and hard-capped at ``MAX_QUARANTINE_REASON_LENGTH``;
    - blank strings normalize to ``None`` exactly like ``None`` (the same
      normalization ``_restore`` applies), so "" and None are interchangeable.
    """
    if reason is None:
        return None
    if not isinstance(reason, str):
        raise ValidationError("reason must be a string or None")
    if _has_control_or_format(reason):
        raise ValidationError("reason must not contain control or format characters")
    cleaned = reason.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_QUARANTINE_REASON_LENGTH:
        cleaned = cleaned[:MAX_QUARANTINE_REASON_LENGTH]
    return cleaned


__all__ = [
    "DownstreamBlastRadius",
    "Provenance",
    "SourceTrust",
    "compute_blast_radius",
    "derive_provenance",
    "extract_provenance",
    "extract_trust",
]
