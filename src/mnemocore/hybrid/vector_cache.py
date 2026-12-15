"""Bounded, exact-scope LRU cache for precomputed BinaryHDV record vectors.

All entries are ephemeral projections keyed by
``(record.id, record.updated_at.isoformat(), content_sha256, encoder_version)``
so any content change, revision update, or encoder upgrade causes an automatic
cache miss while preventing cross-scope leakage.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from mnemocore.agent_memory import MemoryRecord, MemoryScope

from .contracts import ExactScopeError
from .eligibility import is_retrievable

HDV_ENCODER_VERSION = "binary-hdv-sha256-256b-v1"

CacheKey = tuple[str, str, str, str]


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class HDVCacheStats:
    """Content-free counters for :class:`ScopedHDVCache`."""

    hits: int
    misses: int
    evictions: int
    size: int
    max_entries: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class ScopedHDVCache:
    """Bounded per-scope LRU cache for :class:`MemoryRecord` HDV bitvectors.

    Parameters
    ----------
    scope:
        Mandatory exact :class:`MemoryScope`.  Any record belonging to a
        different scope raises :class:`ExactScopeError`.
    max_entries:
        Maximum number of cached record vectors (>= 1).  Least-recently-used
        records are evicted once the bound is exceeded.
    encoder_version:
        Version string embedded in every cache key so encoder changes
        automatically invalidate stale vectors.
    """

    def __init__(
        self,
        scope: MemoryScope,
        *,
        max_entries: int = 10_000,
        encoder_version: str = HDV_ENCODER_VERSION,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if (
            not isinstance(max_entries, int)
            or isinstance(max_entries, bool)
            or max_entries < 1
        ):
            raise ValueError("max_entries must be a positive integer")
        if not isinstance(encoder_version, str) or not encoder_version.strip():
            raise ValueError("encoder_version must be a non-empty string")

        self._scope = scope
        self._max_entries = max_entries
        self._encoder_version = encoder_version
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[CacheKey, int]] = OrderedDict()
        # Lexical token sets share the vector entries' keys and lifecycle:
        # invalidate/sync_with/clear and LRU eviction drop both together, so
        # forgotten, quarantined or erased content never lingers here either.
        self._token_sets: dict[str, tuple[CacheKey, frozenset[str]]] = {}
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def encoder_version(self) -> str:
        return self._encoder_version

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _check_record(self, record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord")
        if record.scope != self._scope:
            raise ExactScopeError(
                "record scope does not match the ScopedHDVCache scope"
            )

    def make_key(self, record: MemoryRecord) -> CacheKey:
        """Build the immutable cache key for *record*."""
        self._check_record(record)
        return (
            record.id,
            record.updated_at.isoformat(),
            _content_sha256(record.content),
            self._encoder_version,
        )

    def get_or_encode(
        self,
        record: MemoryRecord,
        *,
        encode: Callable[[str], int] | None = None,
    ) -> int:
        """Return the cached HDV vector for *record*, encoding only on a miss."""
        key = self.make_key(record)
        with self._lock:
            existing = self._entries.get(record.id)
            if existing is not None and existing[0] == key:
                self._entries.move_to_end(record.id)
                self._hits += 1
                return existing[1]

        if encode is None:
            from .retrieval import BinaryHDV

            encoder: Callable[[str], int] = BinaryHDV.encode
        else:
            encoder = encode

        vector = encoder(record.content)

        with self._lock:
            existing = self._entries.get(record.id)
            if existing is not None and existing[0] == key:
                self._entries.move_to_end(record.id)
                self._hits += 1
                return existing[1]
            self._misses += 1
            self._entries[record.id] = (key, vector)
            self._entries.move_to_end(record.id)

            while len(self._entries) > self._max_entries:
                evicted_id, _ = self._entries.popitem(last=False)
                self._token_sets.pop(evicted_id, None)
                self._evictions += 1

            return vector

    def get_or_tokenize(
        self,
        record: MemoryRecord,
        *,
        tokenize: Callable[[str], frozenset[str]],
    ) -> frozenset[str]:
        """Return the cached lexical token set for *record*, tokenizing on a miss.

        Token sets are only kept for records whose HDV vector is cached under
        the same key, so they are bounded by ``max_entries`` and are evicted
        or invalidated together with the vector.
        """
        key = self.make_key(record)
        with self._lock:
            existing = self._token_sets.get(record.id)
            if existing is not None and existing[0] == key:
                return existing[1]
        tokens = tokenize(record.content)
        with self._lock:
            vector_entry = self._entries.get(record.id)
            if vector_entry is not None and vector_entry[0] == key:
                self._token_sets[record.id] = (key, tokens)
        return tokens

    def invalidate(self, memory_id: str) -> bool:
        """Remove *memory_id* from the cache if present."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        with self._lock:
            removed = self._entries.pop(memory_id, None)
            self._token_sets.pop(memory_id, None)
            return removed is not None

    def sync_with(self, active_records: Iterable[MemoryRecord]) -> int:
        """Evict cached IDs not retrievable in *active_records* (e.g. after forget/quarantine).

        Does not eagerly encode missing records; only prunes stale IDs so
        forgotten, quarantined, or erased records never linger in memory.
        """
        active_ids: set[str] = set()
        for record in active_records:
            self._check_record(record)
            if is_retrievable(record):
                active_ids.add(record.id)

        with self._lock:
            stale_ids = [mid for mid in self._entries if mid not in active_ids]
            for mid in stale_ids:
                del self._entries[mid]
            for mid in [mid for mid in self._token_sets if mid not in active_ids]:
                del self._token_sets[mid]
            return len(stale_ids)

    def clear(self, *, reset_stats: bool = False) -> None:
        """Clear all cached vectors (and optionally reset counters)."""
        with self._lock:
            self._entries.clear()
            self._token_sets.clear()
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._evictions = 0

    def stats(self) -> HDVCacheStats:
        """Return a content-free snapshot of cache counters."""
        with self._lock:
            return HDVCacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                size=len(self._entries),
                max_entries=self._max_entries,
            )
