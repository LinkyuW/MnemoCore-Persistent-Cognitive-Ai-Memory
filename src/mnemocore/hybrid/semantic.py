"""Optional pluggable semantic embedding protocol, cache, and adapters.

Pure Python 3.10+ standard library by default: MnemoCore ships with zero
required third-party dependencies. Callers can plug in any local or remote
embedding model via :class:`SemanticEmbedder` or :class:`CallableEmbedder`,
cache record vectors per exact :class:`~mnemocore.agent_memory.MemoryScope`
with :class:`ScopedEmbeddingCache`, or opt into local ONNX embeddings with
:class:`FastEmbedAdapter` when ``mnemocore[semantic]`` is installed.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from mnemocore.agent_memory import MemoryRecord, MemoryScope

from .contracts import ExactScopeError
from .eligibility import is_retrievable

EmbeddingCacheKey = tuple[str, str, str, str]


def _embedder_identity(embedder: SemanticEmbedder | None) -> str:
    """Return a deterministic identity tag distinguishing embedding models/spaces."""
    if embedder is None:
        return ""
    model_name = getattr(embedder, "model_name", None)
    if isinstance(model_name, str) and model_name.strip():
        return f"{type(embedder).__qualname__}:{model_name.strip()}"
    if isinstance(embedder, CallableEmbedder):
        fn = embedder._fn
        fn_name = getattr(fn, "__qualname__", type(fn).__qualname__)
        return f"CallableEmbedder:{fn_name}:{id(fn)}"
    return f"{type(embedder).__module__}.{type(embedder).__qualname__}:{id(embedder)}"


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _validate_vector(
    vector: Sequence[float],
    *,
    name: str = "vector",
) -> tuple[float, ...]:
    """Validate and materialize a non-empty finite float vector."""
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise TypeError(f"{name} must be a sequence of finite floats")
    if len(vector) == 0:
        raise ValueError(f"{name} must be non-empty")
    normalized: list[float] = []
    for item in vector:
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
        ):
            raise ValueError(f"{name} must contain only finite numbers")
        normalized.append(float(item))
    return tuple(normalized)


@runtime_checkable
class SemanticEmbedder(Protocol):
    """Protocol for pluggable dense text embedding providers."""

    def embed(self, text: str) -> Sequence[float]:
        """Return a non-empty dense float embedding for *text*."""
        ...


class CallableEmbedder:
    """Thin :class:`SemanticEmbedder` adapter wrapping a plain callable."""

    def __init__(self, fn: Callable[[str], Sequence[float]]) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable")
        self._fn = fn

    def embed(self, text: str) -> tuple[float, ...]:
        """Embed *text* via the wrapped callable and validate the vector."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return _validate_vector(self._fn(text), name="embedding")


def _cosine_similarity_validated(
    vec_left: tuple[float, ...], vec_right: tuple[float, ...]
) -> float:
    """Compute overflow-safe clamped cosine similarity on pre-validated tuples."""
    if len(vec_left) != len(vec_right):
        raise ValueError(
            f"vector dimension mismatch: left has {len(vec_left)}, "
            f"right has {len(vec_right)}"
        )

    max_left = max(abs(x) for x in vec_left)
    max_right = max(abs(x) for x in vec_right)
    if max_left == 0.0 or max_right == 0.0:
        return 0.0

    dot = 0.0
    norm_left_sq = 0.0
    norm_right_sq = 0.0
    for a, b in zip(vec_left, vec_right, strict=True):
        sa = a / max_left
        sb = b / max_right
        dot += sa * sb
        norm_left_sq += sa * sa
        norm_right_sq += sb * sb

    if norm_left_sq == 0.0 or norm_right_sq == 0.0:
        return 0.0

    denom = math.sqrt(norm_left_sq) * math.sqrt(norm_right_sq)
    if denom == 0.0 or not math.isfinite(denom):
        return 0.0
    raw_cos = dot / denom
    if not math.isfinite(raw_cos):
        return 0.0
    return max(0.0, min(1.0, raw_cos))


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute clamped cosine similarity in ``[0.0, 1.0]`` using pure stdlib.

    Validates that *left* and *right* are non-empty sequences of finite floats
    with matching dimensions. Raw cosine similarity in ``[-1.0, 1.0]`` is
    clamped via ``max(0.0, min(1.0, raw_cos))`` so orthogonal or opposite
    vectors score ``0.0`` and identical non-zero vectors score ``1.0``.
    Zero-norm vectors return ``0.0``.
    """
    vec_left = _validate_vector(left, name="left")
    vec_right = _validate_vector(right, name="right")
    return _cosine_similarity_validated(vec_left, vec_right)


@dataclass(frozen=True, slots=True)
class EmbeddingCacheStats:
    """Content-free counters for :class:`ScopedEmbeddingCache`."""

    hits: int
    misses: int
    evictions: int
    size: int
    max_entries: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class ScopedEmbeddingCache:
    """Bounded, exact-scope LRU cache for :class:`MemoryRecord` embeddings.

    Entries are ephemeral projections keyed by
    ``(record.id, record.updated_at.isoformat(), content_sha256)`` so any
    content edit or revision update causes an automatic cache miss while
    preventing cross-scope leakage.
    """

    def __init__(
        self,
        scope: MemoryScope,
        *,
        max_entries: int = 50_000,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if (
            not isinstance(max_entries, int)
            or isinstance(max_entries, bool)
            or max_entries < 1
        ):
            raise ValueError("max_entries must be a positive integer")

        self._scope = scope
        self._max_entries = max_entries
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[EmbeddingCacheKey, tuple[float, ...]]] = (
            OrderedDict()
        )
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _check_record(self, record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord")
        if record.scope != self._scope:
            raise ExactScopeError(
                "record scope does not match the ScopedEmbeddingCache scope"
            )

    def make_key(
        self,
        record: MemoryRecord,
        embedder: SemanticEmbedder | None = None,
    ) -> EmbeddingCacheKey:
        """Build the immutable cache key for *record* (and optional *embedder*)."""
        self._check_record(record)
        return (
            record.id,
            record.updated_at.isoformat(),
            _content_sha256(record.content),
            _embedder_identity(embedder),
        )

    def get_or_embed(
        self,
        record: MemoryRecord,
        embedder: SemanticEmbedder,
    ) -> tuple[float, ...]:
        """Return the cached embedding for *record*, computing only on a miss."""
        if not callable(getattr(embedder, "embed", None)):
            raise TypeError("embedder must implement SemanticEmbedder")

        key = self.make_key(record, embedder)
        with self._lock:
            existing = self._entries.get(record.id)
            if existing is not None and existing[0] == key:
                self._entries.move_to_end(record.id)
                self._hits += 1
                return existing[1]

        vector = _validate_vector(embedder.embed(record.content), name="embedding")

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
                self._entries.popitem(last=False)
                self._evictions += 1

            return vector

    def invalidate(self, memory_id: str) -> bool:
        """Remove *memory_id* from the cache if present."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        with self._lock:
            removed = self._entries.pop(memory_id, None)
            return removed is not None

    def sync_with(self, active_records: Iterable[MemoryRecord]) -> int:
        """Evict cached IDs not retrievable in *active_records* (e.g. after forget/quarantine)."""
        active_ids: set[str] = set()
        for record in active_records:
            self._check_record(record)
            if is_retrievable(record):
                active_ids.add(record.id)

        with self._lock:
            stale_ids = [mid for mid in self._entries if mid not in active_ids]
            for mid in stale_ids:
                del self._entries[mid]
            return len(stale_ids)

    def clear(self, *, reset_stats: bool = False) -> None:
        """Clear all cached embeddings (and optionally reset counters)."""
        with self._lock:
            self._entries.clear()
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._evictions = 0

    def stats(self) -> EmbeddingCacheStats:
        """Return a content-free snapshot of cache counters."""
        with self._lock:
            return EmbeddingCacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                size=len(self._entries),
                max_entries=self._max_entries,
            )


class FastEmbedAdapter:
    """Optional local ONNX semantic embedder backed by ``fastembed``.

    ``fastembed`` is lazily imported ONLY when :class:`FastEmbedAdapter` is
    instantiated, keeping MnemoCore's core package 100% stdlib-only.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        **kwargs: Any,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "FastEmbedAdapter requires optional dependency 'fastembed'. "
                'Install with: pip install "mnemocore[semantic]"'
            ) from exc

        self._model_name = model_name
        self._model = TextEmbedding(model_name=model_name, **kwargs)

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> tuple[float, ...]:
        """Compute a dense embedding for *text* via ``fastembed.TextEmbedding``."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        vectors = list(self._model.embed([text]))
        if not vectors:
            raise ValueError("fastembed returned no embedding vectors")
        return _validate_vector(
            tuple(float(component) for component in vectors[0]),
            name="embedding",
        )


__all__ = [
    "CallableEmbedder",
    "EmbeddingCacheKey",
    "EmbeddingCacheStats",
    "FastEmbedAdapter",
    "ScopedEmbeddingCache",
    "SemanticEmbedder",
    "cosine_similarity",
]
