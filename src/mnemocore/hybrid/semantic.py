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
import itertools
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from mnemocore.agent_memory import MemoryRecord, MemoryScope

from .contracts import ExactScopeError
from .eligibility import is_retrievable
from .projection_store import ScopedProjectionStore

EmbeddingCacheKey = tuple[str, str, str, str]
_QuantizedEntry = tuple[EmbeddingCacheKey, tuple[float, ...], int, int, bool]


def _has_stable_embedder_identity(embedder: SemanticEmbedder | None) -> bool:
    """Return True when *embedder* exposes a stable, process-independent model name."""
    if embedder is None:
        return False
    model_name = getattr(embedder, "model_name", None)
    return isinstance(model_name, str) and bool(model_name.strip())


# Process-local identity tags for embedders that expose no ``model_name``.
# ``id()`` must never key a long-lived cache: CPython reuses heap addresses, so
# a freshly created embedder can inherit a dead instance's address and be served
# the previous model's vectors. A monotonically increasing per-object tag, kept
# alive as long as the object is, makes every live instance distinct and never
# re-issued.
_EMBEDDER_TAGS: "weakref.WeakKeyDictionary[Any, int]" = weakref.WeakKeyDictionary()
_EMBEDDER_TAG_COUNTER = itertools.count(1)
_EMBEDDER_TAG_LOCK = threading.Lock()


def _instance_tag(instance: Any) -> str:
    """Return a never-reused process-local tag for one live object."""
    try:
        with _EMBEDDER_TAG_LOCK:
            tag = _EMBEDDER_TAGS.get(instance)
            if tag is None:
                tag = next(_EMBEDDER_TAG_COUNTER)
                _EMBEDDER_TAGS[instance] = tag
        return f"#{tag}"
    except TypeError:
        # Not weak-referenceable (e.g. ``__slots__`` without ``__weakref__``):
        # fall back to the heap address, which is stable per live object.
        return f"at#{id(instance)}"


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
        return f"CallableEmbedder:{fn_name}:{_instance_tag(fn)}"
    return (
        f"{type(embedder).__module__}.{type(embedder).__qualname__}:"
        f"{_instance_tag(embedder)}"
    )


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


def l2_normalize_validated(
    vector: Sequence[float],
    *,
    name: str = "vector",
) -> tuple[tuple[float, ...], bool]:
    """Overflow-safe float64 L2 normalization returning ``(unit_vec, is_zero_norm)``."""
    validated = _validate_vector(vector, name=name)
    max_abs = max(abs(x) for x in validated)
    if max_abs == 0.0:
        return (0.0,) * len(validated), True
    scaled = [x / max_abs for x in validated]
    norm_sq = sum(s * s for s in scaled)
    if norm_sq == 0.0 or not math.isfinite(norm_sq):
        return (0.0,) * len(validated), True
    inv_norm = 1.0 / (max_abs * math.sqrt(norm_sq))
    if not math.isfinite(inv_norm):
        return (0.0,) * len(validated), True
    unit = tuple(x * inv_norm for x in validated)
    return unit, False


def quantize_binary(vector: Sequence[float]) -> tuple[int, int, bool]:
    """Pack sign bits (``1`` for ``x >= 0.0``) into ``(bitvec, dim, is_zero_norm)``."""
    unit, is_zero_norm = l2_normalize_validated(vector)
    dim = len(unit)
    if is_zero_norm:
        return 0, dim, True
    bitvec = 0
    for idx, val in enumerate(unit):
        if val >= 0.0:
            bitvec |= 1 << idx
    return bitvec, dim, False


def binary_hamming_similarity(
    left_bits: int,
    right_bits: int,
    dim: int,
    *,
    left_zero: bool = False,
    right_zero: bool = False,
) -> float:
    """Return normalized Hamming similarity in ``[0.0, 1.0]`` for binary quantized vectors."""
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError("dim must be an integer")
    if (
        isinstance(left_bits, bool)
        or not isinstance(left_bits, int)
        or isinstance(right_bits, bool)
        or not isinstance(right_bits, int)
    ):
        raise TypeError("left_bits and right_bits must be integers")
    if dim <= 0:
        if left_bits < 0 or right_bits < 0:
            raise ValueError("left_bits and right_bits must be non-negative")
        return 0.0
    upper = 1 << dim
    if not (0 <= left_bits < upper) or not (0 <= right_bits < upper):
        raise ValueError(
            f"left_bits and right_bits must be unsigned {dim}-bit integers"
        )
    if left_zero or right_zero:
        return 0.0
    distance = (left_bits ^ right_bits).bit_count()
    return max(0.0, min(1.0, 1.0 - (distance / dim)))


_SUMPROD = getattr(math, "sumprod", None)


def dot_product_clamped(
    left_unit: tuple[float, ...],
    right_unit: tuple[float, ...],
    *,
    left_zero: bool = False,
    right_zero: bool = False,
) -> float:
    """Fast clamped cosine for pre-normalized unit vectors (Python 3.10+ safe)."""
    if len(left_unit) != len(right_unit):
        raise ValueError(
            f"vector dimension mismatch: left has {len(left_unit)}, "
            f"right has {len(right_unit)}"
        )
    if left_zero or right_zero:
        return 0.0
    if _SUMPROD is not None:
        raw = float(_SUMPROD(left_unit, right_unit))
    else:
        raw = float(sum(a * b for a, b in zip(left_unit, right_unit, strict=True)))
    if not math.isfinite(raw):
        return 0.0
    return max(0.0, min(1.0, raw))


@runtime_checkable
class SemanticEmbedder(Protocol):
    """Protocol for pluggable dense text embedding providers."""

    def embed(self, text: str) -> Sequence[float]:
        """Return a non-empty dense float embedding for *text*."""
        ...


class CallableEmbedder:
    """Thin :class:`SemanticEmbedder` adapter wrapping a plain callable."""

    def __init__(
        self,
        fn: Callable[[str], Sequence[float]],
        *,
        model_name: str | None = None,
    ) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable")
        if model_name is not None and (
            not isinstance(model_name, str) or not model_name.strip()
        ):
            raise ValueError("model_name must be a non-empty string or None")
        self._fn = fn
        self._model_name = model_name.strip() if model_name is not None else None

    @property
    def model_name(self) -> str | None:
        return self._model_name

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
        projection_store: ScopedProjectionStore | None = None,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        if (
            not isinstance(max_entries, int)
            or isinstance(max_entries, bool)
            or max_entries < 1
        ):
            raise ValueError("max_entries must be a positive integer")
        if projection_store is not None:
            if not isinstance(projection_store, ScopedProjectionStore):
                raise TypeError("projection_store must be a ScopedProjectionStore")
            if projection_store.scope != scope:
                raise ExactScopeError(
                    "projection_store scope does not match ScopedEmbeddingCache scope"
                )

        self._scope = scope
        self._max_entries = max_entries
        self._projection_store = projection_store
        self._hydrated_embedders: set[str] = set()
        self._mutation_epoch = 0
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[str, str], _QuantizedEntry] = OrderedDict()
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

    def _hydrate_if_needed(self, embedder: SemanticEmbedder) -> None:
        if self._projection_store is None or not _has_stable_embedder_identity(
            embedder
        ):
            return
        eid = _embedder_identity(embedder)
        with self._lock:
            if eid in self._hydrated_embedders:
                return
            loaded = self._projection_store.load_embeddings(eid)
            for mid, entry in loaded.items():
                entry_key = (mid, eid)
                if (
                    entry_key not in self._entries
                    and len(self._entries) < self._max_entries
                ):
                    self._entries[entry_key] = entry
            self._hydrated_embedders.add(eid)

    def get_or_embed_quantized(
        self,
        record: MemoryRecord,
        embedder: SemanticEmbedder,
    ) -> tuple[tuple[float, ...], int, int, bool]:
        """Return ``(unit_vec, binary_int, dim, is_zero_norm)``, computing only on miss."""
        if not callable(getattr(embedder, "embed", None)):
            raise TypeError("embedder must implement SemanticEmbedder")

        self._hydrate_if_needed(embedder)
        key = self.make_key(record, embedder)
        entry_key = (record.id, key[3])
        with self._lock:
            existing = self._entries.get(entry_key)
            if existing is not None and existing[0] == key:
                self._entries.move_to_end(entry_key)
                self._hits += 1
                return existing[1], existing[2], existing[3], existing[4]
            start_epoch = self._mutation_epoch

        raw_vec = _validate_vector(embedder.embed(record.content), name="embedding")
        unit_vec, is_zero = l2_normalize_validated(raw_vec, name="embedding")
        dim = len(unit_vec)
        if is_zero:
            bin_int = 0
        else:
            bin_int = 0
            for idx, val in enumerate(unit_vec):
                if val >= 0.0:
                    bin_int |= 1 << idx

        with self._lock:
            existing = self._entries.get(entry_key)
            if existing is not None and existing[0] == key:
                self._entries.move_to_end(entry_key)
                self._hits += 1
                return existing[1], existing[2], existing[3], existing[4]
            self._misses += 1
            if self._mutation_epoch == start_epoch:
                self._entries[entry_key] = (key, unit_vec, bin_int, dim, is_zero)
                self._entries.move_to_end(entry_key)

                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
                    self._evictions += 1

                if self._projection_store is not None and _has_stable_embedder_identity(
                    embedder
                ):
                    self._projection_store.upsert_embedding(
                        key=key,
                        unit_vec=unit_vec,
                        binary_int=bin_int,
                        dim=dim,
                        is_zero_norm=is_zero,
                    )

        return unit_vec, bin_int, dim, is_zero

    def get_or_embed(
        self,
        record: MemoryRecord,
        embedder: SemanticEmbedder,
    ) -> tuple[float, ...]:
        """Return the cached unit-norm embedding for *record*, computing only on a miss."""
        unit_vec, _bin, _dim, _zero = self.get_or_embed_quantized(record, embedder)
        return unit_vec

    def invalidate(self, memory_id: str) -> bool:
        """Remove *memory_id* from the cache (and persistent sidecar) if present."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        with self._lock:
            self._mutation_epoch += 1
            matching_keys = [ek for ek in self._entries if ek[0] == memory_id]
            for ek in matching_keys:
                del self._entries[ek]
            if self._projection_store is not None:
                self._projection_store.delete_embedding(memory_id)
            return bool(matching_keys)

    def sync_with(self, active_records: Iterable[MemoryRecord]) -> int:
        """Evict cached IDs not retrievable in *active_records* (e.g. after forget/quarantine)."""
        active_ids: set[str] = set()
        for record in active_records:
            self._check_record(record)
            if is_retrievable(record):
                active_ids.add(record.id)

        with self._lock:
            self._mutation_epoch += 1
            stale_keys = [ek for ek in self._entries if ek[0] not in active_ids]
            for ek in stale_keys:
                del self._entries[ek]
            if self._projection_store is not None:
                self._projection_store.sync_embeddings(active_ids)
            return len({ek[0] for ek in stale_keys})

    def clear(self, *, reset_stats: bool = False) -> None:
        """Clear all cached embeddings (and optionally reset counters)."""
        with self._lock:
            self._mutation_epoch += 1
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
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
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
    "binary_hamming_similarity",
    "cosine_similarity",
    "dot_product_clamped",
    "l2_normalize_validated",
    "quantize_binary",
]
