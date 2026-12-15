"""Cross-process coordination and physical SQLite memory erasure."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from ._util import format_utc_micro
from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from .hashchain import append_journal_entry
from .models import utc_now
from .schema import _IMMUTABLE_TRIGGER_SQL

_SQL_CHUNK_SIZE = 399
_SQL_PAIR_CHUNK_SIZE = 199
_SIDECAR_CLOSERS_LOCK = threading.Lock()
_SIDECAR_CLOSERS_BY_PATH: dict[str, list[weakref.ref[Any]]] = {}


def _canonical_sidecar_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(os.fspath(path)))


def _assert_no_symlink_sidecar(sidecar_path: Path) -> None:
    """Reject symlinked sidecar database or WAL/SHM companion files."""
    for candidate in (
        sidecar_path,
        Path(f"{sidecar_path}-wal"),
        Path(f"{sidecar_path}-shm"),
    ):
        if candidate.is_symlink():
            raise StorageError(
                f"Refusing to scrub symlinked hybrid projection sidecar: {candidate}"
            )


def _cleanup_temp_db_files(tmp_path: Path) -> None:
    for candidate in (
        tmp_path,
        Path(f"{tmp_path}-wal"),
        Path(f"{tmp_path}-shm"),
        Path(f"{tmp_path}-journal"),
    ):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass


def register_sidecar_closer(sidecar_path: Path, holder: Any) -> None:
    """Register a projection-store connection holder (must define ``.close()``)."""
    if str(sidecar_path) == ":memory:":
        return
    key = _canonical_sidecar_key(sidecar_path)
    with _SIDECAR_CLOSERS_LOCK:
        bucket = _SIDECAR_CLOSERS_BY_PATH.setdefault(key, [])
        bucket[:] = [ref for ref in bucket if ref() is not None]
        bucket.append(weakref.ref(holder))


def unregister_sidecar_closer(sidecar_path: Path, holder: Any) -> None:
    """Unregister a projection-store connection holder."""
    if str(sidecar_path) == ":memory:":
        return
    key = _canonical_sidecar_key(sidecar_path)
    with _SIDECAR_CLOSERS_LOCK:
        bucket = _SIDECAR_CLOSERS_BY_PATH.get(key)
        if not bucket:
            return
        remaining = [
            ref for ref in bucket if (obj := ref()) is not None and obj is not holder
        ]
        if remaining:
            _SIDECAR_CLOSERS_BY_PATH[key] = remaining
        else:
            _SIDECAR_CLOSERS_BY_PATH.pop(key, None)


def close_sidecar_connections(sidecar_path: Path) -> None:
    """Close any open projection-store handles targeting *sidecar_path*."""
    if str(sidecar_path) == ":memory:":
        return
    key = _canonical_sidecar_key(sidecar_path)
    with _SIDECAR_CLOSERS_LOCK:
        refs = list(_SIDECAR_CLOSERS_BY_PATH.get(key, ()))
    for ref in refs:
        holder = ref()
        if holder is not None:
            close_fn: Callable[[], None] | None = getattr(holder, "close", None)
            if callable(close_fn):
                close_fn()


def _prepare_hybrid_sidecar_scrub(
    db_path: Path,
    scope_key: str,
    erased: set[str],
) -> tuple[Path, Path] | None:
    """Phase 1: close, checkpoint, scrub, VACUUM, verify, and fsync sidecar replacement.

    Runs BEFORE the primary database file is replaced so any failure (symlink,
    busy WAL checkpoint, locked/corrupt sidecar) aborts cleanly with zero
    mutation to *db_path*.
    """
    sidecar_path = Path(f"{db_path}.hybrid.db")
    _assert_no_symlink_sidecar(sidecar_path)
    if not sidecar_path.exists():
        return None

    close_sidecar_connections(sidecar_path)
    params = tuple(sorted(erased))
    tmp_sidecar = sidecar_path.with_name(
        f".{sidecar_path.name}.erase-{uuid4().hex}.tmp"
    )
    try:
        with closing(sqlite3.connect(sidecar_path, timeout=10)) as source:
            ckpt = source.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if ckpt is not None and int(ckpt[0]) != 0:
                raise StorageError(
                    f"Sidecar WAL checkpoint was blocked (busy={ckpt[0]}) for {sidecar_path}"
                )
            target = sqlite3.connect(tmp_sidecar)
            try:
                _restrict_file_permissions(tmp_sidecar)
                source.backup(target)
            finally:
                target.close()

        with closing(sqlite3.connect(tmp_sidecar)) as rewritten:
            pre_mode = rewritten.execute("PRAGMA journal_mode=DELETE").fetchone()
            if pre_mode is None or str(pre_mode[0]).lower() != "delete":
                raise StorageError(
                    "Temporary sidecar database failed to enter DELETE mode"
                )
            rewritten.execute("BEGIN IMMEDIATE")
            has_embeddings = _table_exists(rewritten, "quantized_embeddings")
            has_nodes = _table_exists(rewritten, "graph_nodes")
            has_edges = _table_exists(rewritten, "graph_edges")
            has_meta = _table_exists(rewritten, "projection_meta")
            for chunk in _iter_chunks(params):
                marks = ",".join("?" for _ in chunk)
                if has_embeddings:
                    rewritten.execute(
                        f"DELETE FROM quantized_embeddings WHERE scope_key = ? AND memory_id IN ({marks})",
                        (scope_key, *chunk),
                    )
                if has_nodes:
                    rewritten.execute(
                        f"DELETE FROM graph_nodes WHERE scope_key = ? AND memory_id IN ({marks})",
                        (scope_key, *chunk),
                    )
            if has_edges:
                for chunk in _iter_chunks(params, size=_SQL_PAIR_CHUNK_SIZE):
                    marks = ",".join("?" for _ in chunk)
                    rewritten.execute(
                        f"DELETE FROM graph_edges WHERE scope_key = ? "
                        f"AND (source_id IN ({marks}) OR target_id IN ({marks}))",
                        (scope_key, *chunk, *chunk),
                    )
            if has_meta:
                rewritten.execute(
                    "DELETE FROM projection_meta WHERE scope_key = ?",
                    (scope_key,),
                )
            rewritten.commit()
            rewritten.execute("VACUUM")
            post_mode = rewritten.execute("PRAGMA journal_mode=DELETE").fetchone()
            if post_mode is None or str(post_mode[0]).lower() != "delete":
                raise StorageError(
                    "Temporary sidecar database did not remain in DELETE mode after VACUUM"
                )
            integrity = rewritten.execute("PRAGMA integrity_check").fetchone()
            if integrity is None or integrity[0] != "ok":
                raise sqlite3.IntegrityError(
                    "sidecar erasure rewrite failed integrity_check"
                )

        with tmp_sidecar.open("r+b") as file_handle:
            os.fsync(file_handle.fileno())
        _restrict_file_permissions(tmp_sidecar)
        return sidecar_path, tmp_sidecar
    except BaseException:
        _cleanup_temp_db_files(tmp_sidecar)
        raise


def _finalize_hybrid_sidecar_scrub(sidecar_path: Path, tmp_sidecar: Path) -> None:
    """Phase 2: atomically replace the hybrid sidecar and remove stale WAL/SHM."""
    _assert_no_symlink_sidecar(sidecar_path)
    os.replace(tmp_sidecar, sidecar_path)
    for suffix in ("-wal", "-shm"):
        Path(f"{sidecar_path}{suffix}").unlink(missing_ok=True)
    _restrict_file_permissions(sidecar_path)


def _iter_chunks(
    items: Sequence[str], size: int = _SQL_CHUNK_SIZE
) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


@dataclass(frozen=True, slots=True)
class ErasureReceipt:
    """Content-free evidence that a physical erasure completed."""

    scope_key: str
    memory_ids: tuple[str, ...]
    erased_count: int = 0
    retained_count: int = 0
    erased_at: datetime | None = None
    source_sha256: str | None = None
    replacement_sha256: str | None = None
    journal_seq: int | None = None
    journal_hash: str | None = None


def _restrict_file_permissions(path: Path) -> None:
    """Apply owner-only 0600 permissions on POSIX filesystems (skipped on Windows)."""
    if os.name == "nt":
        return
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except OSError:
        # Best-effort on filesystems or mounts that reject chmod.
        pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65_536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


_LOCK_MAX_RETRIES = 10
_LOCK_BASE_BACKOFF_SECONDS = 0.05
_LOCK_MAX_BACKOFF_SECONDS = 2.0
_LOCK_JITTER_FRACTION = 0.5


def _msvcrt_lock_byte(file_descriptor: int) -> None:
    """Perform one Windows byte-range lock attempt (msvcrt imported lazily)."""
    import msvcrt

    msvcrt.locking(  # type: ignore[attr-defined]
        file_descriptor,
        msvcrt.LK_LOCK,  # type: ignore[attr-defined]
        1,
    )


def _acquire_windows_lock(handle: BinaryIO) -> None:
    """Acquire an exclusive Windows byte-range lock with bounded EDEADLK retry.

    Windows can surface EDEADLK ("Resource deadlock avoided") on rapid
    sequential lock acquisitions (observed roughly once per ~1500 ops). The
    acquisition is therefore retried with exponential backoff starting at
    50 ms, capped at 2 s, plus uniform jitter of up to 50% of the backoff,
    for a bounded number of attempts before the error is re-raised. The
    POSIX path (fcntl.flock) is unaffected.
    """
    for attempt in range(_LOCK_MAX_RETRIES):
        handle.seek(0)
        try:
            _msvcrt_lock_byte(handle.fileno())
            return
        except OSError as error:
            if error.errno != errno.EDEADLK or attempt + 1 >= _LOCK_MAX_RETRIES:
                raise
            backoff = min(
                _LOCK_MAX_BACKOFF_SECONDS,
                _LOCK_BASE_BACKOFF_SECONDS * (2**attempt),
            )
            time.sleep(backoff * (1.0 + random.uniform(0.0, _LOCK_JITTER_FRACTION)))


def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )


@contextmanager
def database_operation_lock(path: Path) -> Iterator[None]:
    """Hold the cooperative cross-process lock used by SQLiteMemoryStore.

    Raw SQLite clients that do not acquire this sidecar lock are outside the
    safety contract and must not access the database during physical erasure.
    """

    lock_path = Path(f"{path}.lock")
    if lock_path.is_symlink():
        raise StorageError(f"Database lock path must not be a symlink: {lock_path}")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
    except OSError as error:
        raise StorageError(
            f"Failed to open database lock for {path}: {error}"
        ) from error
    _restrict_file_permissions(lock_path)
    locked = False
    active_exception = False
    try:
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                _acquire_windows_lock(handle)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)  # type: ignore[attr-defined]
            locked = True
        except OSError as error:
            active_exception = True
            raise StorageError(
                f"Failed to acquire database lock for {path}: {error}"
            ) from error
        try:
            yield
        except BaseException:
            active_exception = True
            raise
    finally:
        try:
            if locked:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(  # type: ignore[attr-defined]
                        handle.fileno(),
                        msvcrt.LK_UNLCK,  # type: ignore[attr-defined]
                        1,
                    )
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]
        except OSError as error:
            if not active_exception:
                raise StorageError(
                    f"Failed to release database lock for {path}: {error}"
                ) from error
        finally:
            try:
                handle.close()
            except OSError:
                pass


def _component(
    connection: sqlite3.Connection, scope_key: str, requested: set[str]
) -> set[str]:
    edges = connection.execute(
        """
        SELECT source_id, target_id, relation_type FROM memory_relations
        WHERE scope_key = ? AND relation_type IN ('supersedes', 'derived_from')
        """,
        (scope_key,),
    ).fetchall()
    adjacency: dict[str, set[str]] = {}
    for source_id, target_id, relation_type in edges:
        if relation_type == "derived_from":
            # source_id is the derived memory, target_id its source: walk
            # downstream only (source -> derived), never derived -> source.
            adjacency.setdefault(target_id, set()).add(source_id)
        else:
            adjacency.setdefault(source_id, set()).add(target_id)
            adjacency.setdefault(target_id, set()).add(source_id)
    # Also inspect metadata_json provenance.derived_from in the same scope so
    # metadata-only derived children (e.g. from bundle imports without explicit
    # memory_relations rows) are always included, matching trace_downstream().
    for rec_id, raw_meta_json in connection.execute(
        "SELECT id, metadata_json FROM memories WHERE scope_key = ?",
        (scope_key,),
    ):
        if not isinstance(raw_meta_json, str) or "provenance" not in raw_meta_json:
            continue
        try:
            parsed_meta = json.loads(raw_meta_json)
        except ValueError:
            continue
        if not isinstance(parsed_meta, Mapping):
            continue
        raw_prov = parsed_meta.get("provenance")
        if not isinstance(raw_prov, Mapping):
            continue
        raw_derived = raw_prov.get("derived_from")
        if isinstance(raw_derived, Sequence) and not isinstance(
            raw_derived, (str, bytes)
        ):
            for parent_id in raw_derived:
                if isinstance(parent_id, str):
                    cleaned = parent_id.strip()
                    if cleaned:
                        adjacency.setdefault(cleaned, set()).add(str(rec_id))
    component = set(requested)
    stack = list(requested)
    while stack:
        current = stack.pop()
        for neighbor in adjacency.get(current, ()):
            if neighbor not in component:
                component.add(neighbor)
                stack.append(neighbor)
    return component


def physically_erase(
    path: Path,
    scope_key: str,
    memory_ids: Sequence[str],
    *,
    cascade: bool = False,
    erase_blocks: bool = False,
    hmac_key: bytes | str | None = None,
) -> ErasureReceipt:
    """Rewrite the database without selected exact-scope memory streams.

    The caller must hold :func:`database_operation_lock`; uncoordinated raw
    SQLite connections cannot be made safe across an atomic file replacement.

    Pinned core memory blocks (``memory_blocks``) and block ownership entries
    (``memory_block_owners``) are scope-wide directives rather than per-memory
    records and are NOT deleted unless ``erase_blocks=True`` is passed (or
    blocks are removed explicitly via ``delete_block()``). Per-memory
    ``erase()`` therefore never redacts block content; blocks are shared
    scope-level prompt blocks outside the per-memory erasure contract.

    The replacement database is rebuilt (FTS5 index rebuilt + optimized),
    VACUUMed, integrity/foreign-key checked, fsynced, and atomically moved
    over the original with stale ``-wal``/``-shm`` sidecars removed, so
    erased content is absent from the raw bytes of the resulting file
    (pinned by regression tests that scan the file bytes before/after).
    """

    if isinstance(memory_ids, (str, bytes)) or not isinstance(memory_ids, Sequence):
        raise ValidationError("memory_ids must be a sequence of non-empty string ids")
    requested = tuple(dict.fromkeys(memory_ids))
    if not requested or any(
        not isinstance(value, str) or not value.strip() for value in requested
    ):
        raise ValidationError("memory_ids must contain at least one non-empty id")
    temporary = path.with_name(f".{path.name}.erase-{uuid4().hex}.tmp")
    prepared_sidecar: tuple[Path, Path] | None = None
    try:
        # Flush WAL before hashing so source_sha256 reflects all committed bytes
        # and fail closed if another connection prevents truncation.
        with closing(sqlite3.connect(path, timeout=10)) as checkpoint_conn:
            checkpoint = checkpoint_conn.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            if checkpoint is not None and int(checkpoint[0]) != 0:
                raise StorageError(
                    f"Failed to flush WAL before erasure for {path}: "
                    f"wal_checkpoint returned busy={checkpoint[0]}"
                )
        source_sha256 = _sha256_file(path)

        with closing(sqlite3.connect(path, timeout=10)) as source:
            owned: set[str] = set()
            for req_chunk in _iter_chunks(requested):
                placeholders = ",".join("?" for _ in req_chunk)
                owned.update(
                    row[0]
                    for row in source.execute(
                        f"SELECT id FROM memories WHERE scope_key = ? AND id IN ({placeholders})",
                        (scope_key, *req_chunk),
                    )
                )
            if owned != set(requested):
                raise MemoryNotFoundError(
                    "One or more memories were not found in this scope"
                )
            connected = _component(source, scope_key, owned)
            if connected != owned and not cascade:
                raise MemoryConflictError(
                    "Erasure would leave dependent memories "
                    "(supersession or derived); pass cascade=True"
                )
            erased = connected if cascade else owned
            target = sqlite3.connect(temporary)
            try:
                _restrict_file_permissions(temporary)
                source.backup(target)
            finally:
                target.close()

        with closing(sqlite3.connect(temporary)) as rewritten:
            mode_row = rewritten.execute("PRAGMA journal_mode=DELETE").fetchone()
            if mode_row is None or str(mode_row[0]).lower() != "delete":
                raise StorageError(
                    f"Failed to switch temporary erasure database to DELETE mode "
                    f"(got {mode_row[0] if mode_row is not None else None!r})"
                )
            rewritten.execute("PRAGMA foreign_keys=OFF")
            rewritten.execute("BEGIN IMMEDIATE")
            rewritten.execute(
                "DROP TRIGGER IF EXISTS trg_memory_events_immutable_delete"
            )
            rewritten.execute(
                "DROP TRIGGER IF EXISTS trg_memory_events_immutable_update"
            )
            params = tuple(sorted(erased))
            event_id_list: list[str] = []
            for chunk in _iter_chunks(params):
                marks = ",".join("?" for _ in chunk)
                event_id_list.extend(
                    row[0]
                    for row in rewritten.execute(
                        f"SELECT id FROM memory_events WHERE scope_key = ? AND memory_id IN ({marks})",
                        (scope_key, *chunk),
                    )
                )
            event_ids = tuple(dict.fromkeys(event_id_list))

            for chunk in _iter_chunks(params, _SQL_PAIR_CHUNK_SIZE):
                marks = ",".join("?" for _ in chunk)
                rewritten.execute(
                    f"DELETE FROM memory_fts WHERE memory_id IN ({marks}) "
                    "AND memory_id IN (SELECT id FROM memories WHERE scope_key = ?)",
                    (*chunk, scope_key),
                )
                rewritten.execute(
                    f"DELETE FROM memory_evidence WHERE scope_key = ? "
                    f"AND (memory_id IN ({marks}) OR source_memory_id IN ({marks}))",
                    (scope_key, *chunk, *chunk),
                )
                rewritten.execute(
                    f"DELETE FROM memory_relations WHERE scope_key = ? "
                    f"AND (source_id IN ({marks}) OR target_id IN ({marks}))",
                    (scope_key, *chunk, *chunk),
                )
                rewritten.execute(
                    f"DELETE FROM memory_history WHERE memory_id IN ({marks}) "
                    "AND memory_id IN (SELECT id FROM memories WHERE scope_key = ?)",
                    (*chunk, scope_key),
                )
                rewritten.execute(
                    f"DELETE FROM memory_commitments WHERE scope_key = ? AND memory_id IN ({marks})",
                    (scope_key, *chunk),
                )
                rewritten.execute(
                    f"DELETE FROM memory_utility WHERE scope_key = ? AND memory_id IN ({marks})",
                    (scope_key, *chunk),
                )
                rewritten.execute(
                    f"DELETE FROM memory_utility_context WHERE scope_key = ? AND memory_id IN ({marks})",
                    (scope_key, *chunk),
                )
                rewritten.execute(
                    f"DELETE FROM memory_outcome_observations WHERE scope_key = ? AND memory_id IN ({marks})",
                    (scope_key, *chunk),
                )
                rewritten.execute(
                    f"DELETE FROM memory_lifecycle WHERE scope_key = ? AND memory_id IN ({marks})",
                    (scope_key, *chunk),
                )
            for chunk in _iter_chunks(params):
                marks = ",".join("?" for _ in chunk)
                rewritten.execute(
                    f"DELETE FROM memories WHERE scope_key = ? AND id IN ({marks})",
                    (scope_key, *chunk),
                )
            if event_ids:
                for event_chunk in _iter_chunks(event_ids):
                    event_marks = ",".join("?" for _ in event_chunk)
                    rewritten.execute(
                        f"DELETE FROM memory_evidence WHERE scope_key = ? AND event_id IN ({event_marks})",
                        (scope_key, *event_chunk),
                    )
                    rewritten.execute(
                        f"DELETE FROM memory_relations WHERE scope_key = ? AND event_id IN ({event_marks})",
                        (scope_key, *event_chunk),
                    )
                    rewritten.execute(
                        f"DELETE FROM memory_history WHERE event_id IN ({event_marks}) "
                        "AND event_id IN (SELECT id FROM memory_events WHERE scope_key = ?)",
                        (*event_chunk, scope_key),
                    )
                    rewritten.execute(
                        f"DELETE FROM memory_lifecycle WHERE scope_key = ? AND event_id IN ({event_marks})",
                        (scope_key, *event_chunk),
                    )
                for event_chunk in _iter_chunks(event_ids):
                    event_marks = ",".join("?" for _ in event_chunk)
                    rewritten.execute(
                        f"DELETE FROM memory_events WHERE scope_key = ? AND id IN ({event_marks})",
                        (scope_key, *event_chunk),
                    )
            for trigger_name in (
                "trg_memory_events_immutable_delete",
                "trg_memory_events_immutable_update",
            ):
                rewritten.execute(_IMMUTABLE_TRIGGER_SQL[trigger_name])
            if erase_blocks:
                erased_block_labels: list[tuple[str, int]] = []
                if _table_exists(rewritten, "memory_blocks"):
                    erased_block_labels = [
                        (str(label), int(version))
                        for label, version in rewritten.execute(
                            "SELECT label, version FROM memory_blocks "
                            "WHERE scope_key = ? ORDER BY label",
                            (scope_key,),
                        )
                    ]
                if _table_exists(rewritten, "memory_block_salts"):
                    rewritten.execute(
                        "DELETE FROM memory_block_salts WHERE scope_key = ?",
                        (scope_key,),
                    )
                block_deleted_at = format_utc_micro(utc_now())
                for block_label, block_version in erased_block_labels:
                    append_journal_entry(
                        rewritten,
                        scope_key=scope_key,
                        event_type="block_deleted",
                        memory_id=None,
                        commitment=None,
                        payload={
                            "label": block_label,
                            "version": block_version,
                            "read_only": False,
                        },
                        created_at=block_deleted_at,
                        hmac_key=hmac_key,
                    )
                if _table_exists(rewritten, "memory_block_owners"):
                    rewritten.execute(
                        "DELETE FROM memory_block_owners WHERE scope_key = ?",
                        (scope_key,),
                    )
                if _table_exists(rewritten, "memory_blocks"):
                    rewritten.execute(
                        "DELETE FROM memory_blocks WHERE scope_key = ?",
                        (scope_key,),
                    )
            if _table_exists(rewritten, "memory_fts"):
                rewritten.execute(
                    "INSERT INTO memory_fts(memory_fts) VALUES('rebuild')"
                )
                rewritten.execute(
                    "INSERT INTO memory_fts(memory_fts) VALUES('optimize')"
                )
            retained_row = rewritten.execute(
                "SELECT count(*) FROM memories WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()
            retained_count = int(retained_row[0]) if retained_row is not None else 0
            erased_ids = tuple(sorted(erased))
            erased_at = utc_now()
            erased_at_str = format_utc_micro(erased_at)
            journal_entry = append_journal_entry(
                rewritten,
                scope_key=scope_key,
                event_type="erased",
                memory_id=erased_ids[0] if len(erased_ids) == 1 else None,
                commitment=None,
                payload={
                    "cascade": bool(cascade),
                    "erase_blocks": bool(erase_blocks),
                    "erased_count": len(erased_ids),
                    "memory_ids": list(erased_ids),
                    "retained_count": retained_count,
                    "source_sha256": source_sha256,
                },
                created_at=erased_at_str,
                hmac_key=hmac_key,
            )
            rewritten.commit()
            rewritten.execute("VACUUM")
            post_mode = rewritten.execute("PRAGMA journal_mode=DELETE").fetchone()
            if post_mode is None or str(post_mode[0]).lower() != "delete":
                raise StorageError(
                    "Temporary erasure database did not remain in DELETE mode after VACUUM"
                )
            foreign_key_errors = rewritten.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()
            if foreign_key_errors:
                raise sqlite3.IntegrityError("erasure rewrite failed foreign_key_check")
            integrity = rewritten.execute("PRAGMA integrity_check").fetchone()
            if integrity is None or integrity[0] != "ok":
                raise sqlite3.IntegrityError("erasure rewrite failed integrity_check")
        # Windows requires a writable descriptor for FlushFileBuffers, which
        # backs os.fsync there.
        with temporary.open("r+b") as file_handle:
            os.fsync(file_handle.fileno())
        _restrict_file_permissions(temporary)
        # Prepare (close, checkpoint, scrub, VACUUM, integrity_check, fsync)
        # the co-located hybrid sidecar BEFORE replacing the main database so
        # any sidecar failure aborts cleanly without mutating `path`.
        prepared_sidecar = _prepare_hybrid_sidecar_scrub(path, scope_key, erased)
        replacement_sha256 = _sha256_file(temporary)
        os.replace(temporary, path)
        for suffix in ("-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
        _restrict_file_permissions(path)
        if prepared_sidecar is not None:
            _finalize_hybrid_sidecar_scrub(*prepared_sidecar)
        if os.name != "nt":
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                # Replacement has committed; durability probing cannot safely
                # roll it back or turn success into a false failure.
                pass
        return ErasureReceipt(
            scope_key=scope_key,
            memory_ids=erased_ids,
            erased_count=len(erased_ids),
            retained_count=retained_count,
            erased_at=erased_at,
            source_sha256=source_sha256,
            replacement_sha256=replacement_sha256,
            journal_seq=journal_entry.seq,
            journal_hash=journal_entry.entry_hash,
        )
    except (MemoryConflictError, MemoryNotFoundError, ValidationError, StorageError):
        raise
    except (OSError, sqlite3.Error) as error:
        raise StorageError(
            f"Failed to physically erase memory from {path}: {error}"
        ) from error
    finally:
        _cleanup_temp_db_files(temporary)
        if prepared_sidecar is not None:
            _cleanup_temp_db_files(prepared_sidecar[1])
