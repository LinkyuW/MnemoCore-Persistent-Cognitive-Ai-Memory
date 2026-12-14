"""Cross-process coordination and physical SQLite memory erasure."""

from __future__ import annotations

import errno
import hashlib
import os
import random
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence
from uuid import uuid4

from .errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from .hashchain import append_journal_entry
from .models import utc_now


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
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
    except OSError as error:
        raise StorageError(
            f"Failed to open database lock for {path}: {error}"
        ) from error
    _restrict_file_permissions(lock_path)
    locked = False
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
            raise StorageError(
                f"Failed to acquire database lock for {path}: {error}"
            ) from error
        yield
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
    component = set(requested)
    changed = True
    while changed:
        changed = False
        for source_id, target_id in connection.execute(
            """
            SELECT source_id, target_id FROM memory_relations
            WHERE scope_key = ? AND relation_type = 'supersedes'
            """,
            (scope_key,),
        ):
            if source_id in component or target_id in component:
                before = len(component)
                component.update((source_id, target_id))
                changed = changed or len(component) != before
    return component


def physically_erase(
    path: Path,
    scope_key: str,
    memory_ids: Sequence[str],
    *,
    cascade: bool = False,
    erase_blocks: bool = False,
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

    requested = tuple(dict.fromkeys(memory_ids))
    if not requested or any(
        not isinstance(value, str) or not value.strip() for value in requested
    ):
        raise ValidationError("memory_ids must contain at least one non-empty id")
    temporary = path.with_name(f".{path.name}.erase-{uuid4().hex}.tmp")
    try:
        source_sha256 = _sha256_file(path)
        with closing(sqlite3.connect(path, timeout=10)) as source:
            source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            placeholders = ",".join("?" for _ in requested)
            owned = {
                row[0]
                for row in source.execute(
                    f"SELECT id FROM memories WHERE scope_key = ? AND id IN ({placeholders})",
                    (scope_key, *requested),
                )
            }
            if owned != set(requested):
                raise MemoryNotFoundError(
                    "One or more memories were not found in this scope"
                )
            connected = _component(source, scope_key, owned)
            if connected != owned and not cascade:
                raise MemoryConflictError(
                    "Erasure would split a supersession component; pass cascade=True"
                )
            erased = connected if cascade else owned
            target = sqlite3.connect(temporary)
            try:
                _restrict_file_permissions(temporary)
                source.backup(target)
            finally:
                target.close()

        with closing(sqlite3.connect(temporary)) as rewritten:
            rewritten.execute("PRAGMA foreign_keys=OFF")
            rewritten.execute("BEGIN IMMEDIATE")
            immutable_triggers = tuple(row[0] for row in rewritten.execute("""
                    SELECT sql FROM sqlite_master
                    WHERE type = 'trigger'
                      AND name IN (
                        'trg_memory_events_immutable_delete',
                        'trg_memory_events_immutable_update'
                      )
                    ORDER BY name
                    """) if row[0] is not None)
            rewritten.execute(
                "DROP TRIGGER IF EXISTS trg_memory_events_immutable_delete"
            )
            rewritten.execute(
                "DROP TRIGGER IF EXISTS trg_memory_events_immutable_update"
            )
            marks = ",".join("?" for _ in erased)
            params = tuple(sorted(erased))
            event_ids = tuple(
                row[0]
                for row in rewritten.execute(
                    f"SELECT id FROM memory_events WHERE scope_key = ? AND memory_id IN ({marks})",
                    (scope_key, *params),
                )
            )
            rewritten.execute(
                f"DELETE FROM memory_fts WHERE memory_id IN ({marks}) "
                "AND memory_id IN (SELECT id FROM memories WHERE scope_key = ?)",
                (*params, scope_key),
            )
            rewritten.execute(
                f"DELETE FROM memory_evidence WHERE scope_key = ? "
                f"AND (memory_id IN ({marks}) OR source_memory_id IN ({marks}))",
                (scope_key, *params, *params),
            )
            rewritten.execute(
                f"DELETE FROM memory_relations WHERE scope_key = ? "
                f"AND (source_id IN ({marks}) OR target_id IN ({marks}))",
                (scope_key, *params, *params),
            )
            rewritten.execute(
                f"DELETE FROM memory_history WHERE memory_id IN ({marks}) "
                "AND memory_id IN (SELECT id FROM memories WHERE scope_key = ?)",
                (*params, scope_key),
            )
            rewritten.execute(
                f"DELETE FROM memory_commitments WHERE scope_key = ? AND memory_id IN ({marks})",
                (scope_key, *params),
            )
            rewritten.execute(
                f"DELETE FROM memory_utility WHERE scope_key = ? AND memory_id IN ({marks})",
                (scope_key, *params),
            )
            rewritten.execute(
                f"DELETE FROM memory_utility_context WHERE scope_key = ? AND memory_id IN ({marks})",
                (scope_key, *params),
            )
            rewritten.execute(
                f"DELETE FROM memory_outcome_observations WHERE scope_key = ? AND memory_id IN ({marks})",
                (scope_key, *params),
            )
            rewritten.execute(
                f"DELETE FROM memory_lifecycle WHERE scope_key = ? AND memory_id IN ({marks})",
                (scope_key, *params),
            )
            rewritten.execute(
                f"DELETE FROM memories WHERE scope_key = ? AND id IN ({marks})",
                (scope_key, *params),
            )
            if event_ids:
                event_marks = ",".join("?" for _ in event_ids)
                event_params = tuple(event_ids)
                rewritten.execute(
                    f"DELETE FROM memory_evidence WHERE scope_key = ? AND event_id IN ({event_marks})",
                    (scope_key, *event_params),
                )
                rewritten.execute(
                    f"DELETE FROM memory_relations WHERE scope_key = ? AND event_id IN ({event_marks})",
                    (scope_key, *event_params),
                )
                rewritten.execute(
                    f"DELETE FROM memory_history WHERE event_id IN ({event_marks}) "
                    "AND event_id IN (SELECT id FROM memory_events WHERE scope_key = ?)",
                    (*event_params, scope_key),
                )
                rewritten.execute(
                    f"DELETE FROM memory_lifecycle WHERE scope_key = ? AND event_id IN ({event_marks})",
                    (scope_key, *event_params),
                )
                rewritten.execute(
                    f"DELETE FROM memory_events WHERE scope_key = ? AND id IN ({event_marks})",
                    (scope_key, *event_params),
                )
            for trigger_sql in immutable_triggers:
                rewritten.execute(trigger_sql)
            if erase_blocks:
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
            erased_at_str = erased_at.isoformat(timespec="microseconds").replace(
                "+00:00", "Z"
            )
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
            )
            rewritten.commit()
            rewritten.execute("VACUUM")
            rewritten.execute("PRAGMA journal_mode=DELETE")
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
        replacement_sha256 = _sha256_file(temporary)
        for suffix in ("-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
        os.replace(temporary, path)
        _restrict_file_permissions(path)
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
    except (MemoryConflictError, MemoryNotFoundError, ValidationError):
        raise
    except (OSError, sqlite3.Error) as error:
        raise StorageError(
            f"Failed to physically erase memory from {path}: {error}"
        ) from error
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            # Cleanup is best-effort and must never turn a successful atomic
            # replacement into a reported erasure failure.
            pass
