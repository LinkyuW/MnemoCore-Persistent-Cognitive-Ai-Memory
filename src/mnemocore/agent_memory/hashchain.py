"""Per-scope append-only SHA-256 hash-chained audit journal and salted commitments."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from ._util import format_utc_micro, key_to_bytes
from .canonical import canonical_dumps, canonical_loads, canonical_sha256
from .errors import ValidationError
from .models import utc_now

GENESIS = "0" * 64
_COMMITMENT_PREFIX = "mnemocore:commit:v1:"
# Immutability triggers that must exist on audit_journal for the chain to be
# enforceable. schema.py builds these triggers under exactly these names, and
# verify_chain() fails when any of them is missing (they are droppable by a
# DB writer, so their presence must be re-checked at verification time).
REQUIRED_AUDIT_TRIGGER_SQL: dict[str, str] = {
    "trg_audit_journal_immutable_update": """
        CREATE TRIGGER IF NOT EXISTS trg_audit_journal_immutable_update
        BEFORE UPDATE ON audit_journal
        BEGIN
            SELECT RAISE(ABORT, 'audit_journal is immutable');
        END
    """,
    "trg_audit_journal_immutable_delete": """
        CREATE TRIGGER IF NOT EXISTS trg_audit_journal_immutable_delete
        BEFORE DELETE ON audit_journal
        BEGIN
            SELECT RAISE(ABORT, 'audit_journal is immutable');
        END
    """,
}
REQUIRED_AUDIT_TRIGGERS = tuple(REQUIRED_AUDIT_TRIGGER_SQL.keys())
_REQUIRED_AUDIT_TRIGGERS = REQUIRED_AUDIT_TRIGGERS


def _normalize_trigger_sql(sql: str) -> str:
    return " ".join(sql.casefold().split()).rstrip(";")


def _normalize_hmac_key(hmac_key: bytes | str | None) -> bytes | None:
    if hmac_key is None:
        return None
    return key_to_bytes(hmac_key, "hmac_key", ValidationError, "bytes, str, or None")


@dataclass(frozen=True, slots=True)
class JournalEntry:
    """One content-free entry in a scope's append-only hash chain."""

    scope_key: str
    seq: int
    entry_id: str
    event_type: str
    memory_id: str | None
    commitment: str | None
    payload: Mapping[str, Any]
    prev_hash: str
    entry_hash: str
    created_at: str


@dataclass(frozen=True, slots=True)
class ChainVerificationResult:
    """Outcome of verifying a scope's append-only audit journal.

    ``keyed`` reports whether verification ran with an HMAC chain key
    (``keyed=True``) or as a plain unkeyed SHA-256 hash chain
    (``keyed=False``); an unkeyed chain is only tamper-evident against
    accidents, not against an attacker who can write to the database.
    ``truncated`` is True when an external head anchor (``expected_head_seq``)
    shows that tail entries are missing from an otherwise valid prefix; the
    chain alone cannot detect tail truncation without such an anchor.
    """

    scope_key: str
    valid: bool
    entry_count: int
    head_seq: int
    head_hash: str
    error: str | None = None
    broken_seq: int | None = None
    keyed: bool = False
    truncated: bool = False


def generate_salt() -> str:
    """Generate a cryptographically secure 256-bit hex salt."""
    return secrets.token_hex(32)


def salted_commitment(salt: str, content: str) -> str:
    """Compute a domain-separated SHA-256 commitment over ``salt`` and ``content``."""
    if not isinstance(salt, str) or not salt:
        raise ValidationError("salt must be a non-empty string")
    if "\x00" in salt:
        raise ValidationError("salt must not contain NUL characters")
    if not isinstance(content, str):
        raise ValidationError("content must be a string")
    material = f"{_COMMITMENT_PREFIX}{salt}\x00{content}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _is_valid_hex_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value.isascii()
        and all(ch in "0123456789abcdefABCDEF" for ch in value)
    )


def verify_salted_commitment(salt: str, content: str, expected_commitment: str) -> bool:
    """Constant-time verification of a salted content commitment."""
    if not _is_valid_hex_digest(expected_commitment):
        return False
    actual = salted_commitment(salt, content)
    return hmac.compare_digest(actual, expected_commitment)


@dataclass(frozen=True, slots=True)
class CommitmentVerificationResult:
    """Outcome of re-checking stored salted commitments against memory rows.

    ``mismatched_ids`` lists memories whose row no longer matches its stored
    commitment, or whose commitment no longer matches the audit-journal entry
    that minted it. ``missing_ids`` lists memories without a commitment row.
    ``unanchored_ids`` lists memories with no per-memory journal entry (legacy
    v2-migrated or bundle-imported); they are checked against their stored
    commitment only, and are not a failure.
    """

    scope_key: str
    valid: bool
    checked_count: int
    mismatched_ids: tuple[str, ...] = ()
    missing_ids: tuple[str, ...] = ()
    unanchored_ids: tuple[str, ...] = ()
    block_checked_count: int = 0
    block_mismatched_labels: tuple[str, ...] = ()
    block_unanchored_labels: tuple[str, ...] = ()


def _safe_commitment_matches(salt: Any, text: Any, expected: Any) -> bool:
    try:
        return verify_salted_commitment(salt, text, expected)
    except (ValidationError, TypeError):
        return False


def _erased_memory_ids(payload_json: Any) -> list[str]:
    if not isinstance(payload_json, str):
        return []
    try:
        payload = json.loads(payload_json)
    except ValueError:
        return []
    if not isinstance(payload, dict):
        return []
    ids = payload.get("memory_ids")
    if not isinstance(ids, list):
        return []
    return [item for item in ids if isinstance(item, str)]


def _commitment_anchors(
    conn: sqlite3.Connection, scope_key: str
) -> dict[str, tuple[Any, Any]]:
    """Return the minting journal entry anchoring each memory since its last erasure.

    One ordered pass over the scope's journal: the first ``remembered`` or
    ``superseded`` entry carrying a commitment becomes a memory's anchor, and an
    ``erased`` entry listing the id discards it so a later re-import is
    anchored only by entries written after the erasure (or not at all).
    Lifecycle entries (forget, quarantine, restore) never anchor.
    """
    anchors: dict[str, tuple[Any, Any]] = {}
    for event_type, memory_id, commitment, payload_json in conn.execute(
        """
        SELECT event_type, memory_id, commitment, payload_json
        FROM audit_journal
        WHERE scope_key = ?
          AND event_type IN ('remembered', 'superseded', 'erased')
        ORDER BY seq
        """,
        (scope_key,),
    ):
        if event_type == "erased":
            for erased_id in _erased_memory_ids(payload_json):
                anchors.pop(erased_id, None)
            if memory_id is not None:
                anchors.pop(str(memory_id), None)
        elif memory_id is not None and commitment is not None:
            anchors.setdefault(str(memory_id), (commitment, payload_json))
    return anchors


def _block_anchors(conn: sqlite3.Connection, scope_key: str) -> dict[str, Any]:
    """Return the latest journaled digest state per pinned-block label.

    ``upsert_block``/``append_block``/``replace_block``/``delete_block`` and bundle
    imports append a ``block_written`` (or ``block_deleted``) entry carrying
    salted commitments of the value and description, so a block body rewritten
    through raw SQL no longer matches the journal record that minted its current
    version.
    """
    anchors: dict[str, Any] = {}
    for event_type, payload_json in conn.execute(
        """
        SELECT event_type, payload_json
        FROM audit_journal
        WHERE scope_key = ?
          AND event_type IN ('block_written', 'block_deleted')
        ORDER BY seq
        """,
        (scope_key,),
    ):
        label, state = _block_journal_state(event_type, payload_json)
        if label is None:
            continue
        if state is None:
            anchors.pop(label, None)
        else:
            anchors[label] = state
    return anchors


def _block_journal_state(
    event_type: Any, payload_json: Any
) -> tuple[str | None, dict[str, Any] | None]:
    if not isinstance(payload_json, str):
        return (None, None)
    try:
        payload = json.loads(payload_json)
    except ValueError:
        return (None, None)
    if not isinstance(payload, dict):
        return (None, None)
    label = payload.get("label")
    if not isinstance(label, str) or not label:
        return (None, None)
    if event_type == "block_deleted":
        return (label, None)
    value_commitment = payload.get("value_commitment")
    description_commitment = payload.get("description_commitment")
    read_only = payload.get("read_only")
    return (
        label,
        {
            "value_commitment": (
                value_commitment if isinstance(value_commitment, str) else None
            ),
            "description_commitment": (
                description_commitment
                if isinstance(description_commitment, str)
                else None
            ),
            "read_only": read_only if isinstance(read_only, bool) else None,
        },
    )


def _journal_metadata_hash(payload_json: Any) -> str | None:
    if not isinstance(payload_json, str):
        return None
    try:
        payload = json.loads(payload_json)
    except ValueError:
        return None
    if isinstance(payload, dict):
        value = payload.get("metadata_hash")
        if isinstance(value, str):
            return value
    return None


def _digests_equal(left: Any, right: Any) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def verify_commitments(
    conn: sqlite3.Connection, scope_key: str
) -> CommitmentVerificationResult:
    """Verify every memory row in ``scope_key`` against its salted commitments.

    Each row's content and metadata are recomputed against the stored
    ``content_hash``/``metadata_hash``, and the stored commitment is compared
    with the earliest journal entry that minted it since the memory's last
    erasure, so rewriting both the row and the commitment table is still
    detected. Read-only.

    The row scan and the journal scan run inside one read transaction, so a
    concurrent writer cannot make a freshly written memory look unanchored or
    missing between the two queries. An already-open transaction is reused.
    """
    own_transaction = not conn.in_transaction
    if own_transaction:
        conn.execute("BEGIN")
    try:
        return _verify_commitments_snapshot(conn, scope_key)
    finally:
        if own_transaction and conn.in_transaction:
            conn.execute("ROLLBACK")


def _verify_commitments_snapshot(
    conn: sqlite3.Connection, scope_key: str
) -> CommitmentVerificationResult:
    rows = conn.execute(
        """
        SELECT m.id, m.content, m.metadata_json,
               c.memory_id, c.content_salt, c.content_hash, c.metadata_hash
        FROM memories AS m
        LEFT JOIN memory_commitments AS c
            ON c.memory_id = m.id AND c.scope_key = m.scope_key
        WHERE m.scope_key = ?
        ORDER BY m.id
        """,
        (scope_key,),
    ).fetchall()
    anchors = _commitment_anchors(conn, scope_key)
    mismatched: list[str] = []
    missing: list[str] = []
    unanchored: list[str] = []
    for (
        memory_id,
        content,
        metadata_json,
        commitment_id,
        salt,
        content_hash,
        metadata_hash,
    ) in rows:
        if commitment_id is None:
            missing.append(memory_id)
            continue
        ok = _safe_commitment_matches(
            salt, content, content_hash
        ) and _safe_commitment_matches(salt, metadata_json, metadata_hash)
        anchor = anchors.get(memory_id)
        if anchor is None:
            unanchored.append(memory_id)
        else:
            anchored_commitment, payload_json = anchor
            ok = ok and _digests_equal(content_hash, anchored_commitment)
            anchored_metadata = _journal_metadata_hash(payload_json)
            if anchored_metadata is not None:
                ok = ok and _digests_equal(metadata_hash, anchored_metadata)
        if not ok:
            mismatched.append(memory_id)
    (
        block_checked_count,
        block_mismatched,
        block_unanchored,
    ) = _verify_block_commitments_snapshot(conn, scope_key)
    return CommitmentVerificationResult(
        scope_key=scope_key,
        valid=not mismatched and not missing and not block_mismatched,
        checked_count=len(rows),
        mismatched_ids=tuple(sorted(mismatched)),
        missing_ids=tuple(sorted(missing)),
        unanchored_ids=tuple(sorted(unanchored)),
        block_checked_count=block_checked_count,
        block_mismatched_labels=tuple(sorted(block_mismatched)),
        block_unanchored_labels=tuple(sorted(block_unanchored)),
    )


def _verify_block_commitments_snapshot(
    conn: sqlite3.Connection, scope_key: str
) -> tuple[int, list[str], list[str]]:
    """Compare every pinned block body with the digest journalled when it was written.

    A block whose current value/description no longer matches its latest
    ``block_written`` entry was rewritten outside the audited API.  The entry
    holds salted commitments; the per-block salt is stored outside the journal
    (``memory_block_salts``) so erasure can destroy it.  A missing salt or a
    flipped ``read_only`` flag also counts as a mismatch.  Blocks without any
    journal entry (legacy rows) are reported as unanchored rather than
    mismatched, mirroring how memory rows are treated.
    """
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_blocks'"
    ).fetchone()
    if exists is None:
        return (0, [], [])
    rows = conn.execute(
        """
        SELECT label, value, description, read_only
        FROM memory_blocks
        WHERE scope_key = ?
        ORDER BY label
        """,
        (scope_key,),
    ).fetchall()
    salts: dict[str, str] = {}
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'memory_block_salts'"
    ).fetchone():
        salts = {
            str(label): str(salt)
            for label, salt in conn.execute(
                "SELECT label, salt FROM memory_block_salts WHERE scope_key = ?",
                (scope_key,),
            )
        }
    anchors = _block_anchors(conn, scope_key)
    mismatched: list[str] = []
    unanchored: list[str] = []
    for label, value, description, read_only in rows:
        anchor = anchors.get(str(label))
        if anchor is None:
            unanchored.append(str(label))
            continue
        salt = salts.get(str(label))
        anchored_value = anchor.get("value_commitment")
        anchored_description = anchor.get("description_commitment")
        anchored_read_only = anchor.get("read_only")
        ok = (
            salt is not None
            and anchored_value is not None
            and anchored_description is not None
            and _safe_commitment_matches(salt, str(value), anchored_value)
            and _safe_commitment_matches(salt, str(description), anchored_description)
        )
        if anchored_read_only is not None:
            ok = ok and bool(read_only) is anchored_read_only
        if not ok:
            mismatched.append(str(label))
    return (len(rows), mismatched, unanchored)


def compute_entry_hash(
    *,
    scope_key: str,
    seq: int,
    entry_id: str,
    event_type: str,
    memory_id: str | None,
    commitment: str | None,
    payload: Mapping[str, Any],
    prev_hash: str,
    created_at: str,
    hmac_key: bytes | str | None = None,
) -> str:
    """Compute the deterministic SHA-256 or HMAC-SHA256 digest linking one entry."""
    body = {
        "scope_key": scope_key,
        "seq": seq,
        "entry_id": entry_id,
        "event_type": event_type,
        "memory_id": memory_id,
        "commitment": commitment,
        "payload": dict(payload),
        "prev_hash": prev_hash,
        "created_at": created_at,
    }
    key_bytes = _normalize_hmac_key(hmac_key)
    if key_bytes is None:
        return canonical_sha256(body)
    return hmac.new(
        key_bytes,
        canonical_dumps(body).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def journal_head(conn: sqlite3.Connection, scope_key: str) -> tuple[int, str]:
    """Return ``(head_seq, head_hash)`` for *scope_key*, or ``(0, GENESIS)`` if empty."""
    row = conn.execute(
        """
        SELECT seq, entry_hash
        FROM audit_journal
        WHERE scope_key = ?
        ORDER BY seq DESC
        LIMIT 1
        """,
        (scope_key,),
    ).fetchone()
    if row is None:
        return (0, GENESIS)
    return (int(row[0]), str(row[1]))


def append_journal_entry(
    conn: sqlite3.Connection,
    *,
    scope_key: str,
    event_type: str,
    memory_id: str | None = None,
    commitment: str | None = None,
    payload: Mapping[str, Any] | None = None,
    created_at: str | None = None,
    entry_id: str | None = None,
    hmac_key: bytes | str | None = None,
) -> JournalEntry:
    """Append one content-free hash-chained entry for *scope_key*.

    Callers are responsible for holding an active SQLite write transaction.

    Pass ``hmac_key`` to sign the entry with HMAC-SHA256
    (``HMAC-SHA256(key, canonical(entry))``) so the chain stays verifiable
    against database writers who lack the key; omit it for the
    backward-compatible unkeyed SHA-256 chain (reported as ``keyed=False``
    by :func:`verify_chain`).
    """
    if not isinstance(scope_key, str) or not scope_key:
        raise ValidationError("scope_key must be a non-empty string")
    if not isinstance(event_type, str) or not event_type:
        raise ValidationError("event_type must be a non-empty string")
    key_bytes = _normalize_hmac_key(hmac_key)
    payload_dict: dict[str, Any] = {} if payload is None else dict(payload)
    payload_json = canonical_dumps(payload_dict)
    normalized_payload = canonical_loads(payload_json)
    timestamp = created_at if created_at is not None else format_utc_micro(utc_now())
    resolved_entry_id = uuid4().hex if entry_id is None else entry_id
    prev_seq, prev_hash = journal_head(conn, scope_key)
    seq = prev_seq + 1
    entry_hash = compute_entry_hash(
        scope_key=scope_key,
        seq=seq,
        entry_id=resolved_entry_id,
        event_type=event_type,
        memory_id=memory_id,
        commitment=commitment,
        payload=normalized_payload,
        prev_hash=prev_hash,
        created_at=timestamp,
        hmac_key=key_bytes,
    )
    conn.execute(
        """
        INSERT INTO audit_journal (
            scope_key, seq, entry_id, event_type, memory_id,
            commitment, payload_json, prev_hash, entry_hash, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            scope_key,
            seq,
            resolved_entry_id,
            event_type,
            memory_id,
            commitment,
            payload_json,
            prev_hash,
            entry_hash,
            timestamp,
        ),
    )
    return JournalEntry(
        scope_key=scope_key,
        seq=seq,
        entry_id=resolved_entry_id,
        event_type=event_type,
        memory_id=memory_id,
        commitment=commitment,
        payload=normalized_payload,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
        created_at=timestamp,
    )


def verify_chain(
    conn: sqlite3.Connection,
    scope_key: str,
    *,
    hmac_key: bytes | str | None = None,
    expected_head_hash: str | None = None,
    expected_head_seq: int | None = None,
    verify_triggers: bool = True,
) -> ChainVerificationResult:
    """Verify contiguity, hash linkage, triggers, and head anchor for *scope_key*.

    Unkeyed (default, backward compatible): each entry's ``entry_hash`` is
    ``SHA-256(canonical(entry))``. This is tamper-evident against accidents and
    corruption outside the database file, but NOT against an attacker who can
    write to the database (they can drop triggers and recompute the chain).
    The result reports ``keyed=False`` so callers can tell.

    Keyed (``hmac_key=...``): each entry's ``entry_hash`` is
    ``HMAC-SHA256(key, canonical(entry))`` (see :func:`append_journal_entry`),
    which stays tamper-evident against DB writers who lack the key; the
    result reports ``keyed=True``.

    ``verify_triggers`` (default True) additionally fails verification when
    any trigger in :data:`REQUIRED_AUDIT_TRIGGERS` is missing from
    ``sqlite_master`` — those triggers are droppable by a DB writer, so a
    rewritten history must not pass just because the rows were re-hashed.

    Tail truncation cannot be detected from the chain alone (a truncated
    prefix is still internally valid). Pass an external anchor —
    ``expected_head_hash`` and/or ``expected_head_seq`` recorded when the
    chain was last known-good — and the result flags ``truncated=True`` when
    ``expected_head_seq`` exceeds the verified entry count.
    """
    key_bytes = _normalize_hmac_key(hmac_key)
    keyed = key_bytes is not None
    if expected_head_seq is not None and (
        not isinstance(expected_head_seq, int)
        or isinstance(expected_head_seq, bool)
        or expected_head_seq < 0
    ):
        raise ValidationError(
            "expected_head_seq must be a non-negative integer or None"
        )
    cursor = conn.execute(
        """
        SELECT seq, entry_id, event_type, memory_id, commitment,
               payload_json, prev_hash, entry_hash, created_at
        FROM audit_journal
        WHERE scope_key = ?
        ORDER BY seq ASC
        """,
        (scope_key,),
    )

    expected_seq = 1
    expected_prev_hash = GENESIS
    count = 0

    for row in cursor:
        raw_seq = row[0]
        if isinstance(raw_seq, bool) or not isinstance(raw_seq, int):
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=expected_seq - 1,
                head_hash=expected_prev_hash,
                error=f"malformed seq value at position {expected_seq}: {raw_seq!r}",
                broken_seq=expected_seq,
                keyed=keyed,
            )
        seq = raw_seq
        entry_id = row[1]
        event_type = row[2]
        memory_id = row[3]
        commitment = row[4]
        payload_json = row[5]
        prev_hash = row[6]
        entry_hash = row[7]
        created_at = row[8]

        if seq != expected_seq:
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=expected_seq - 1,
                head_hash=expected_prev_hash,
                error=f"sequence gap or reorder: expected seq {expected_seq}, found {seq}",
                broken_seq=seq,
                keyed=keyed,
            )
        if (
            not isinstance(entry_id, str)
            or not isinstance(event_type, str)
            or (memory_id is not None and not isinstance(memory_id, str))
            or (commitment is not None and not isinstance(commitment, str))
            or not isinstance(created_at, str)
        ):
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=expected_seq - 1,
                head_hash=expected_prev_hash,
                error=f"malformed column types at seq {seq}",
                broken_seq=seq,
                keyed=keyed,
            )
        if not _is_valid_hex_digest(prev_hash) or not hmac.compare_digest(
            prev_hash, expected_prev_hash
        ):
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=expected_seq - 1,
                head_hash=expected_prev_hash,
                error=f"prev_hash mismatch at seq {seq}",
                broken_seq=seq,
                keyed=keyed,
            )
        try:
            payload = canonical_loads(payload_json)
            if not isinstance(payload, dict):
                raise ValidationError("payload_json must decode to a JSON object")
            recomputed = compute_entry_hash(
                scope_key=scope_key,
                seq=seq,
                entry_id=entry_id,
                event_type=event_type,
                memory_id=memory_id,
                commitment=commitment,
                payload=payload,
                prev_hash=prev_hash,
                created_at=created_at,
                hmac_key=key_bytes,
            )
        except (ValidationError, TypeError, ValueError) as error:
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=expected_seq - 1,
                head_hash=expected_prev_hash,
                error=f"invalid payload at seq {seq}: {error}",
                broken_seq=seq,
                keyed=keyed,
            )

        if not _is_valid_hex_digest(entry_hash) or not hmac.compare_digest(
            recomputed, entry_hash
        ):
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=expected_seq - 1,
                head_hash=expected_prev_hash,
                error=f"entry_hash mismatch at seq {seq}",
                broken_seq=seq,
                keyed=keyed,
            )

        expected_prev_hash = entry_hash
        expected_seq += 1
        count += 1

    if verify_triggers:
        present_triggers: dict[str, str | None] = {
            str(r[0]): (None if r[1] is None else str(r[1]))
            for r in conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'trigger' AND tbl_name = 'audit_journal'"
            ).fetchall()
        }
        missing_triggers = [
            name for name in _REQUIRED_AUDIT_TRIGGERS if name not in present_triggers
        ]
        if missing_triggers:
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=count,
                head_hash=expected_prev_hash,
                error=(
                    "missing audit_journal immutability trigger(s): "
                    f"{', '.join(missing_triggers)}"
                ),
                broken_seq=None,
                keyed=keyed,
            )
        tampered_triggers: list[str] = []
        for name, canonical_sql in REQUIRED_AUDIT_TRIGGER_SQL.items():
            actual_sql = present_triggers.get(name)
            normalized_expected = _normalize_trigger_sql(canonical_sql)
            accepted = {
                normalized_expected,
                normalized_expected.replace(" if not exists", "", 1),
            }
            if actual_sql is None or _normalize_trigger_sql(actual_sql) not in accepted:
                tampered_triggers.append(name)
        if tampered_triggers:
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=count,
                head_hash=expected_prev_hash,
                error=(
                    "tampered audit_journal immutability trigger(s): "
                    f"{', '.join(tampered_triggers)}"
                ),
                broken_seq=None,
                keyed=keyed,
            )

    if expected_head_seq is not None and expected_head_seq > count:
        return ChainVerificationResult(
            scope_key=scope_key,
            valid=False,
            entry_count=count,
            head_seq=count,
            head_hash=expected_prev_hash,
            error=(
                f"tail truncation detected: verified {count} contiguous entries "
                f"but the external anchor expects head seq {expected_head_seq}"
            ),
            broken_seq=count + 1,
            keyed=keyed,
            truncated=True,
        )

    if expected_head_seq is not None and expected_head_seq < count:
        return ChainVerificationResult(
            scope_key=scope_key,
            valid=False,
            entry_count=count,
            head_seq=count,
            head_hash=expected_prev_hash,
            error=(
                f"chain extends beyond the external anchor: verified {count} "
                f"entries but the anchor expects head seq {expected_head_seq}"
            ),
            broken_seq=expected_head_seq + 1,
            keyed=keyed,
        )

    if expected_head_hash is not None:
        if not _is_valid_hex_digest(expected_head_hash) or not hmac.compare_digest(
            expected_prev_hash, expected_head_hash
        ):
            return ChainVerificationResult(
                scope_key=scope_key,
                valid=False,
                entry_count=count,
                head_seq=count,
                head_hash=expected_prev_hash,
                error=(
                    f"head_hash mismatch: expected {expected_head_hash!r}, "
                    f"found {expected_prev_hash!r}"
                ),
                broken_seq=count if count > 0 else None,
                keyed=keyed,
            )

    return ChainVerificationResult(
        scope_key=scope_key,
        valid=True,
        entry_count=count,
        head_seq=count,
        head_hash=expected_prev_hash,
        keyed=keyed,
        truncated=False,
    )


__all__ = [
    "REQUIRED_AUDIT_TRIGGERS",
    "REQUIRED_AUDIT_TRIGGER_SQL",
    "ChainVerificationResult",
    "CommitmentVerificationResult",
    "GENESIS",
    "JournalEntry",
    "append_journal_entry",
    "compute_entry_hash",
    "generate_salt",
    "journal_head",
    "salted_commitment",
    "verify_chain",
    "verify_commitments",
    "verify_salted_commitment",
]
