"""Content-free, self-hashing store manifest for MnemoCore scopes."""

from __future__ import annotations

import hmac
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .canonical import canonical_sha256
from .errors import ValidationError
from .hashchain import verify_chain
from .models import MemoryScope, MemoryStatus, utc_now

MANIFEST_FORMAT = "mnemocore-manifest-1"


def _manifest_body(
    *,
    format: str,
    scope_key: str,
    schema_version: int,
    generated_at: str,
    journal_entry_count: int,
    journal_head_seq: int,
    journal_head_hash: str,
    journal_valid: bool,
    memory_counts: Mapping[str, int],
    commitment_count: int,
    block_count: int,
    utility_count: int,
) -> dict[str, Any]:
    return {
        "format": format,
        "scope_key": scope_key,
        "schema_version": schema_version,
        "generated_at": generated_at,
        "journal_entry_count": journal_entry_count,
        "journal_head_seq": journal_head_seq,
        "journal_head_hash": journal_head_hash,
        "journal_valid": journal_valid,
        "memory_counts": {str(k): int(v) for k, v in sorted(memory_counts.items())},
        "commitment_count": commitment_count,
        "block_count": block_count,
        "utility_count": utility_count,
    }


def _require_str(data: Mapping[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise ValidationError(f"manifest field {key!r} must be a string")
    return value


def _require_int(data: Mapping[str, Any], key: str) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"manifest field {key!r} must be an integer")
    return value


def _require_bool(data: Mapping[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise ValidationError(f"manifest field {key!r} must be a boolean")
    return value


@dataclass(frozen=True, slots=True)
class StoreManifest:
    """Content-free verifiable summary of one exact memory scope."""

    format: str
    scope_key: str
    schema_version: int
    generated_at: str
    journal_entry_count: int
    journal_head_seq: int
    journal_head_hash: str
    journal_valid: bool
    memory_counts: Mapping[str, int]
    commitment_count: int
    block_count: int
    utility_count: int
    manifest_hash: str

    def __post_init__(self) -> None:
        frozen_counts = MappingProxyType(
            {str(k): int(v) for k, v in sorted(self.memory_counts.items())}
        )
        object.__setattr__(self, "memory_counts", frozen_counts)

    def to_dict(self) -> dict[str, Any]:
        body = _manifest_body(
            format=self.format,
            scope_key=self.scope_key,
            schema_version=self.schema_version,
            generated_at=self.generated_at,
            journal_entry_count=self.journal_entry_count,
            journal_head_seq=self.journal_head_seq,
            journal_head_hash=self.journal_head_hash,
            journal_valid=self.journal_valid,
            memory_counts=self.memory_counts,
            commitment_count=self.commitment_count,
            block_count=self.block_count,
            utility_count=self.utility_count,
        )
        body["manifest_hash"] = self.manifest_hash
        return body

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoreManifest:
        if not isinstance(data, Mapping):
            raise ValidationError("manifest must be a mapping")
        try:
            raw_counts = data["memory_counts"]
            if not isinstance(raw_counts, Mapping):
                raise ValidationError("memory_counts must be a mapping")
            parsed_counts: dict[str, int] = {}
            for k, v in raw_counts.items():
                if not isinstance(k, str):
                    raise ValidationError("memory_counts keys must be strings")
                if isinstance(v, bool) or not isinstance(v, int):
                    raise ValidationError(f"memory_counts[{k!r}] must be an integer")
                parsed_counts[k] = v
            return cls(
                format=_require_str(data, "format"),
                scope_key=_require_str(data, "scope_key"),
                schema_version=_require_int(data, "schema_version"),
                generated_at=_require_str(data, "generated_at"),
                journal_entry_count=_require_int(data, "journal_entry_count"),
                journal_head_seq=_require_int(data, "journal_head_seq"),
                journal_head_hash=_require_str(data, "journal_head_hash"),
                journal_valid=_require_bool(data, "journal_valid"),
                memory_counts=parsed_counts,
                commitment_count=_require_int(data, "commitment_count"),
                block_count=_require_int(data, "block_count"),
                utility_count=_require_int(data, "utility_count"),
                manifest_hash=_require_str(data, "manifest_hash"),
            )
        except ValidationError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ValidationError(f"invalid manifest payload: {error}") from error


def build_manifest(
    conn: sqlite3.Connection,
    scope: MemoryScope | str,
    *,
    generated_at: str | None = None,
    hmac_key: bytes | str | None = None,
) -> StoreManifest:
    """Build a content-free self-hashing manifest for one exact scope."""
    scope_key = scope.scope_key if isinstance(scope, MemoryScope) else scope
    if not isinstance(scope_key, str) or not scope_key:
        raise ValidationError("scope must be a MemoryScope or non-empty scope_key")

    started_tx = not conn.in_transaction
    if started_tx:
        conn.execute("BEGIN")
    try:
        schema_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        verification = verify_chain(conn, scope_key, hmac_key=hmac_key)

        memory_counts: dict[str, int] = {status.value: 0 for status in MemoryStatus}
        for status_value, count in conn.execute(
            "SELECT status, count(*) FROM memories WHERE scope_key = ? GROUP BY status",
            (scope_key,),
        ):
            memory_counts[str(status_value)] = int(count)

        commitment_count = int(
            conn.execute(
                "SELECT count(*) FROM memory_commitments WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()[0]
        )
        block_count = int(
            conn.execute(
                "SELECT count(*) FROM memory_blocks WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()[0]
        )
        utility_count = int(
            conn.execute(
                "SELECT count(*) FROM memory_utility WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()[0]
        )
        if started_tx:
            conn.execute("COMMIT")
    except BaseException:
        if started_tx:
            conn.execute("ROLLBACK")
        raise

    timestamp = (
        generated_at
        if generated_at is not None
        else utc_now().isoformat(timespec="microseconds").replace("+00:00", "Z")
    )
    body = _manifest_body(
        format=MANIFEST_FORMAT,
        scope_key=scope_key,
        schema_version=schema_version,
        generated_at=timestamp,
        journal_entry_count=verification.entry_count,
        journal_head_seq=verification.head_seq,
        journal_head_hash=verification.head_hash,
        journal_valid=verification.valid,
        memory_counts=memory_counts,
        commitment_count=commitment_count,
        block_count=block_count,
        utility_count=utility_count,
    )
    manifest_hash = canonical_sha256(body)
    return StoreManifest(
        format=MANIFEST_FORMAT,
        scope_key=scope_key,
        schema_version=schema_version,
        generated_at=timestamp,
        journal_entry_count=verification.entry_count,
        journal_head_seq=verification.head_seq,
        journal_head_hash=verification.head_hash,
        journal_valid=verification.valid,
        memory_counts=memory_counts,
        commitment_count=commitment_count,
        block_count=block_count,
        utility_count=utility_count,
        manifest_hash=manifest_hash,
    )


def verify_manifest(manifest: StoreManifest | Mapping[str, Any]) -> bool:
    """Verify the format tag and canonical self-hash of *manifest*."""
    try:
        parsed = (
            manifest
            if isinstance(manifest, StoreManifest)
            else StoreManifest.from_dict(manifest)
        )
    except ValidationError:
        return False
    if parsed.format != MANIFEST_FORMAT:
        return False
    body = _manifest_body(
        format=parsed.format,
        scope_key=parsed.scope_key,
        schema_version=parsed.schema_version,
        generated_at=parsed.generated_at,
        journal_entry_count=parsed.journal_entry_count,
        journal_head_seq=parsed.journal_head_seq,
        journal_head_hash=parsed.journal_head_hash,
        journal_valid=parsed.journal_valid,
        memory_counts=parsed.memory_counts,
        commitment_count=parsed.commitment_count,
        block_count=parsed.block_count,
        utility_count=parsed.utility_count,
    )
    expected_hash = canonical_sha256(body)
    if (
        not isinstance(parsed.manifest_hash, str)
        or len(parsed.manifest_hash) != 64
        or not parsed.manifest_hash.isascii()
        or not all(ch in "0123456789abcdefABCDEF" for ch in parsed.manifest_hash)
    ):
        return False
    return hmac.compare_digest(expected_hash, parsed.manifest_hash)


__all__ = [
    "MANIFEST_FORMAT",
    "StoreManifest",
    "build_manifest",
    "verify_manifest",
]
