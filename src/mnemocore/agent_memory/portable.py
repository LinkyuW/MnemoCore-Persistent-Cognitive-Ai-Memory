"""Portable hash-verified memory bundles (``mnemocore.portable/1``)."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import sqlite3
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from ._util import key_to_bytes
from .admission import AdmissionConfig, AdmissionFilter
from .blocks import (
    _BLOCK_WRITTEN,
    _append_block_journal_entry,
    _ensure_blocks_table,
    _get_block_owner,
    _normalize_label,
    _table_exists,
    _validate_char_limit,
    _validate_description,
)
from .canonical import canonical_dumps, canonical_sha256
from .errors import ValidationError
from .fts_rows import insert_fts_row
from .hashchain import append_journal_entry, generate_salt, salted_commitment
from .models import (
    MAX_CONTENT_LENGTH,
    MEMORY_ID_PATTERN,
    MemoryEventType,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    utc_now,
)
from .provenance import MAX_CAVEAT_COUNT, Provenance, SourceTrust
from .sqlite_codecs import _timestamp_from_storage, _timestamp_to_storage
from .sqlite_writes import _canonical_json, _record_observation_payload
from .tx import write_tx
from .utility import UtilityLedger

BUNDLE_FORMAT = "mnemocore.portable/1"

# Caveat appended to every provenance mapping imported from a bundle that no
# signing key verified (P1-1): unsigned imports can never raise trust above
# DERIVED_SUMMARY and are always marked as imported-untrusted.
IMPORTED_UNTRUSTED_CAVEAT = "imported-untrusted"

_MILLI_SENTINEL = "__mnemocore_milli__"
_EXCLUDED_EXPORT_STATUSES = (
    MemoryStatus.FORGOTTEN.value,
    MemoryStatus.SUPERSEDED.value,
    MemoryStatus.CONTRADICTED.value,
    MemoryStatus.QUARANTINED.value,
)
MAX_BUNDLE_DEPTH = 32
MAX_BUNDLE_ITEMS = 100_000
MAX_IMPORTED_TASK_COUNT = 10_000
MAX_MEMORY_METADATA_BYTES = 262_144
_MAX_SAFE_MILLI = 9_000_000_000_000_000
_HEX_CHARS = frozenset("0123456789abcdef")
_TOP_LEVEL_DERIVED_FROM_RE = re.compile(
    r"^(?:export|body)\.memories\[\d+\]\.metadata\.provenance\.derived_from$"
)
_SCOPE_KEYS = frozenset(
    {"tenant_id", "user_id", "agent_id", "project_id", "session_id"}
)

# Secret-only admission filter used on every string and metadata entry.
_SECRET_ONLY_FILTER = AdmissionFilter(
    AdmissionConfig(
        min_length=1,
        max_length=MAX_CONTENT_LENGTH,
        reject_chitchat=False,
        reject_stack_traces=False,
        reject_code_dumps=False,
        dedup_enabled=False,
        reject_secrets=True,
    )
)


class BundleError(ValidationError):
    """Raised when a portable bundle fails validation, integrity, or security checks."""


@dataclass(frozen=True, slots=True)
class ImportReport:
    """Summary returned after importing a portable memory bundle into SQLite."""

    imported: int
    skipped_existing: int
    blocks_imported: int
    body_sha256: str
    journal_head: str | None
    utility_skipped_count: int = 0
    blocks_skipped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "imported": self.imported,
            "skipped_existing": self.skipped_existing,
            "blocks_imported": self.blocks_imported,
            "body_sha256": self.body_sha256,
            "journal_head": self.journal_head,
            "utility_skipped_count": self.utility_skipped_count,
            "blocks_skipped": self.blocks_skipped,
        }


def _float_to_milli(
    value: float, field_name: str, *, min_positive: bool = False
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BundleError(f"{field_name} must be a finite number")
    try:
        numeric = float(value)
    except (OverflowError, ValueError) as error:
        raise BundleError(f"{field_name} must be a finite number") from error
    if not math.isfinite(numeric):
        raise BundleError(f"{field_name} must be finite")
    scaled = numeric * 1000.0
    if not math.isfinite(scaled) or abs(scaled) > float(_MAX_SAFE_MILLI):
        raise BundleError(f"{field_name} exceeds milli-unit numeric bounds")
    try:
        milli = int(round(scaled))
    except (OverflowError, ValueError) as error:
        raise BundleError(f"{field_name} exceeds milli-unit numeric bounds") from error
    if abs(milli) > _MAX_SAFE_MILLI:
        raise BundleError(f"{field_name} exceeds milli-unit numeric bounds")
    if min_positive and numeric > 0.0 and milli <= 0:
        return 1
    return milli


def _milli_to_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BundleError(f"{field_name} must be an integer milli-unit")
    try:
        numeric = float(value) / 1000.0
    except OverflowError as error:
        raise BundleError(f"{field_name} exceeds float numeric bounds") from error
    if not math.isfinite(numeric):
        raise BundleError(f"{field_name} exceeds float numeric bounds")
    return numeric


def _check_depth(depth: int, path: str) -> None:
    if depth > MAX_BUNDLE_DEPTH:
        raise BundleError(
            f"bundle nesting depth exceeds maximum ({MAX_BUNDLE_DEPTH}) at {path}"
        )


def _encode_value(value: Any, path: str, *, _depth: int = 0) -> Any:
    _check_depth(_depth, path)
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return {_MILLI_SENTINEL: _float_to_milli(value, path)}
    if isinstance(value, Mapping):
        if _MILLI_SENTINEL in value:
            raise BundleError(f"reserved metadata key {_MILLI_SENTINEL!r} at {path}")
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise BundleError(f"metadata keys must be strings at {path}")
            encoded[key] = _encode_value(item, f"{path}.{key}", _depth=_depth + 1)
        return encoded
    if isinstance(value, (list, tuple)):
        return [
            _encode_value(item, f"{path}[{idx}]", _depth=_depth + 1)
            for idx, item in enumerate(value)
        ]
    raise BundleError(f"unsupported metadata type {type(value).__name__} at {path}")


def _decode_value(value: Any, path: str, *, _depth: int = 0) -> Any:
    _check_depth(_depth, path)
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        raise BundleError(f"raw float is not permitted in bundle body at {path}")
    if isinstance(value, Mapping):
        if _MILLI_SENTINEL in value:
            if len(value) != 1:
                raise BundleError(f"invalid milli wrapper at {path}")
            return _milli_to_float(value[_MILLI_SENTINEL], path)
        decoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise BundleError(f"metadata keys must be strings at {path}")
            decoded[key] = _decode_value(item, f"{path}.{key}", _depth=_depth + 1)
        return decoded
    if isinstance(value, list):
        return [
            _decode_value(item, f"{path}[{idx}]", _depth=_depth + 1)
            for idx, item in enumerate(value)
        ]
    raise BundleError(f"unsupported bundle value type {type(value).__name__} at {path}")


def _assert_no_floats(value: Any, path: str = "body", *, _depth: int = 0) -> None:
    _check_depth(_depth, path)
    if isinstance(value, float):
        raise BundleError(f"raw float is forbidden in portable bundle at {path}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise BundleError(f"object keys must be strings at {path}")
            _assert_no_floats(item, f"{path}.{key}", _depth=_depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_no_floats(item, f"{path}[{idx}]", _depth=_depth + 1)


def _check_secret_string(text: str, location: str) -> None:
    if len(text) > MAX_CONTENT_LENGTH:
        raise BundleError(
            f"bundle rejected at {location}: length ({len(text)}) exceeds "
            f"MAX_CONTENT_LENGTH ({MAX_CONTENT_LENGTH})"
        )
    decision = _SECRET_ONLY_FILTER.evaluate_content(text)
    if not decision.admitted:
        raise BundleError(
            f"bundle rejected at {location}: {decision.reason or 'secret detected'}"
        )


def _is_hex_32_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 32
        and all(ch in _HEX_CHARS for ch in value)
    )


def _scan_secrets_recursive(value: Any, location: str, *, _depth: int = 0) -> None:
    _check_depth(_depth, location)
    if isinstance(value, str):
        if value:
            _check_secret_string(value, location)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise BundleError(f"object keys must be strings at {location}")
            if key:
                _check_secret_string(key, f"{location}.<key>")
            _scan_secrets_recursive(item, f"{location}.{key}", _depth=_depth + 1)
        return
    if isinstance(value, (list, tuple)):
        skip_hex_ids = _depth == 2 and bool(_TOP_LEVEL_DERIVED_FROM_RE.match(location))
        for idx, item in enumerate(value):
            if skip_hex_ids and _is_hex_32_id(item):
                continue
            _scan_secrets_recursive(item, f"{location}[{idx}]", _depth=_depth + 1)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BundleError(f"{field_name} must be a non-empty string")
    return value


def _optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise BundleError(f"{field_name} must be a string or None")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise BundleError(f"{field_name} must be a boolean")
    return value


def _require_int(
    value: Any,
    field_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BundleError(f"{field_name} must be an integer")
    if minimum is not None and value < minimum:
        raise BundleError(f"{field_name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise BundleError(f"{field_name} must be <= {maximum}")
    return value


def _parse_timestamp(value: Any, field_name: str) -> str:
    text = _require_non_empty_str(value, field_name)
    try:
        parsed = _timestamp_from_storage(text, field_name)
    except ValidationError as error:
        raise BundleError(str(error)) from error
    return _timestamp_to_storage(parsed)


def _parse_optional_timestamp(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _parse_timestamp(value, field_name)


def _scope_payload(scope: MemoryScope) -> dict[str, Any]:
    return {
        "tenant_id": scope.tenant_id,
        "user_id": scope.user_id,
        "agent_id": scope.agent_id,
        "project_id": scope.project_id,
        "session_id": scope.session_id,
    }


def _export_memories(
    conn: sqlite3.Connection, scope_key: str
) -> tuple[list[dict[str, Any]], set[str]]:
    placeholders = ", ".join("?" for _ in _EXCLUDED_EXPORT_STATUSES)
    rows = conn.execute(
        f"""
        SELECT id, kind, content, metadata_json, status, confidence,
               observed_at, valid_from, valid_to, created_at, updated_at
        FROM memories
        WHERE scope_key = ?
          AND status NOT IN ({placeholders})
        ORDER BY created_at ASC, id ASC
        """,
        (scope_key, *_EXCLUDED_EXPORT_STATUSES),
    ).fetchall()
    memories: list[dict[str, Any]] = []
    exported_ids: set[str] = set()
    for row in rows:
        memory_id = str(row[0])
        exported_ids.add(memory_id)
        try:
            metadata = json.loads(str(row[3]))
        except (TypeError, ValueError) as error:
            raise BundleError(
                f"invalid metadata_json for memory {memory_id!r}: {error}"
            ) from error
        if not isinstance(metadata, dict):
            raise BundleError(f"metadata_json for memory {memory_id!r} must be a dict")
        memories.append(
            {
                "id": memory_id,
                "kind": str(row[1]),
                "content": str(row[2]),
                "metadata": _encode_value(metadata, f"memories[{memory_id}].metadata"),
                "status": str(row[4]),
                "confidence_milli": _float_to_milli(
                    float(row[5]), f"memories[{memory_id}].confidence"
                ),
                "observed_at": _parse_timestamp(
                    row[6], f"memories[{memory_id}].observed_at"
                ),
                "valid_from": _parse_optional_timestamp(
                    row[7], f"memories[{memory_id}].valid_from"
                ),
                "valid_to": _parse_optional_timestamp(
                    row[8], f"memories[{memory_id}].valid_to"
                ),
                "created_at": _parse_timestamp(
                    row[9], f"memories[{memory_id}].created_at"
                ),
                "updated_at": _parse_timestamp(
                    row[10], f"memories[{memory_id}].updated_at"
                ),
            }
        )
    return memories, exported_ids


def _export_relations(
    conn: sqlite3.Connection, scope_key: str, exported_ids: set[str]
) -> list[dict[str, Any]]:
    if not exported_ids:
        return []
    rows = conn.execute(
        """
        SELECT id, source_id, target_id, relation_type,
               valid_from, valid_to, confidence
        FROM memory_relations
        WHERE scope_key = ?
        ORDER BY created_at ASC, id ASC
        """,
        (scope_key,),
    ).fetchall()
    relations: list[dict[str, Any]] = []
    for row in rows:
        source_id = str(row[1])
        target_id = str(row[2])
        if source_id not in exported_ids or target_id not in exported_ids:
            continue
        rel_id = str(row[0])
        relations.append(
            {
                "id": rel_id,
                "source_id": source_id,
                "target_id": target_id,
                "relation_type": str(row[3]),
                "valid_from": _parse_optional_timestamp(
                    row[4], f"relations[{rel_id}].valid_from"
                ),
                "valid_to": _parse_optional_timestamp(
                    row[5], f"relations[{rel_id}].valid_to"
                ),
                "confidence_milli": _float_to_milli(
                    float(row[6]), f"relations[{rel_id}].confidence"
                ),
            }
        )
    return relations


def _export_blocks(conn: sqlite3.Connection, scope_key: str) -> list[dict[str, Any]]:
    if not _table_exists(conn, "memory_blocks"):
        return []
    rows = conn.execute(
        """
        SELECT label, value, description, char_limit, read_only, version, updated_at
        FROM memory_blocks
        WHERE scope_key = ?
        ORDER BY label ASC
        """,
        (scope_key,),
    ).fetchall()
    return [
        {
            "label": str(row[0]),
            "value": str(row[1]),
            "description": str(row[2]),
            "char_limit": int(row[3]),
            "read_only": bool(row[4]),
            "version": int(row[5]),
            "updated_at": _parse_timestamp(row[6], "blocks.updated_at"),
        }
        for row in rows
    ]


def _export_utility(
    conn: sqlite3.Connection, scope: MemoryScope, exported_ids: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    scope_key = scope.scope_key
    utility_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    model_decisions: list[dict[str, Any]] = []
    if not exported_ids:
        return utility_rows, context_rows, model_decisions

    if _table_exists(conn, "memory_utility"):
        rows = conn.execute(
            """
            SELECT memory_id, alpha, beta, neutral_count, helped_count,
                   harmed_count, distinct_harmful_tasks, retrieval_count,
                   last_outcome_at, retired, retired_reason, dormant,
                   unretired_at, updated_at
            FROM memory_utility
            WHERE scope_key = ?
            ORDER BY memory_id ASC
            """,
            (scope_key,),
        ).fetchall()
        for row in rows:
            memory_id = str(row[0])
            if memory_id not in exported_ids:
                continue
            utility_rows.append(
                {
                    "memory_id": memory_id,
                    "alpha_milli": _float_to_milli(
                        float(row[1]),
                        f"utility[{memory_id}].alpha",
                        min_positive=True,
                    ),
                    "beta_milli": _float_to_milli(
                        float(row[2]),
                        f"utility[{memory_id}].beta",
                        min_positive=True,
                    ),
                    "neutral_count": int(row[3]),
                    "helped_count": int(row[4]),
                    "harmed_count": int(row[5]),
                    "distinct_harmful_tasks": int(row[6]),
                    "retrieval_count": int(row[7]),
                    "last_outcome_at": _parse_optional_timestamp(
                        row[8], f"utility[{memory_id}].last_outcome_at"
                    ),
                    "retired": bool(row[9]),
                    "retired_reason": None if row[10] is None else str(row[10]),
                    "dormant": bool(row[11]),
                    "unretired_at": _parse_optional_timestamp(
                        row[12], f"utility[{memory_id}].unretired_at"
                    ),
                    "updated_at": _parse_timestamp(
                        row[13], f"utility[{memory_id}].updated_at"
                    ),
                }
            )

    if _table_exists(conn, "memory_utility_context"):
        rows = conn.execute(
            """
            SELECT memory_id, situation_key, model_id, agent_id,
                   alpha, beta, helped_count, harmed_count, neutral_count,
                   distinct_harmful_tasks, hidden, unretired_at, updated_at
            FROM memory_utility_context
            WHERE scope_key = ?
            ORDER BY memory_id ASC, situation_key ASC, model_id ASC, agent_id ASC
            """,
            (scope_key,),
        ).fetchall()
        for row in rows:
            memory_id = str(row[0])
            if memory_id not in exported_ids:
                continue
            context_rows.append(
                {
                    "memory_id": memory_id,
                    "situation_key": str(row[1]),
                    "model_id": str(row[2]),
                    "agent_id": str(row[3]),
                    "alpha_milli": _float_to_milli(
                        float(row[4]),
                        f"utility_context[{memory_id}].alpha",
                        min_positive=True,
                    ),
                    "beta_milli": _float_to_milli(
                        float(row[5]),
                        f"utility_context[{memory_id}].beta",
                        min_positive=True,
                    ),
                    "helped_count": int(row[6]),
                    "harmed_count": int(row[7]),
                    "neutral_count": int(row[8]),
                    "distinct_harmful_tasks": int(row[9]),
                    "hidden": bool(row[10]),
                    "unretired_at": _parse_optional_timestamp(
                        row[11], f"utility_context[{memory_id}].unretired_at"
                    ),
                    "updated_at": _parse_timestamp(
                        row[12], f"utility_context[{memory_id}].updated_at"
                    ),
                }
            )

    if _table_exists(conn, "memory_outcome_observations") and _table_exists(
        conn, "memory_utility_context"
    ):
        raw_decisions = UtilityLedger(conn, ensure_schema=False).export_model_decisions(
            scope, sorted(exported_ids)
        )
        for item in raw_decisions:
            normalized_item = dict(item)
            normalized_item["unretired_at"] = _parse_optional_timestamp(
                item.get("unretired_at"),
                f"model_decisions[{item.get('memory_id')}].unretired_at",
            )
            model_decisions.append(normalized_item)

    return utility_rows, context_rows, model_decisions


def _compute_bundle_hmac(body: Mapping[str, Any], signing_key: bytes | str) -> str:
    key_bytes = key_to_bytes(signing_key, "signing_key", BundleError, "bytes or str")
    canonical_body = canonical_dumps(body).encode("utf-8")
    return hmac.new(key_bytes, canonical_body, hashlib.sha256).hexdigest()


def _scan_exported_bundle_secrets(
    memories: Sequence[Mapping[str, Any]],
    decoded_metadata_by_id: Mapping[str, Mapping[str, Any]],
    relations: Sequence[Mapping[str, Any]],
    blocks: Sequence[Mapping[str, Any]],
    utility: Sequence[Mapping[str, Any]],
    utility_context: Sequence[Mapping[str, Any]],
    model_decisions: Sequence[Mapping[str, Any]] = (),
) -> None:
    for idx, mem in enumerate(memories):
        mem_id = str(mem["id"])
        content = str(mem["content"])
        if content:
            _check_secret_string(content, f"export.memories[{idx}].content")
        _scan_secrets_recursive(
            decoded_metadata_by_id[mem_id], f"export.memories[{idx}].metadata"
        )
    for idx, rel in enumerate(relations):
        rel_type = str(rel["relation_type"])
        if rel_type:
            _check_secret_string(rel_type, f"export.relations[{idx}].relation_type")
    for idx, blk in enumerate(blocks):
        for field in ("label", "value", "description"):
            text = str(blk[field])
            if text:
                _check_secret_string(text, f"export.blocks[{idx}].{field}")
    for idx, item in enumerate(utility):
        reason = item.get("retired_reason")
        if isinstance(reason, str) and reason:
            _check_secret_string(reason, f"export.utility[{idx}].retired_reason")
    for idx, item in enumerate(utility_context):
        for field in ("situation_key", "model_id", "agent_id"):
            text = str(item.get(field, ""))
            if text:
                _check_secret_string(text, f"export.utility_context[{idx}].{field}")
    for idx, item in enumerate(model_decisions):
        model_id = str(item.get("model_id", ""))
        if model_id:
            _check_secret_string(model_id, f"export.model_decisions[{idx}].model_id")


def export_bundle(
    conn: sqlite3.Connection,
    scope: MemoryScope,
    *,
    include_blocks: bool = True,
    include_utility: bool = True,
    allow_secrets: bool = False,
    signing_key: bytes | str | None = None,
) -> dict[str, Any]:
    """Export one scope's active memories, relations, blocks, and optional utility.

    Erased, forgotten, superseded, and contradicted records as well as commitment
    salts are never exported. All numeric fractional fields are encoded as
    integer milli-units so ``body_sha256`` is deterministic across platforms.

    By default (``allow_secrets=False``), exported content, metadata, relations,
    blocks, and utility text fields are scanned for secrets via
    ``AdmissionFilter`` and rejected with :class:`BundleError` if any match.
    Pass ``allow_secrets=True`` to opt out explicitly.

    Note: ``body_sha256`` alone detects corruption only. Supply ``signing_key``
    to attach an HMAC-SHA256 authenticity signature (``hmac_sha256``) over the
    canonical JSON ``body`` bytes.
    """
    if not isinstance(scope, MemoryScope):
        raise BundleError("scope must be a MemoryScope instance")

    memories, exported_ids = _export_memories(conn, scope.scope_key)
    relations = _export_relations(conn, scope.scope_key, exported_ids)
    blocks = _export_blocks(conn, scope.scope_key) if include_blocks else []
    if include_utility:
        utility, utility_context, model_decisions = _export_utility(
            conn, scope, exported_ids
        )
    else:
        utility, utility_context, model_decisions = [], [], []

    if not allow_secrets:
        decoded_metadata_by_id = {
            str(mem["id"]): _decode_value(
                mem["metadata"], f"export.memories[{mem['id']}].metadata"
            )
            for mem in memories
        }
        _scan_exported_bundle_secrets(
            memories,
            decoded_metadata_by_id,
            relations,
            blocks,
            utility,
            utility_context,
            model_decisions,
        )

    body: dict[str, Any] = {
        "exported_at": _timestamp_to_storage(utc_now()),
        "scope": _scope_payload(scope),
        "memories": memories,
        "relations": relations,
        "blocks": blocks,
        "utility": utility,
        "utility_context": utility_context,
        "model_decisions": model_decisions,
    }
    try:
        _assert_no_floats(body)
        digest = canonical_sha256(body)
        signature = (
            _compute_bundle_hmac(body, signing_key) if signing_key is not None else None
        )
    except (ValidationError, RecursionError) as error:
        raise BundleError(f"failed to hash bundle body: {error}") from error
    envelope: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "body_sha256": digest,
        "body": body,
    }
    if signature is not None:
        envelope["hmac_sha256"] = signature
    return envelope


def verify_bundle(
    bundle: Mapping[str, Any],
    *,
    signing_key: bytes | str | None = None,
) -> dict[str, Any]:
    """Verify bundle format, float-free body invariant, checksum, and optional HMAC.

    Without ``signing_key``, ``body_sha256`` acts as a corruption checksum only.
    When ``signing_key`` is supplied, ``bundle["hmac_sha256"]`` must be present
    and match the HMAC-SHA256 of canonical ``body`` bytes.
    """
    if not isinstance(bundle, Mapping):
        raise BundleError("bundle must be a mapping")
    fmt = bundle.get("format")
    if fmt != BUNDLE_FORMAT:
        raise BundleError(
            f"unsupported bundle format {fmt!r}; expected {BUNDLE_FORMAT!r}"
        )
    digest = bundle.get("body_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or not all(ch in _HEX_CHARS for ch in digest)
    ):
        raise BundleError("bundle body_sha256 must be a 64-char lowercase hex digest")
    body = bundle.get("body")
    if not isinstance(body, Mapping):
        raise BundleError("bundle body must be a mapping")

    try:
        _assert_no_floats(body)
    except RecursionError as error:
        raise BundleError(f"bundle nesting depth exceeded: {error}") from error
    for required_list_key in ("memories", "relations", "blocks"):
        items = body.get(required_list_key)
        if not isinstance(items, list):
            raise BundleError(f"bundle body.{required_list_key} must be a list")
        if len(items) > MAX_BUNDLE_ITEMS:
            raise BundleError(
                f"bundle body.{required_list_key} count ({len(items)}) exceeds "
                f"MAX_BUNDLE_ITEMS ({MAX_BUNDLE_ITEMS})"
            )
    for optional_list_key in ("utility", "utility_context", "model_decisions"):
        if optional_list_key in body:
            items = body[optional_list_key]
            if not isinstance(items, list):
                raise BundleError(f"bundle body.{optional_list_key} must be a list")
            if len(items) > MAX_BUNDLE_ITEMS:
                raise BundleError(
                    f"bundle body.{optional_list_key} count ({len(items)}) exceeds "
                    f"MAX_BUNDLE_ITEMS ({MAX_BUNDLE_ITEMS})"
                )
    if not isinstance(body.get("scope"), Mapping):
        raise BundleError("bundle body.scope must be a mapping")

    try:
        recomputed = canonical_sha256(body)
    except (ValidationError, RecursionError) as error:
        raise BundleError(
            f"bundle body is not valid canonical JSON: {error}"
        ) from error

    if not hmac.compare_digest(recomputed, digest):
        raise BundleError("bundle body_sha256 digest mismatch (tampered or corrupt)")

    if signing_key is not None:
        actual_sig = bundle.get("hmac_sha256")
        if (
            not isinstance(actual_sig, str)
            or len(actual_sig) != 64
            or not all(ch in _HEX_CHARS for ch in actual_sig)
        ):
            raise BundleError(
                "bundle hmac_sha256 signature missing or invalid "
                "(required when signing_key is provided)"
            )
        try:
            expected_sig = _compute_bundle_hmac(body, signing_key)
        except ValidationError as error:
            raise BundleError(f"failed to compute bundle HMAC: {error}") from error
        if not hmac.compare_digest(actual_sig, expected_sig):
            raise BundleError("bundle hmac_sha256 authentication failed")

    return dict(body)


def _normalize_imported_provenance(
    raw: Any, *, bundle_attested: bool, loc: str = "provenance"
) -> Provenance:
    """Canonicalize bundle-carried provenance, failing closed when unsigned.

    - The mapping shape is validated with ``Provenance.from_mapping``, which
      fails closed to ``EXTERNAL_UNTRUSTED`` on malformed input.
    - Without a verified ``signing_key`` (``bundle_attested=False``), trust above
      ``DERIVED_SUMMARY`` is downgraded to ``DERIVED_SUMMARY``, ``attested`` is
      forced to ``False``, and the ``imported-untrusted`` caveat is appended. If
      that would exceed ``MAX_CAVEAT_COUNT`` a ``BundleError`` is raised.
    - With a verified ``signing_key``, trust is kept and the record is marked
      ``attested=True``.
    """
    prov = Provenance.from_mapping(raw if isinstance(raw, Mapping) else {})
    if bundle_attested:
        return replace(prov, attested=True)
    if prov.source_trust.rank > SourceTrust.DERIVED_SUMMARY.rank:
        prov = replace(prov, source_trust=SourceTrust.DERIVED_SUMMARY)
    if len(prov.caveats) + 1 > MAX_CAVEAT_COUNT:
        raise BundleError(f"{loc}.provenance has too many caveats to mark as imported")
    return Provenance(
        source_trust=prov.source_trust,
        derived_from=prov.derived_from,
        origin=prov.origin,
        caveats=(*prov.caveats, IMPORTED_UNTRUSTED_CAVEAT),
        attested=False,
    )


def _validate_and_prepare_memories(
    raw_memories: Sequence[Any],
    scope: MemoryScope,
    admission_filter: AdmissionFilter | None,
    *,
    allow_secrets: bool = False,
    bundle_attested: bool = False,
) -> list[
    tuple[MemoryRecord, dict[str, Any], str, str, str | None, str | None, str, str]
]:
    prepared: list[
        tuple[MemoryRecord, dict[str, Any], str, str, str | None, str | None, str, str]
    ] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_memories):
        loc = f"body.memories[{idx}]"
        if not isinstance(entry, Mapping):
            raise BundleError(f"{loc} must be a mapping")
        memory_id = _require_non_empty_str(entry.get("id"), f"{loc}.id")
        if not MEMORY_ID_PATTERN.fullmatch(memory_id):
            raise BundleError(
                f"invalid memory id {memory_id!r} at {loc}.id: must match ^[A-Za-z0-9_.:-]{{1,64}}$"
            )
        if memory_id in seen_ids:
            raise BundleError(f"duplicate memory id {memory_id!r} in bundle")
        seen_ids.add(memory_id)

        kind_raw = _require_non_empty_str(entry.get("kind"), f"{loc}.kind")
        try:
            kind = MemoryKind(kind_raw)
        except ValueError as error:
            raise BundleError(f"invalid memory kind {kind_raw!r} at {loc}") from error

        status_raw = _require_non_empty_str(entry.get("status"), f"{loc}.status")
        if status_raw in _EXCLUDED_EXPORT_STATUSES:
            raise BundleError(
                f"bundle contains non-active memory status {status_raw!r} at {loc}"
            )
        try:
            status = MemoryStatus(status_raw)
        except ValueError as error:
            raise BundleError(
                f"invalid memory status {status_raw!r} at {loc}"
            ) from error

        content = entry.get("content")
        if not isinstance(content, str) or not content.strip():
            raise BundleError(f"{loc}.content must be a non-empty string")
        if len(content) > MAX_CONTENT_LENGTH:
            raise BundleError(
                f"{loc}.content length ({len(content)}) exceeds "
                f"MAX_CONTENT_LENGTH ({MAX_CONTENT_LENGTH})"
            )
        if not allow_secrets:
            _check_secret_string(content, f"{loc}.content")
        if admission_filter is not None:
            decision = admission_filter.evaluate_content(content)
            if not decision.admitted:
                raise BundleError(
                    f"admission filter rejected {loc}: {decision.reason or 'rejected'}"
                )

        raw_metadata = entry.get("metadata")
        if not isinstance(raw_metadata, Mapping):
            raise BundleError(f"{loc}.metadata must be a mapping")
        decoded_metadata = _decode_value(raw_metadata, f"{loc}.metadata")
        if not isinstance(decoded_metadata, dict):
            raise BundleError(f"{loc}.metadata must decode to a dict")
        try:
            encoded_meta_size = len(_canonical_json(decoded_metadata).encode("utf-8"))
        except ValidationError as error:
            raise BundleError(f"{loc}.metadata is not valid JSON: {error}") from error
        if encoded_meta_size > MAX_MEMORY_METADATA_BYTES:
            raise BundleError(
                f"{loc}.metadata serialized size ({encoded_meta_size} bytes) exceeds "
                f"MAX_MEMORY_METADATA_BYTES ({MAX_MEMORY_METADATA_BYTES})"
            )
        if not allow_secrets:
            _scan_secrets_recursive(decoded_metadata, f"{loc}.metadata")

        # Bundle-carried provenance is never trusted verbatim: it is parsed
        # fail-closed and, for unsigned bundles, capped at DERIVED_SUMMARY with an
        # "imported-untrusted" caveat (P1-1). Signed bundles keep trust and are
        # marked attested.
        if "provenance" in decoded_metadata:
            decoded_metadata["provenance"] = _normalize_imported_provenance(
                decoded_metadata["provenance"],
                bundle_attested=bundle_attested,
                loc=f"{loc}.metadata",
            ).to_dict()

        confidence = _milli_to_float(
            entry.get("confidence_milli"), f"{loc}.confidence_milli"
        )
        if not 0.0 <= confidence <= 1.0:
            raise BundleError(f"{loc}.confidence_milli out of [0, 1000] range")

        observed_str = _parse_timestamp(entry.get("observed_at"), f"{loc}.observed_at")
        valid_from_str = _parse_optional_timestamp(
            entry.get("valid_from"), f"{loc}.valid_from"
        )
        valid_to_str = _parse_optional_timestamp(
            entry.get("valid_to"), f"{loc}.valid_to"
        )
        created_str = _parse_timestamp(entry.get("created_at"), f"{loc}.created_at")
        updated_str = _parse_timestamp(entry.get("updated_at"), f"{loc}.updated_at")

        try:
            record = MemoryRecord(
                id=memory_id,
                scope=scope,
                kind=kind,
                content=content,
                metadata=decoded_metadata,
                status=status,
                confidence=confidence,
                observed_at=_timestamp_from_storage(observed_str, f"{loc}.observed_at"),
                valid_from=(
                    None
                    if valid_from_str is None
                    else _timestamp_from_storage(valid_from_str, f"{loc}.valid_from")
                ),
                valid_to=(
                    None
                    if valid_to_str is None
                    else _timestamp_from_storage(valid_to_str, f"{loc}.valid_to")
                ),
                created_at=_timestamp_from_storage(created_str, f"{loc}.created_at"),
                updated_at=_timestamp_from_storage(updated_str, f"{loc}.updated_at"),
            )
        except ValidationError as error:
            raise BundleError(f"invalid memory record at {loc}: {error}") from error
        prepared.append(
            (
                record,
                decoded_metadata,
                observed_str,
                updated_str,
                valid_from_str,
                valid_to_str,
                created_str,
                updated_str,
            )
        )
    return prepared


def _validate_and_prepare_relations(
    raw_relations: Sequence[Any],
    *,
    allow_secrets: bool = False,
) -> list[tuple[str, str, str, str, str | None, str | None, float]]:
    prepared: list[tuple[str, str, str, str, str | None, str | None, float]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_relations):
        loc = f"body.relations[{idx}]"
        if not isinstance(entry, Mapping):
            raise BundleError(f"{loc} must be a mapping")
        rel_id = _require_non_empty_str(entry.get("id"), f"{loc}.id")
        if rel_id in seen_ids:
            raise BundleError(f"duplicate relation id {rel_id!r} in bundle")
        seen_ids.add(rel_id)
        source_id = _require_non_empty_str(entry.get("source_id"), f"{loc}.source_id")
        target_id = _require_non_empty_str(entry.get("target_id"), f"{loc}.target_id")
        relation_type = _require_non_empty_str(
            entry.get("relation_type"), f"{loc}.relation_type"
        )
        if not allow_secrets:
            _check_secret_string(relation_type, f"{loc}.relation_type")
        valid_from_str = _parse_optional_timestamp(
            entry.get("valid_from"), f"{loc}.valid_from"
        )
        valid_to_str = _parse_optional_timestamp(
            entry.get("valid_to"), f"{loc}.valid_to"
        )
        confidence = _milli_to_float(
            entry.get("confidence_milli"), f"{loc}.confidence_milli"
        )
        if not 0.0 <= confidence <= 1.0:
            raise BundleError(f"{loc}.confidence_milli out of [0, 1000] range")
        prepared.append(
            (
                rel_id,
                source_id,
                target_id,
                relation_type,
                valid_from_str,
                valid_to_str,
                confidence,
            )
        )
    return prepared


def _validate_and_prepare_blocks(
    raw_blocks: Sequence[Any],
    admission_filter: AdmissionFilter | None,
    *,
    allow_secrets: bool = False,
) -> list[tuple[str, str, str, int, bool, int, str]]:
    prepared: list[tuple[str, str, str, int, bool, int, str]] = []
    seen_labels: set[str] = set()
    for idx, entry in enumerate(raw_blocks):
        loc = f"body.blocks[{idx}]"
        if not isinstance(entry, Mapping):
            raise BundleError(f"{loc} must be a mapping")
        raw_label = entry.get("label")
        if not isinstance(raw_label, str):
            raise BundleError(f"{loc}.label must be a string")
        try:
            label = _normalize_label(raw_label)
        except ValidationError as error:
            raise BundleError(str(error)) from error
        if label in seen_labels:
            raise BundleError(f"duplicate block label {label!r} in bundle")
        seen_labels.add(label)

        value = entry.get("value")
        if not isinstance(value, str):
            raise BundleError(f"{loc}.value must be a string")
        raw_description = entry.get("description", "")
        try:
            description = _validate_description(raw_description)
        except ValidationError as error:
            raise BundleError(f"{loc}.description: {error}") from error

        if not allow_secrets:
            _check_secret_string(label, f"{loc}.label")
        if value:
            if len(value) > MAX_CONTENT_LENGTH:
                raise BundleError(
                    f"{loc}.value length ({len(value)}) exceeds "
                    f"MAX_CONTENT_LENGTH ({MAX_CONTENT_LENGTH})"
                )
            if not allow_secrets:
                _check_secret_string(value, f"{loc}.value")
            if admission_filter is not None:
                decision = admission_filter.evaluate_content(value)
                if not decision.admitted:
                    raise BundleError(
                        f"admission filter rejected {loc}.value: "
                        f"{decision.reason or 'rejected'}"
                    )
        if description and not allow_secrets:
            _check_secret_string(description, f"{loc}.description")

        try:
            char_limit = _validate_char_limit(entry.get("char_limit"))
        except ValidationError as error:
            raise BundleError(f"{loc}.char_limit: {error}") from error
        if len(value) > char_limit:
            raise BundleError(
                f"{loc}.value length ({len(value)}) exceeds char_limit ({char_limit})"
            )
        read_only = _require_bool(entry.get("read_only", False), f"{loc}.read_only")
        version = _require_int(entry.get("version", 1), f"{loc}.version", minimum=1)
        updated_at = _parse_timestamp(entry.get("updated_at"), f"{loc}.updated_at")
        prepared.append(
            (label, value, description, char_limit, read_only, version, updated_at)
        )
    return prepared


def _validate_and_prepare_utility(
    raw_utility: Sequence[Any],
    raw_context: Sequence[Any],
    *,
    allow_secrets: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prepared_utility: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_utility):
        loc = f"body.utility[{idx}]"
        if not isinstance(entry, Mapping):
            raise BundleError(f"{loc} must be a mapping")
        memory_id = _require_non_empty_str(entry.get("memory_id"), f"{loc}.memory_id")
        alpha = _milli_to_float(entry.get("alpha_milli"), f"{loc}.alpha_milli")
        beta = _milli_to_float(entry.get("beta_milli"), f"{loc}.beta_milli")
        if alpha <= 0.0 or beta <= 0.0:
            raise BundleError(f"{loc} alpha/beta must be positive")
        retired_reason = _optional_str(
            entry.get("retired_reason"), f"{loc}.retired_reason"
        )
        if retired_reason and not allow_secrets:
            _check_secret_string(retired_reason, f"{loc}.retired_reason")
        prepared_utility.append(
            {
                "memory_id": memory_id,
                "alpha": alpha,
                "beta": beta,
                "neutral_count": _require_int(
                    entry.get("neutral_count", 0), f"{loc}.neutral_count", minimum=0
                ),
                "helped_count": _require_int(
                    entry.get("helped_count", 0), f"{loc}.helped_count", minimum=0
                ),
                "harmed_count": _require_int(
                    entry.get("harmed_count", 0), f"{loc}.harmed_count", minimum=0
                ),
                "distinct_harmful_tasks": _require_int(
                    entry.get("distinct_harmful_tasks", 0),
                    f"{loc}.distinct_harmful_tasks",
                    minimum=0,
                ),
                "retrieval_count": _require_int(
                    entry.get("retrieval_count", 0), f"{loc}.retrieval_count", minimum=0
                ),
                "last_outcome_at": _parse_optional_timestamp(
                    entry.get("last_outcome_at"), f"{loc}.last_outcome_at"
                ),
                "retired": int(
                    _require_bool(entry.get("retired", False), f"{loc}.retired")
                ),
                "retired_reason": retired_reason,
                "dormant": int(
                    _require_bool(entry.get("dormant", False), f"{loc}.dormant")
                ),
                "unretired_at": _parse_optional_timestamp(
                    entry.get("unretired_at"), f"{loc}.unretired_at"
                ),
                "updated_at": _parse_timestamp(
                    entry.get("updated_at"), f"{loc}.updated_at"
                ),
            }
        )

    prepared_context: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_context):
        loc = f"body.utility_context[{idx}]"
        if not isinstance(entry, Mapping):
            raise BundleError(f"{loc} must be a mapping")
        memory_id = _require_non_empty_str(entry.get("memory_id"), f"{loc}.memory_id")
        situation_key = entry.get("situation_key", "")
        model_id = entry.get("model_id", "")
        agent_id = entry.get("agent_id", "")
        if not isinstance(situation_key, str):
            raise BundleError(f"{loc}.situation_key must be a string")
        if not isinstance(model_id, str):
            raise BundleError(f"{loc}.model_id must be a string")
        if not isinstance(agent_id, str):
            raise BundleError(f"{loc}.agent_id must be a string")
        for field_name, val in (
            ("situation_key", situation_key),
            ("model_id", model_id),
            ("agent_id", agent_id),
        ):
            if val and not allow_secrets:
                _check_secret_string(val, f"{loc}.{field_name}")
        alpha = _milli_to_float(entry.get("alpha_milli"), f"{loc}.alpha_milli")
        beta = _milli_to_float(entry.get("beta_milli"), f"{loc}.beta_milli")
        if alpha <= 0.0 or beta <= 0.0:
            raise BundleError(f"{loc} alpha/beta must be positive")
        prepared_context.append(
            {
                "memory_id": memory_id,
                "situation_key": situation_key,
                "model_id": model_id,
                "agent_id": agent_id,
                "alpha": alpha,
                "beta": beta,
                "helped_count": _require_int(
                    entry.get("helped_count", 0), f"{loc}.helped_count", minimum=0
                ),
                "harmed_count": _require_int(
                    entry.get("harmed_count", 0), f"{loc}.harmed_count", minimum=0
                ),
                "neutral_count": _require_int(
                    entry.get("neutral_count", 0), f"{loc}.neutral_count", minimum=0
                ),
                "distinct_harmful_tasks": _require_int(
                    entry.get("distinct_harmful_tasks", 0),
                    f"{loc}.distinct_harmful_tasks",
                    minimum=0,
                ),
                "hidden": int(
                    _require_bool(entry.get("hidden", False), f"{loc}.hidden")
                ),
                "unretired_at": _parse_optional_timestamp(
                    entry.get("unretired_at"), f"{loc}.unretired_at"
                ),
                "updated_at": _parse_timestamp(
                    entry.get("updated_at"), f"{loc}.updated_at"
                ),
            }
        )
    return prepared_utility, prepared_context


def _validate_and_prepare_model_decisions(
    raw_decisions: Sequence[Any],
    *,
    allow_secrets: bool = False,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_decisions):
        loc = f"body.model_decisions[{idx}]"
        if not isinstance(entry, Mapping):
            raise BundleError(f"{loc} must be a mapping")
        memory_id = _require_non_empty_str(entry.get("memory_id"), f"{loc}.memory_id")
        model_id = _require_non_empty_str(entry.get("model_id"), f"{loc}.model_id")
        if not allow_secrets:
            _check_secret_string(model_id, f"{loc}.model_id")
        prepared.append(
            {
                "memory_id": memory_id,
                "model_id": model_id,
                "helpful_tasks": _require_int(
                    entry.get("helpful_tasks", 0),
                    f"{loc}.helpful_tasks",
                    minimum=0,
                    maximum=MAX_IMPORTED_TASK_COUNT,
                ),
                "harmful_tasks": _require_int(
                    entry.get("harmful_tasks", 0),
                    f"{loc}.harmful_tasks",
                    minimum=0,
                    maximum=MAX_IMPORTED_TASK_COUNT,
                ),
                "baseline_harmful_tasks": _require_int(
                    entry.get("baseline_harmful_tasks", 0),
                    f"{loc}.baseline_harmful_tasks",
                    minimum=0,
                    maximum=MAX_IMPORTED_TASK_COUNT,
                ),
                "hidden": _require_bool(entry.get("hidden", False), f"{loc}.hidden"),
                "unretired_at": _parse_optional_timestamp(
                    entry.get("unretired_at"), f"{loc}.unretired_at"
                ),
            }
        )
    return prepared


def _validate_bundle_scope_shape(raw_scope: Mapping[str, Any]) -> dict[str, Any]:
    if set(raw_scope.keys()) != _SCOPE_KEYS:
        raise BundleError(
            "bundle body.scope must contain exactly tenant_id, user_id, agent_id, "
            "project_id, and session_id"
        )
    try:
        MemoryScope(
            tenant_id=raw_scope["tenant_id"],
            user_id=raw_scope["user_id"],
            agent_id=raw_scope["agent_id"],
            project_id=raw_scope["project_id"],
            session_id=raw_scope["session_id"],
        )
    except (ValidationError, TypeError) as error:
        raise BundleError(f"invalid bundle body.scope: {error}") from error
    return dict(raw_scope)


def import_bundle(
    conn: sqlite3.Connection,
    scope: MemoryScope,
    bundle: Mapping[str, Any],
    *,
    admission_filter: AdmissionFilter | None = None,
    trust_ledger: bool = False,
    allow_rescope: bool = False,
    allow_secrets: bool = False,
    signing_key: bytes | str | None = None,
    caller_agent_id: str | None = None,
    journal_hmac_key: bytes | str | None = None,
    overwrite_blocks: bool = False,
) -> ImportReport:
    """Verify and atomically import a portable bundle into *scope*.

    By default (``allow_rescope=False``), ``body["scope"]`` must match *scope*
    exactly across ``tenant_id``, ``user_id``, ``agent_id``, ``project_id``, and
    ``session_id``; pass ``allow_rescope=True`` to intentionally re-scope
    imported records, relations, blocks, and optional utility into *scope*.

    By default (``allow_secrets=False``), every string in the bundle is scanned
    for secrets before any DB write occurs; pass ``allow_secrets=True`` to opt
    out explicitly (matching :func:`export_bundle`).

    When ``signing_key`` is supplied, ``bundle["hmac_sha256"]`` is verified
    before import (otherwise ``body_sha256`` serves as an integrity checksum
    only). Validation and secret scanning run across every memory, metadata
    entry, relation, and block before any database write occurs.

    Provenance mappings inside the bundle are never trusted verbatim: without a
    verified ``signing_key`` their trust is capped at ``DERIVED_SUMMARY`` and
    marked with the ``imported-untrusted`` caveat; with a verified
    ``signing_key`` trust is kept and the imported records are marked
    ``attested``.

    Utility aggregates, context rows, and content-free per-model decisions are
    ignored unless ``trust_ledger=True``. For legacy bundles that include
    ``utility_context`` without ``model_decisions``, ``UtilityLedger.hidden_for``
    falls back to ``memory_utility_context.hidden`` until new observations arrive.

    An unsigned bundle may create new writable blocks (creating a ``read_only``
    block requires a verified ``signing_key``) and never overwrites an existing
    block whose content differs: such blocks are left untouched and counted in
    ``ImportReport.blocks_skipped``. A verified ``signing_key`` or an explicit
    ``overwrite_blocks=True`` permits the overwrite (read-only and owner checks
    still apply). Imported memories get ``known_from``/``occurred_at`` set to
    the import time, so a bundle cannot backdate when the store learned a fact.
    """
    if not isinstance(scope, MemoryScope):
        raise BundleError("scope must be a MemoryScope instance")

    verified_body = verify_bundle(bundle, signing_key=signing_key)
    verified_sha256 = str(bundle["body_sha256"])

    # verify_bundle() already raised if the HMAC was required and invalid, so a
    # supplied signing_key means the bundle is authentic and attested.
    bundle_attested = signing_key is not None

    expected_scope = _scope_payload(scope)
    bundle_scope = _validate_bundle_scope_shape(verified_body["scope"])
    if not allow_rescope and bundle_scope != expected_scope:
        raise BundleError(
            "bundle scope does not match destination scope "
            "(pass allow_rescope=True to re-scope into target)"
        )

    prepared_memories = _validate_and_prepare_memories(
        verified_body["memories"],
        scope,
        admission_filter,
        allow_secrets=allow_secrets,
        bundle_attested=bundle_attested,
    )
    prepared_relations = _validate_and_prepare_relations(
        verified_body["relations"],
        allow_secrets=allow_secrets,
    )
    prepared_blocks = _validate_and_prepare_blocks(
        verified_body["blocks"],
        admission_filter,
        allow_secrets=allow_secrets,
    )
    if trust_ledger:
        prepared_utility, prepared_context = _validate_and_prepare_utility(
            verified_body.get("utility", []),
            verified_body.get("utility_context", []),
            allow_secrets=allow_secrets,
        )
        prepared_decisions = _validate_and_prepare_model_decisions(
            verified_body.get("model_decisions", []),
            allow_secrets=allow_secrets,
        )
        utility_skipped_count = 0
    else:
        prepared_utility, prepared_context, prepared_decisions = [], [], []
        utility_skipped_count = (
            len(verified_body.get("utility", []))
            + len(verified_body.get("utility_context", []))
            + len(verified_body.get("model_decisions", []))
        )

    bundle_memory_ids = {rec.id for rec, *_ in prepared_memories}
    now_str = _timestamp_to_storage(utc_now())
    imported = 0
    skipped_existing = 0
    blocks_imported = 0
    blocks_skipped = 0
    journal_head_hash: str | None = None
    memory_event_ids: dict[str, str] = {}

    with write_tx(conn, "mnemocore_block"):
        # Pre-check cross-scope ID conflicts, inactive existing records, and
        # target references atomically inside the write transaction.
        existing_scope_memory_ids: set[str] = set()
        skipped_inactive_memory_ids: set[str] = set()
        for rec, *_ in prepared_memories:
            existing_row = conn.execute(
                "SELECT scope_key, status FROM memories WHERE id = ?",
                (rec.id,),
            ).fetchone()
            if existing_row is not None:
                if str(existing_row[0]) != scope.scope_key:
                    raise BundleError(
                        f"memory id {rec.id!r} already exists in a different scope"
                    )
                existing_scope_memory_ids.add(rec.id)
                if str(existing_row[1]) != MemoryStatus.ACTIVE.value:
                    skipped_inactive_memory_ids.add(rec.id)

        for rel_id, source_id, target_id, *_ in prepared_relations:
            rel_row = conn.execute(
                "SELECT scope_key FROM memory_relations WHERE id = ?",
                (rel_id,),
            ).fetchone()
            if rel_row is not None and str(rel_row[0]) != scope.scope_key:
                raise BundleError(
                    f"relation id {rel_id!r} already exists in a different scope"
                )
            for endpoint_name, endpoint_id in (
                ("source_id", source_id),
                ("target_id", target_id),
            ):
                if endpoint_id in bundle_memory_ids:
                    continue
                ep_row = conn.execute(
                    "SELECT scope_key FROM memories WHERE id = ?",
                    (endpoint_id,),
                ).fetchone()
                if ep_row is None or str(ep_row[0]) != scope.scope_key:
                    raise BundleError(
                        f"relation {rel_id!r} {endpoint_name} {endpoint_id!r} "
                        "does not exist in target scope"
                    )

        for entry in (*prepared_utility, *prepared_context, *prepared_decisions):
            target_id = str(entry["memory_id"])
            if target_id in bundle_memory_ids:
                continue
            mem_row = conn.execute(
                "SELECT scope_key, status FROM memories WHERE id = ?",
                (target_id,),
            ).fetchone()
            if mem_row is None or str(mem_row[0]) != scope.scope_key:
                raise BundleError(
                    f"utility entry references memory {target_id!r} outside target scope"
                )
            if str(mem_row[1]) != MemoryStatus.ACTIVE.value:
                skipped_inactive_memory_ids.add(target_id)

        if prepared_blocks:
            _ensure_blocks_table(conn)

        has_commitments = _table_exists(conn, "memory_commitments")
        has_journal = _table_exists(conn, "audit_journal")
        has_utility = _table_exists(conn, "memory_utility")
        has_utility_context = _table_exists(conn, "memory_utility_context")
        has_outcome_observations = _table_exists(conn, "memory_outcome_observations")

        for (
            record,
            decoded_metadata,
            observed_str,
            _unused_updated,
            valid_from_str,
            valid_to_str,
            created_str,
            updated_str,
        ) in prepared_memories:
            if record.id in existing_scope_memory_ids:
                skipped_existing += 1
                continue

            event_id = uuid4().hex
            memory_event_ids[record.id] = event_id
            metadata_json = _canonical_json(decoded_metadata)
            payload_json = _canonical_json(_record_observation_payload(record))
            conn.execute(
                """
                INSERT INTO memory_events (
                    id, memory_id, scope_key, tenant_id, user_id, agent_id,
                    project_id, session_id, event_type, payload_json,
                    idempotency_key, occurred_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    record.id,
                    scope.scope_key,
                    scope.tenant_id,
                    scope.user_id,
                    scope.agent_id,
                    scope.project_id,
                    scope.session_id,
                    MemoryEventType.REMEMBERED.value,
                    payload_json,
                    None,
                    now_str,
                    now_str,
                ),
            )
            conn.execute(
                """
                INSERT INTO memories (
                    id, scope_key, tenant_id, user_id, agent_id, project_id,
                    session_id, kind, content, metadata_json, status,
                    confidence, observed_at, valid_from, valid_to,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    scope.scope_key,
                    scope.tenant_id,
                    scope.user_id,
                    scope.agent_id,
                    scope.project_id,
                    scope.session_id,
                    record.kind.value,
                    record.content,
                    metadata_json,
                    record.status.value,
                    record.confidence,
                    observed_str,
                    valid_from_str,
                    valid_to_str,
                    created_str,
                    updated_str,
                ),
            )
            conn.execute(
                """
                INSERT INTO memory_lifecycle (
                    memory_id, scope_key, status, known_from, known_to,
                    valid_from, valid_to, event_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    scope.scope_key,
                    record.status.value,
                    now_str,
                    None,
                    valid_from_str,
                    valid_to_str,
                    event_id,
                    now_str,
                ),
            )
            conn.execute(
                """
                INSERT INTO memory_history (
                    id, memory_id, event_id, action, status, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid4().hex,
                    record.id,
                    event_id,
                    MemoryEventType.REMEMBERED.value,
                    record.status.value,
                    _canonical_json({"imported_from_bundle": verified_sha256}),
                    now_str,
                ),
            )
            insert_fts_row(conn, record.id, record.content)
            if has_commitments:
                salt = generate_salt()
                conn.execute(
                    """
                    INSERT INTO memory_commitments (
                        memory_id, scope_key, content_salt, content_hash,
                        metadata_hash, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.id,
                        scope.scope_key,
                        salt,
                        salted_commitment(salt, record.content),
                        salted_commitment(salt, metadata_json),
                        "committed",
                        now_str,
                    ),
                )
            imported += 1

        for (
            rel_id,
            source_id,
            target_id,
            relation_type,
            valid_from_str,
            valid_to_str,
            confidence,
        ) in prepared_relations:
            existing_rel = conn.execute(
                "SELECT 1 FROM memory_relations WHERE id = ?",
                (rel_id,),
            ).fetchone()
            if existing_rel is not None:
                continue
            rel_event_id = memory_event_ids.get(source_id)
            if rel_event_id is None:
                event_row = conn.execute(
                    """
                    SELECT id
                    FROM memory_events
                    WHERE memory_id = ? AND scope_key = ?
                    ORDER BY created_at ASC, id ASC
                    LIMIT 1
                    """,
                    (source_id, scope.scope_key),
                ).fetchone()
                if event_row is None:
                    raise BundleError(
                        f"relation {rel_id!r} source {source_id!r} has no event in scope"
                    )
                rel_event_id = str(event_row[0])
            conn.execute(
                """
                INSERT INTO memory_relations (
                    id, scope_key, source_id, target_id, relation_type,
                    valid_from, valid_to, confidence, event_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel_id,
                    scope.scope_key,
                    source_id,
                    target_id,
                    relation_type,
                    valid_from_str,
                    valid_to_str,
                    confidence,
                    rel_event_id,
                    now_str,
                ),
            )

        for (
            label,
            value,
            description,
            char_limit,
            read_only,
            version,
            updated_at,
        ) in prepared_blocks:
            existing_block = conn.execute(
                """
                SELECT value, description, char_limit, read_only, version
                FROM memory_blocks
                WHERE scope_key = ? AND label = ?
                """,
                (scope.scope_key, label),
            ).fetchone()
            if existing_block is None:
                if not bundle_attested and read_only:
                    # Fail closed for the whole import: an unsigned bundle must
                    # never author a read_only directive. Scopes that use
                    # read_only blocks therefore need `signing_key=` on both
                    # export and import (see SECURITY.md).
                    raise BundleError(
                        "unsigned bundles cannot create read_only blocks; "
                        "export and import with signing_key= to restore them"
                    )
                conn.execute(
                    """
                    INSERT INTO memory_blocks (
                        scope_key, label, value, description,
                        char_limit, read_only, version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scope.scope_key,
                        label,
                        value,
                        description,
                        char_limit,
                        int(read_only),
                        version,
                        updated_at,
                    ),
                )
                # Block bodies are prompt-injected, so an imported block must
                # carry the same journal anchor as an API-written one; otherwise
                # a raw-SQL rewrite of this row is invisible to
                # `verify_commitments()` (see the block audit contract).
                _append_block_journal_entry(
                    conn,
                    scope_key=scope.scope_key,
                    event_type=_BLOCK_WRITTEN,
                    label=label,
                    version=version,
                    value=value,
                    description=description,
                    read_only=read_only,
                    created_at=now_str,
                    hmac_key=journal_hmac_key,
                )
                blocks_imported += 1
                continue

            same_content = (
                str(existing_block[0]) == value
                and str(existing_block[1]) == description
                and int(existing_block[2]) == char_limit
                and bool(existing_block[3]) == read_only
            )
            if same_content:
                continue
            if not (bundle_attested or overwrite_blocks):
                blocks_skipped += 1
                continue
            if bool(existing_block[3]):
                raise BundleError(
                    f"cannot overwrite read-only block {label!r} in scope"
                )
            existing_owner = _get_block_owner(conn, scope.scope_key, label)
            if existing_owner is not None and caller_agent_id != existing_owner:
                raise BundleError(
                    f"cannot overwrite owner-protected block {label!r} "
                    f"owned by {existing_owner!r}"
                )
            conn.execute(
                """
                UPDATE memory_blocks
                SET value = ?, description = ?, char_limit = ?,
                    read_only = ?, version = ?, updated_at = ?
                WHERE scope_key = ? AND label = ?
                """,
                (
                    value,
                    description,
                    char_limit,
                    int(read_only),
                    int(existing_block[4]) + 1,
                    now_str,
                    scope.scope_key,
                    label,
                ),
            )
            _append_block_journal_entry(
                conn,
                scope_key=scope.scope_key,
                event_type=_BLOCK_WRITTEN,
                label=label,
                version=int(existing_block[4]) + 1,
                value=value,
                description=description,
                read_only=read_only,
                created_at=now_str,
                hmac_key=journal_hmac_key,
            )
            blocks_imported += 1

        active_decisions = [
            item
            for item in prepared_decisions
            if item["memory_id"] not in skipped_inactive_memory_ids
        ]
        if trust_ledger and active_decisions and has_outcome_observations:
            try:
                UtilityLedger(conn, ensure_schema=False).import_model_decisions(
                    scope, active_decisions
                )
            except ValidationError as error:
                raise BundleError(str(error)) from error

        if trust_ledger and has_utility:
            for item in prepared_utility:
                if item["memory_id"] in skipped_inactive_memory_ids:
                    continue
                conn.execute(
                    """
                    INSERT INTO memory_utility (
                        memory_id, scope_key, alpha, beta, neutral_count,
                        helped_count, harmed_count, distinct_harmful_tasks,
                        retrieval_count, last_outcome_at, retired, retired_reason,
                        dormant, unretired_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(memory_id) DO UPDATE SET
                        alpha = excluded.alpha,
                        beta = excluded.beta,
                        neutral_count = excluded.neutral_count,
                        helped_count = excluded.helped_count,
                        harmed_count = excluded.harmed_count,
                        distinct_harmful_tasks = excluded.distinct_harmful_tasks,
                        retrieval_count = excluded.retrieval_count,
                        last_outcome_at = excluded.last_outcome_at,
                        retired = excluded.retired,
                        retired_reason = excluded.retired_reason,
                        dormant = excluded.dormant,
                        unretired_at = excluded.unretired_at,
                        updated_at = excluded.updated_at
                    WHERE memory_utility.scope_key = excluded.scope_key
                    """,
                    (
                        item["memory_id"],
                        scope.scope_key,
                        item["alpha"],
                        item["beta"],
                        item["neutral_count"],
                        item["helped_count"],
                        item["harmed_count"],
                        item["distinct_harmful_tasks"],
                        item["retrieval_count"],
                        item["last_outcome_at"],
                        item["retired"],
                        item["retired_reason"],
                        item["dormant"],
                        item["unretired_at"],
                        item["updated_at"],
                    ),
                )

        if trust_ledger and has_utility_context:
            for item in prepared_context:
                if item["memory_id"] in skipped_inactive_memory_ids:
                    continue
                conn.execute(
                    """
                    INSERT INTO memory_utility_context (
                        memory_id, scope_key, situation_key, model_id, agent_id,
                        alpha, beta, helped_count, harmed_count, neutral_count,
                        distinct_harmful_tasks, hidden, unretired_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(memory_id, scope_key, situation_key, model_id, agent_id)
                    DO UPDATE SET
                        alpha = excluded.alpha,
                        beta = excluded.beta,
                        helped_count = excluded.helped_count,
                        harmed_count = excluded.harmed_count,
                        neutral_count = excluded.neutral_count,
                        distinct_harmful_tasks = excluded.distinct_harmful_tasks,
                        hidden = excluded.hidden,
                        unretired_at = excluded.unretired_at,
                        updated_at = excluded.updated_at
                    """,
                    (
                        item["memory_id"],
                        scope.scope_key,
                        item["situation_key"],
                        item["model_id"],
                        item["agent_id"],
                        item["alpha"],
                        item["beta"],
                        item["helped_count"],
                        item["harmed_count"],
                        item["neutral_count"],
                        item["distinct_harmful_tasks"],
                        item["hidden"],
                        item["unretired_at"],
                        item["updated_at"],
                    ),
                )

        if has_journal:
            journal_entry = append_journal_entry(
                conn,
                scope_key=scope.scope_key,
                event_type="bundle_imported",
                memory_id=None,
                commitment=verified_sha256,
                payload={
                    "body_sha256": verified_sha256,
                    "imported": imported,
                    "skipped_existing": skipped_existing,
                    "blocks_imported": blocks_imported,
                    "blocks_skipped": blocks_skipped,
                    "trust_ledger": bool(trust_ledger),
                },
                hmac_key=journal_hmac_key,
            )
            journal_head_hash = journal_entry.entry_hash

    return ImportReport(
        imported=imported,
        skipped_existing=skipped_existing,
        blocks_imported=blocks_imported,
        body_sha256=verified_sha256,
        journal_head=journal_head_hash,
        utility_skipped_count=utility_skipped_count,
        blocks_skipped=blocks_skipped,
    )


def _current_windows_user_sid() -> str:
    """Resolve the current process token user SID via Win32 advapi32."""
    import ctypes
    from ctypes import wintypes

    token_query = 0x0008
    token_user_info_class = 1

    class _SidAndAttributes(ctypes.Structure):
        _fields_ = [
            ("Sid", ctypes.c_void_p),
            ("Attributes", wintypes.DWORD),
        ]

    class _TokenUser(ctypes.Structure):
        _fields_ = [("User", _SidAndAttributes)]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    except (AttributeError, OSError) as error:
        raise BundleError(
            f"failed to resolve current user SID for Windows ACL restriction: {error}"
        ) from error

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        kernel32.GetCurrentProcess(), token_query, ctypes.byref(token)
    ):
        err = ctypes.get_last_error()  # type: ignore[attr-defined]
        raise BundleError(
            f"failed to open Windows process token for ACL restriction (error {err})"
        )
    try:
        needed = wintypes.DWORD(0)
        advapi32.GetTokenInformation(
            token, token_user_info_class, None, 0, ctypes.byref(needed)
        )
        if needed.value == 0:
            err = ctypes.get_last_error()  # type: ignore[attr-defined]
            raise BundleError(
                f"failed to query Windows token user size for ACL restriction (error {err})"
            )
        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(
            token, token_user_info_class, buf, needed.value, ctypes.byref(needed)
        ):
            err = ctypes.get_last_error()  # type: ignore[attr-defined]
            raise BundleError(
                f"failed to read Windows token user for ACL restriction (error {err})"
            )
        token_user = _TokenUser.from_buffer(buf)
        sid_ptr = ctypes.c_void_p()
        if not advapi32.ConvertSidToStringSidW(
            token_user.User.Sid, ctypes.byref(sid_ptr)
        ):
            err = ctypes.get_last_error()  # type: ignore[attr-defined]
            raise BundleError(
                f"failed to format Windows user SID for ACL restriction (error {err})"
            )
        try:
            if not sid_ptr.value:
                raise BundleError(
                    "failed to resolve valid Windows user SID for ACL restriction"
                )
            sid = ctypes.wstring_at(sid_ptr.value)
        finally:
            if sid_ptr.value:
                kernel32.LocalFree(sid_ptr)
        if not sid or not sid.startswith("S-"):
            raise BundleError(
                "failed to resolve valid Windows user SID for ACL restriction"
            )
        return sid
    finally:
        kernel32.CloseHandle(token)


def restrict_bundle_file_permissions(path: Path) -> None:
    """Restrict an exported bundle file to the current user only.

    Rejects symlink targets on all platforms. On POSIX this applies owner-only
    ``0o600`` (best-effort, matching ``erasure._restrict_file_permissions``).
    On Windows (``os.name == "nt"``), this resolves the current user's actual
    process-token SID via Win32 ``advapi32`` and invokes ``System32\\icacls.exe``
    with ``/L`` to remove inherited ACEs and grant only that SID full control::

        %SystemRoot%\\System32\\icacls.exe <path> /L /inheritance:r /grant:r *<SID>:F

    On Windows the call fails closed with :class:`BundleError` if the SID
    cannot be resolved or the ACL cannot be applied.
    """
    if path.is_symlink():
        raise BundleError(f"bundle path must not be a symlink: {path}")
    if os.name == "nt":
        sid = _current_windows_user_sid()
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        icacls_exe = Path(system_root) / "System32" / "icacls.exe"
        try:
            result = subprocess.run(
                [
                    str(icacls_exe),
                    str(path),
                    "/L",
                    "/inheritance:r",
                    "/grant:r",
                    f"*{sid}:F",
                ],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise BundleError(
                f"failed to restrict bundle file ACLs on Windows for {path}: {error}"
            ) from error
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise BundleError(
                f"failed to restrict bundle file ACLs on Windows for {path}: "
                f"{detail or 'icacls exited with code ' + str(result.returncode)}"
            )
        return
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except OSError:
        # Best-effort on filesystems or mounts that reject chmod.
        pass


__all__ = [
    "BUNDLE_FORMAT",
    "BundleError",
    "ImportReport",
    "MAX_BUNDLE_DEPTH",
    "MAX_BUNDLE_ITEMS",
    "MAX_IMPORTED_TASK_COUNT",
    "MAX_MEMORY_METADATA_BYTES",
    "export_bundle",
    "import_bundle",
    "restrict_bundle_file_permissions",
    "verify_bundle",
]
