"""Deterministic canonical JSON serialization and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from .errors import ValidationError


def _normalize_value(value: Any, path: str = "$") -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"canonical JSON rejects non-finite float at {path}")
        # Normalize negative zero to positive zero for deterministic digests.
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError(
                    f"canonical JSON object keys must be strings at {path}"
                )
            normalized[key] = _normalize_value(item, f"{path}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [
            _normalize_value(item, f"{path}[{idx}]") for idx, item in enumerate(value)
        ]
    raise ValidationError(
        f"canonical JSON does not support value of type {type(value).__name__} at {path}"
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"canonical JSON rejects duplicate key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValidationError(f"canonical JSON rejects non-finite constant {token!r}")


def canonical_dumps(value: Any) -> str:
    """Serialize *value* to compact, deterministic ASCII canonical JSON."""
    normalized = _normalize_value(value)
    try:
        return json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValidationError(f"cannot serialize canonical JSON: {error}") from error


def canonical_loads(raw: str | bytes) -> Any:
    """Parse canonical JSON, rejecting duplicate keys and non-finite numbers."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValidationError(
                f"canonical JSON must be valid UTF-8: {error}"
            ) from error
    elif isinstance(raw, str):
        text = raw
    else:
        raise ValidationError("canonical_loads expects str or bytes")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except ValidationError:
        raise
    except (json.JSONDecodeError, ValueError) as error:
        raise ValidationError(f"invalid canonical JSON: {error}") from error
    return _normalize_value(parsed)


def canonical_sha256(value: Any) -> str:
    """Return the hex SHA-256 digest of ``canonical_dumps(value)``."""
    return hashlib.sha256(canonical_dumps(value).encode("utf-8")).hexdigest()


__all__ = [
    "canonical_dumps",
    "canonical_loads",
    "canonical_sha256",
]
