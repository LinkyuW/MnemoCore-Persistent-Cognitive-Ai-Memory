"""Shared bounded JSON metadata validation for public APIs and MCP servers."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any

METADATA_MAX_DEPTH = 3
METADATA_MAX_ITEMS = 50
METADATA_MAX_KEY_LENGTH = 64
METADATA_MAX_STRING_LENGTH = 1000
METADATA_MAX_TOTAL_BYTES = 16_384
METADATA_MAX_TOTAL_NODES = 200
METADATA_INT_MIN = -(1 << 63)
METADATA_INT_MAX = (1 << 63) - 1
METADATA_KEY_PATTERN = re.compile(r"\A[a-zA-Z0-9_.-]+\Z")


class _MetadataBudget:
    __slots__ = ("nodes", "estimated_bytes")

    def __init__(self) -> None:
        self.nodes = 0
        self.estimated_bytes = 0

    def consume(self, *, approx_bytes: int) -> None:
        self.nodes += 1
        if self.nodes > METADATA_MAX_TOTAL_NODES:
            raise ValueError(
                f"Metadata exceeds maximum element count of {METADATA_MAX_TOTAL_NODES}"
            )
        self.estimated_bytes += approx_bytes
        if self.estimated_bytes > METADATA_MAX_TOTAL_BYTES:
            raise ValueError(
                f"Metadata exceeds maximum serialized size of {METADATA_MAX_TOTAL_BYTES} bytes"
            )


def _validate_metadata_key(key: Any, *, path: str) -> None:
    if not isinstance(key, str):
        raise ValueError(f"Metadata key at '{path}' must be a string")
    if len(key) > METADATA_MAX_KEY_LENGTH:
        raise ValueError(f"Metadata key '{key[:20]}...' is too long")
    if METADATA_KEY_PATTERN.fullmatch(key) is None:
        raise ValueError(f"Metadata key '{key}' contains invalid characters")
    if key.startswith("_") or key.casefold().startswith("internal_"):
        raise ValueError(f"Metadata key '{key}' is reserved for internal use")


def _validate_metadata_value(
    value: Any,
    *,
    path: str,
    depth: int,
    budget: _MetadataBudget,
) -> Any:
    if depth > METADATA_MAX_DEPTH:
        raise ValueError(f"Metadata at '{path}' exceeds maximum nesting depth")
    if isinstance(value, str):
        if len(value) > METADATA_MAX_STRING_LENGTH:
            raise ValueError(f"Metadata value at '{path}' is too long")
        budget.consume(approx_bytes=len(value.encode("utf-8")) + 2)
        return value
    if value is None or isinstance(value, bool):
        budget.consume(approx_bytes=5)
        return value
    if isinstance(value, int):
        if value < METADATA_INT_MIN or value > METADATA_INT_MAX:
            raise ValueError(
                f"Metadata integer at '{path}' is outside 64-bit signed integer range"
            )
        budget.consume(approx_bytes=len(str(value)))
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Metadata value at '{path}' must be finite")
        budget.consume(approx_bytes=len(repr(value)))
        return value
    if isinstance(value, list):
        if len(value) > METADATA_MAX_ITEMS:
            raise ValueError(f"Metadata list at '{path}' is too large")
        budget.consume(approx_bytes=2 + len(value))
        return [
            _validate_metadata_value(
                item, path=f"{path}[{index}]", depth=depth + 1, budget=budget
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        if len(value) > METADATA_MAX_ITEMS:
            raise ValueError(f"Metadata object at '{path}' is too large")
        budget.consume(approx_bytes=2 + len(value) * 2)
        out: dict[str, Any] = {}
        for key, item in value.items():
            _validate_metadata_key(key, path=path)
            budget.estimated_bytes += len(key.encode("utf-8")) + 3
            if budget.estimated_bytes > METADATA_MAX_TOTAL_BYTES:
                raise ValueError(
                    f"Metadata exceeds maximum serialized size of {METADATA_MAX_TOTAL_BYTES} bytes"
                )
            out[key] = _validate_metadata_value(
                item, path=f"{path}.{key}", depth=depth + 1, budget=budget
            )
        return out
    raise ValueError(f"Metadata value at '{path}' must be JSON-compatible")


def validate_bounded_metadata(metadata: Any) -> dict[str, Any]:
    """Validate and copy bounded JSON-compatible metadata from untrusted callers."""
    if not isinstance(metadata, Mapping):
        raise ValueError("'metadata' must be a JSON object")
    budget = _MetadataBudget()
    validated = _validate_metadata_value(
        metadata, path="metadata", depth=0, budget=budget
    )
    if not isinstance(validated, dict):
        raise ValueError("'metadata' must be a JSON object")
    serialized = json.dumps(
        validated, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if len(serialized) > METADATA_MAX_TOTAL_BYTES:
        raise ValueError(
            f"Metadata exceeds maximum serialized size of {METADATA_MAX_TOTAL_BYTES} bytes"
        )
    return validated


__all__ = [
    "METADATA_INT_MAX",
    "METADATA_INT_MIN",
    "METADATA_KEY_PATTERN",
    "METADATA_MAX_DEPTH",
    "METADATA_MAX_ITEMS",
    "METADATA_MAX_KEY_LENGTH",
    "METADATA_MAX_STRING_LENGTH",
    "METADATA_MAX_TOTAL_BYTES",
    "METADATA_MAX_TOTAL_NODES",
    "validate_bounded_metadata",
]
