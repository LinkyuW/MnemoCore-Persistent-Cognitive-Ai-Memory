"""Small private helpers shared across agent-memory modules."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .errors import ValidationError


def format_utc_micro(value: datetime) -> str:
    """Render *value* as a UTC timestamp with microseconds and a ``Z`` suffix."""
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def reject_surrogates(value: str, template: str, label: str) -> None:
    """Raise ``ValidationError(template.format(label))`` if *value* is not UTF-8 encodable.

    The message is only formatted on failure so hot paths pay no formatting cost.
    """
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValidationError(template.format(label)) from error


def key_to_bytes(key: Any, name: str, error: type[Exception], expected: str) -> bytes:
    """Coerce a ``bytes``/``bytearray``/``str`` key to non-empty ``bytes``.

    Raises ``error(f"{name} must be {expected}")`` for other types and
    ``error(f"{name} must not be empty")`` for empty keys.
    """
    if isinstance(key, str):
        key_bytes = key.encode("utf-8")
    elif isinstance(key, (bytes, bytearray)):
        key_bytes = bytes(key)
    else:
        raise error(f"{name} must be {expected}")
    if not key_bytes:
        raise error(f"{name} must not be empty")
    return key_bytes


def is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0
