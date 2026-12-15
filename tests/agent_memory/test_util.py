"""Tests for the private shared helpers in ``agent_memory._util``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mnemocore.agent_memory._util import (
    format_utc_micro,
    is_positive_int,
    key_to_bytes,
    reject_surrogates,
)
from mnemocore.agent_memory.errors import ValidationError


def test_format_utc_micro_converts_offsets_and_pads_microseconds() -> None:
    plus_two = timezone(timedelta(hours=2))
    assert (
        format_utc_micro(datetime(2026, 1, 2, 5, 4, 5, tzinfo=plus_two))
        == "2026-01-02T03:04:05.000000Z"
    )
    assert (
        format_utc_micro(datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc))
        == "2026-01-02T03:04:05.123456Z"
    )


def test_key_to_bytes_accepts_str_bytes_and_bytearray() -> None:
    assert key_to_bytes("kéy", "k", ValueError, "bytes or str") == "kéy".encode()
    assert key_to_bytes(b"abc", "k", ValueError, "bytes or str") == b"abc"
    assert key_to_bytes(bytearray(b"abc"), "k", ValueError, "bytes or str") == b"abc"


@pytest.mark.parametrize("bad", [1, 1.5, object(), ["a"]])
def test_key_to_bytes_rejects_other_types_with_caller_error_and_message(
    bad: object,
) -> None:
    with pytest.raises(ValidationError, match="^hmac_key must be bytes, str, or None$"):
        key_to_bytes(bad, "hmac_key", ValidationError, "bytes, str, or None")


@pytest.mark.parametrize("empty", ["", b"", bytearray()])
def test_key_to_bytes_rejects_empty_keys(empty: object) -> None:
    with pytest.raises(ValueError, match="^signing_key must not be empty$"):
        key_to_bytes(empty, "signing_key", ValueError, "bytes or str")


def test_reject_surrogates_formats_message_and_chains_cause() -> None:
    reject_surrogates("fine", "{} bad", "x")
    with pytest.raises(ValidationError, match=r"^field \{y\} bad$") as info:
        reject_surrogates("a\ud800b", "{} bad", "field {y}")
    assert isinstance(info.value.__cause__, UnicodeEncodeError)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, True),
        (10**9, True),
        (0, False),
        (-1, False),
        (True, False),
        (1.0, False),
        ("1", False),
    ],
)
def test_is_positive_int(value: object, expected: bool) -> None:
    assert is_positive_int(value) is expected
