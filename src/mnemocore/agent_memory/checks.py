"""Deterministic verifier receipt aggregation.

Every required check must be present to pass. A failed required check blocks;
a missing, not-run, or zero-test check requires review and never counts as a pass.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any

from .errors import ValidationError

_VALID_STATUSES = frozenset({"passed", "failed", "not_run"})


class CheckVerdict(str, Enum):
    """Outcome verdict derived from deterministic verification checks."""

    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class ReceiptError(ValidationError, ValueError):
    """Raised when a verification receipt is malformed or inconsistent.

    Experimental: no shipped surface calls this; may change or be removed in any minor release (see ``mnemocore.experimental``).
    """


def _require_non_negative_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ReceiptError(f"{name} must be a non-negative integer")
    return value


def verdict_from_checks(
    checks: Iterable[Mapping[str, Any]],
    required: Iterable[str],
) -> CheckVerdict:
    """Aggregate deterministic check receipts into a release verdict.

    Experimental: no shipped surface calls this; may change or be removed in any minor release (see ``mnemocore.experimental``).

    Rules:
    - At least one non-empty required check ID must be specified.
    - Every check receipt must provide a non-empty string ``check_id`` and a
      valid ``status`` in ``{"passed", "failed", "not_run"}`` with no duplicates.
    - ``test_count``, when provided and not ``None``, must be a non-negative
      integer (never a boolean); a ``"passed"`` check with ``test_count == 0``
      is downgraded to ``"not_run"`` because zero executed tests is not evidence
      of success.
    - ``exit_code``, when provided and not ``None``, must be an integer (never a
      boolean); a ``"passed"`` check with a non-zero ``exit_code`` raises
      :class:`ReceiptError`.
    - Any required check with status ``"failed"`` yields ``CheckVerdict.BLOCK``.
    - Any required check missing or not ``"passed"`` yields ``CheckVerdict.REVIEW``.
    - Only when every required check is ``"passed"`` does it yield
      ``CheckVerdict.ALLOW``.
    """
    if isinstance(required, (str, bytes, Mapping)) or not isinstance(
        required, Iterable
    ):
        raise ReceiptError("required must be an iterable of non-empty check ids")
    if isinstance(checks, (str, bytes, Mapping)) or not isinstance(checks, Iterable):
        raise ReceiptError("checks must be an iterable of check receipt mappings")

    required_ids: set[str] = set()
    for req_id in required:
        if not isinstance(req_id, str) or not req_id.strip():
            raise ReceiptError("required check ids must be non-empty strings")
        required_ids.add(req_id.strip())
    if not required_ids:
        raise ReceiptError("at least one required check id is needed")

    statuses: dict[str, str] = {}
    for entry in checks:
        if not isinstance(entry, Mapping):
            raise ReceiptError("each check receipt must be a mapping")
        raw_id = entry.get("check_id")
        raw_status = entry.get("status")
        if (
            not isinstance(raw_id, str)
            or not raw_id.strip()
            or not isinstance(raw_status, str)
            or raw_status not in _VALID_STATUSES
        ):
            raise ReceiptError(
                "each check requires a non-empty check_id and valid status"
            )
        check_id: str = raw_id.strip()
        status: str = raw_status
        if check_id in statuses:
            raise ReceiptError(f"duplicate check_id: {check_id}")

        exit_code = entry.get("exit_code")
        if exit_code is not None:
            if not isinstance(exit_code, int) or isinstance(exit_code, bool):
                raise ReceiptError(f"invalid exit_code for check {check_id}")
            if status == "passed" and exit_code != 0:
                raise ReceiptError(f"passed check with non-zero exit_code: {check_id}")

        test_count = entry.get("test_count")
        if test_count is not None:
            parsed_count = _require_non_negative_int(test_count, "test_count")
            if status == "passed" and parsed_count == 0:
                status = "not_run"

        statuses[check_id] = status

    if any(statuses.get(req_id) == "failed" for req_id in required_ids):
        return CheckVerdict.BLOCK
    if any(statuses.get(req_id) != "passed" for req_id in required_ids):
        return CheckVerdict.REVIEW
    return CheckVerdict.ALLOW


def verdict_from_tests(
    passed: int,
    failed: int,
    errors: int = 0,
) -> CheckVerdict:
    """Convert test execution counts into an honest :class:`CheckVerdict`.

    Experimental: no shipped surface calls this; may change or be removed in any minor release (see ``mnemocore.experimental``).
    """
    passed_count = _require_non_negative_int(passed, "passed")
    failed_count = _require_non_negative_int(failed, "failed")
    error_count = _require_non_negative_int(errors, "errors")
    if failed_count > 0 or error_count > 0:
        return CheckVerdict.BLOCK
    if passed_count == 0:
        return CheckVerdict.REVIEW
    return CheckVerdict.ALLOW


__all__ = [
    "CheckVerdict",
    "ReceiptError",
    "verdict_from_checks",
    "verdict_from_tests",
]
