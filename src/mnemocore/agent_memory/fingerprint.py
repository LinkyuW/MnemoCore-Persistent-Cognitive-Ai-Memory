"""Small deterministic locality-sensitive text fingerprint for AgentMemory reranking."""

from __future__ import annotations

import functools
import hashlib
import re

from .errors import ValidationError

_FINGERPRINT_BYTES = 2048
_FINGERPRINT_BITS = _FINGERPRINT_BYTES * 8
_ALL_ONES = (1 << _FINGERPRINT_BITS) - 1
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MAX_WORD_FEATURES = 256
_MAX_CHAR_NGRAM_FEATURES = 512


@functools.lru_cache(maxsize=4096)
def _feature_bits(feature: str) -> int:
    digest = hashlib.shake_256(feature.encode("utf-8")).digest(_FINGERPRINT_BYTES)
    return int.from_bytes(digest, "big")


def _extract_weighted_features(text: str) -> tuple[str, list[tuple[str, int]]]:
    normalized = " ".join(text.casefold().split())
    if not normalized:
        return "", []
    words = list(dict.fromkeys(_WORD_RE.findall(normalized)))[:_MAX_WORD_FEATURES]
    features: list[tuple[str, int]] = [(f"w:{word}", 2) for word in words]
    if len(normalized) >= 3:
        ngrams = list(
            dict.fromkeys(normalized[i : i + 3] for i in range(len(normalized) - 2))
        )[:_MAX_CHAR_NGRAM_FEATURES]
        features.extend((f"g:{ngram}", 1) for ngram in ngrams)
    return normalized, features


def _add_bits_to_planes(planes: list[int], bits: int, weight: int) -> None:
    """Bit-sliced carry-save addition of ``bits * weight`` into binary counter planes."""
    bit_offset = 0
    remaining = weight
    while remaining:
        if remaining & 1:
            carry = bits
            idx = bit_offset
            while carry:
                while len(planes) <= idx:
                    planes.append(0)
                p = planes[idx]
                planes[idx] = p ^ carry
                carry = p & carry
                idx += 1
        remaining >>= 1
        bit_offset += 1


def _simhash_bits(text: str) -> int:
    try:
        raw_bytes = text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValidationError(
            "fingerprint_similarity rejects lone UTF-16 surrogates"
        ) from error

    normalized, features = _extract_weighted_features(text)
    if not features:
        return int.from_bytes(
            hashlib.shake_256(raw_bytes).digest(_FINGERPRINT_BYTES), "big"
        )

    planes: list[int] = []
    total_weight = 0
    for feature, weight in features:
        _add_bits_to_planes(planes, _feature_bits(feature), weight)
        total_weight += weight

    # Exact bit-parallel majority vote: count[i] > total_weight / 2.
    # For even total_weight, break exact ties (count == total_weight // 2)
    # with an independent deterministic digest of the normalized text so
    # identical strings always match 1.0 and unrelated pairs stay unbiased at 0.5.
    half = total_weight // 2
    greater = 0
    equal = _ALL_ONES
    for bit_pos in range(len(planes) - 1, -1, -1):
        plane = planes[bit_pos]
        if (half >> bit_pos) & 1:
            equal &= plane
        else:
            greater |= equal & plane
            equal &= ~plane & _ALL_ONES

    if total_weight & 1:
        return greater
    tie_bits = int.from_bytes(
        hashlib.shake_256(f"tie:{normalized}".encode("utf-8")).digest(
            _FINGERPRINT_BYTES
        ),
        "big",
    )
    return greater | (equal & tie_bits)


def fingerprint_similarity(left: str, right: str) -> float:
    """Return normalized bit similarity for deterministic local SimHash fingerprints."""
    if not isinstance(left, str) or not isinstance(right, str):
        raise ValidationError("fingerprint_similarity expects string inputs")
    left_bits = _simhash_bits(left)
    right_bits = _simhash_bits(right)
    distance = (left_bits ^ right_bits).bit_count()
    return 1.0 - distance / _FINGERPRINT_BITS
