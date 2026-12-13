"""Property-based tests for v3 BinaryHDV mathematical invariants using Hypothesis."""

from hypothesis import given, settings
from hypothesis import strategies as st

from mnemocore.hybrid.retrieval import BinaryHDV

_UINT256 = st.integers(min_value=0, max_value=(1 << BinaryHDV.bits) - 1)


@given(text=st.text())
@settings(max_examples=200)
def test_encode_produces_fixed_width_unsigned_vector(text: str) -> None:
    vec = BinaryHDV.encode(text)
    assert isinstance(vec, int)
    assert 0 <= vec < (1 << BinaryHDV.bits)
    assert vec == BinaryHDV.encode(text)


@given(left=_UINT256, right=_UINT256)
@settings(max_examples=300)
def test_vector_similarity_bounds_and_symmetry(left: int, right: int) -> None:
    sim_lr = BinaryHDV.similarity_from_vectors(left, right)
    sim_rl = BinaryHDV.similarity_from_vectors(right, left)
    assert 0.0 <= sim_lr <= 1.0
    assert sim_lr == sim_rl


@given(vec=_UINT256)
@settings(max_examples=200)
def test_vector_similarity_identity_and_complement(vec: int) -> None:
    all_ones = (1 << BinaryHDV.bits) - 1
    assert BinaryHDV.similarity_from_vectors(vec, vec) == 1.0
    assert BinaryHDV.similarity_from_vectors(vec, vec ^ all_ones) == 0.0


@given(left=st.text(), right=st.text())
@settings(max_examples=200)
def test_text_similarity_matches_vector_similarity(left: str, right: str) -> None:
    assert BinaryHDV.similarity(left, left) == 1.0
    assert BinaryHDV.similarity(left, right) == BinaryHDV.similarity(right, left)
    assert BinaryHDV.similarity(left, right) == BinaryHDV.similarity_from_vectors(
        BinaryHDV.encode(left), BinaryHDV.encode(right)
    )
