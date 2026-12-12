"""Deterministic unit tests for pennylane.pauli.conversion."""

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp
from pennylane.pauli.conversion import (
    I,
    X,
    Y,
    Z,
    PauliSentence,
    PauliWord,
    _check_hermitian_sparse,
    _generalized_pauli_decompose,
    _generalized_pauli_decompose_sparse,
    _pauli_sentence,
    _validate_and_normalize_decomposition_inputs,
    _validate_sparse_matrix_shape,
    is_pauli_sentence,
    pauli_decompose,
    pauli_sentence,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _reconstruct(coeffs, obs, wire_order):
    """Rebuild the dense matrix from a decomposition result."""
    dim = 2 ** len(wire_order)
    total = np.zeros((dim, dim), dtype=complex)
    for c, o in zip(coeffs, obs):
        total = total + complex(c) * np.asarray(qp.matrix(o, wire_order=wire_order))
    return total


def _ps_from_pairs(coeffs, pairs, wire_order):
    return PauliSentence(
        {
            PauliWord({w: o for o, w in term}): c
            for c, term in zip(coeffs, pairs)
        }
    )


# ---------------------------------------------------------------------------
# _validate_and_normalize_decomposition_inputs
# ---------------------------------------------------------------------------
def test_validate_normalize_default_wire_order():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]


def test_validate_normalize_custom_wire_order():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=["a", "b", "c"])
    assert n == 3
    assert list(wires) == ["a", "b", "c"]


def test_validate_normalize_single_qubit():
    n, wires = _validate_and_normalize_decomposition_inputs((2, 2))
    assert n == 1
    assert list(wires) == [0]


def test_validate_normalize_non_square_raises():
    with pytest.raises(ValueError, match="should be square"):
        _validate_and_normalize_decomposition_inputs((2, 3))


def test_validate_normalize_non_power_of_two_raises():
    with pytest.raises(ValueError, match="power of 2"):
        _validate_and_normalize_decomposition_inputs((3, 3))


def test_validate_normalize_wire_mismatch_raises():
    with pytest.raises(ValueError, match="not compatible"):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])


def test_validate_normalize_empty_sparse_raises():
    with pytest.raises(ValueError, match="empty matrix"):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)


# ---------------------------------------------------------------------------
# _validate_sparse_matrix_shape
# ---------------------------------------------------------------------------
def test_validate_sparse_shape_ok():
    assert _validate_sparse_matrix_shape((4, 4)) is None
    assert _validate_sparse_matrix_shape((1, 1)) is None


def test_validate_sparse_shape_empty_raises():
    with pytest.raises(ValueError, match="empty matrix"):
        _validate_sparse_matrix_shape((0, 0))


def test_validate_sparse_shape_non_square_raises():
    with pytest.raises(ValueError, match="should be square"):
        _validate_sparse_matrix_shape((2, 4))


def test_validate_sparse_shape_non_power_of_two_raises():
    with pytest.raises(ValueError, match="power of 2"):
        _validate_sparse_matrix_shape((6, 6))


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose (dense)
# ---------------------------------------------------------------------------
def test_dense_decompose_z_matrix():
    coeffs, obs = _generalized_pauli_decompose(np.array([[1.0, 0.0], [0.0, -1.0]]))
    assert len(obs) == 1
    assert np.allclose(coeffs, [1.0])
    assert pauli_sentence(obs[0]) == PauliSentence({PauliWord({0: Z}): 1.0})


def test_dense_decompose_x_matrix():
    coeffs, obs = _generalized_pauli_decompose(np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert np.allclose(coeffs, [1.0])
    assert pauli_sentence(obs[0]) == PauliSentence({PauliWord({0: X}): 1.0})


def test_dense_decompose_y_matrix():
    coeffs, obs = _generalized_pauli_decompose(np.array([[0.0, -1.0j], [1.0j, 0.0]]))
    assert np.allclose(coeffs, [1.0])
    assert pauli_sentence(obs[0]) == PauliSentence({PauliWord({0: Y}): 1.0})


def test_dense_decompose_identity_matrix():
    coeffs, obs = _generalized_pauli_decompose(np.eye(2))
    assert np.allclose(coeffs, [1.0])
    assert pauli_sentence(obs[0]) == PauliSentence({PauliWord({}): 1.0})


def test_dense_decompose_hide_identity_filters_identity_factor():
    mat = qp.matrix(qp.Z(0) @ qp.I(1) + 0.5 * qp.I(0) @ qp.X(1))
    coeffs, obs = _generalized_pauli_decompose(mat, hide_identity=True)
    ps = PauliSentence()
    for c, o in zip(coeffs, obs):
        ps += c * pauli_sentence(o)
    assert PauliSentence({PauliWord({0: Z}): 1.0, PauliWord({1: X}): 0.5}) == ps


def test_dense_decompose_custom_wire_order():
    mat = qp.matrix(qp.Z(0) @ qp.X(1))
    coeffs, obs = _generalized_pauli_decompose(mat, wire_order=["a", "b"])
    assert np.allclose(coeffs, [1.0])
    assert pauli_sentence(obs[0]) == PauliSentence({PauliWord({"a": Z, "b": X}): 1.0})


def test_dense_decompose_pauli_true_returns_pairs():
    coeffs, obs = _generalized_pauli_decompose(np.array([[1.0, 0.0], [0.0, -1.0]]), pauli=True)
    assert obs == [[("Z", 0)]]
    assert isinstance(obs[0][0], tuple)


def test_dense_decompose_pauli_true_multi_qubit():
    mat = qp.matrix(qp.Z(0) @ qp.X(1))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert obs == [[("Z", 0), ("X", 1)]]
    assert np.allclose(coeffs, [1.0])


def test_dense_decompose_padding_rectangular_matches_docstring():
    mat = np.array([[-2.0, -2.0 + 1.0j]])
    coeffs, obs = _generalized_pauli_decompose(mat, padding=True)
    assert np.allclose(coeffs, [-1.0 + 0.0j, -1.0 + 0.5j, -0.5 - 1.0j, -1.0 + 0.0j])
    assert len(obs) == 4


def test_dense_decompose_non_square_without_padding_raises():
    with pytest.raises(ValueError, match="should be square"):
        _generalized_pauli_decompose(np.zeros((2, 3)))


def test_dense_decompose_non_power_of_two_without_padding_raises():
    with pytest.raises(ValueError, match="power of 2"):
        _generalized_pauli_decompose(np.eye(3))


def test_dense_decompose_wire_mismatch_raises():
    with pytest.raises(ValueError, match="not compatible"):
        _generalized_pauli_decompose(np.eye(4), wire_order=[0])


def test_dense_decompose_reconstruction_random_hermitian():
    rng = np.random.default_rng(1234)
    m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = m + m.conj().T
    coeffs, obs = _generalized_pauli_decompose(h)
    assert np.allclose(_reconstruct(coeffs, obs, [0, 1]), h, atol=1e-8)
    assert np.iscomplexobj(coeffs)


def test_dense_decompose_skips_zero_coefficients():
    # Pure Z(0) has only one non-zero Pauli coefficient.
    coeffs, obs = _generalized_pauli_decompose(np.diag([1.0, -1.0]))
    assert len(coeffs) == len(obs) == 1


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose_sparse
# ---------------------------------------------------------------------------
def test_sparse_decompose_docstring_example():
    sparse_matrix = sps.csr_matrix(
        [[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]]
    )
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_matrix, wire_order=[0, 1])
    assert np.allclose(coeffs, [1.0, 0.5])
    assert pauli_sentence(terms[0]) == PauliSentence({PauliWord({0: Z, 1: Z}): 1.0})
    assert pauli_sentence(terms[1]) == PauliSentence({PauliWord({0: X}): 1.0})


def test_sparse_decompose_single_z():
    coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(np.diag([1.0, -1.0])))
    assert np.allclose(coeffs, [1.0])
    assert pauli_sentence(terms[0]) == PauliSentence({PauliWord({0: Z}): 1.0})


def test_sparse_decompose_pauli_true_pairs():
    coeffs, terms = _generalized_pauli_decompose_sparse(
        sps.csr_matrix(np.diag([1.0, -1.0])), pauli=True
    )
    assert terms == [[("Z", 0)]]


def test_sparse_decompose_matches_dense():
    rng = np.random.default_rng(7)
    m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = m + m.conj().T
    sc, so = _generalized_pauli_decompose_sparse(sps.csr_matrix(h))
    dc, do = _generalized_pauli_decompose(h)
    assert np.allclose(_reconstruct(sc, so, [0, 1]), h, atol=1e-8)
    assert np.allclose(_reconstruct(dc, do, [0, 1]), h, atol=1e-8)


def test_sparse_decompose_padding_rectangular():
    mat = sps.coo_matrix(np.array([[-2.0, -2.0 + 1.0j]]))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    ps = PauliSentence()
    for c, o in zip(coeffs, terms):
        ps += c * pauli_sentence(o)
    assert ps == PauliSentence(
        {
            PauliWord({}): -1.0,
            PauliWord({0: Z}): -1.0,
            PauliWord({0: X}): -1.0 + 0.5j,
            PauliWord({0: Y}): -0.5 - 1.0j,
        }
    )


def test_sparse_decompose_zero_matrix_returns_empty():
    coeffs, terms = _generalized_pauli_decompose_sparse(sps.coo_matrix((4, 4)))
    assert len(coeffs) == 0
    assert terms == []


def test_sparse_decompose_sums_duplicate_entries():
    data = np.array([1.0, 1.0])
    rows = np.array([0, 0])
    cols = np.array([0, 0])
    mat = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat)
    ps = PauliSentence()
    for c, o in zip(coeffs, terms):
        ps += c * pauli_sentence(o)
    assert ps == PauliSentence({PauliWord({}): 1.0, PauliWord({0: Z}): 1.0})


def test_sparse_decompose_hide_identity():
    mat = sps.csr_matrix(qp.matrix(qp.Z(0) @ qp.I(1) + 0.5 * qp.I(0) @ qp.X(1)))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, hide_identity=True)
    ps = PauliSentence()
    for c, o in zip(coeffs, terms):
        ps += c * pauli_sentence(o)
    assert ps == PauliSentence({PauliWord({0: Z}): 1.0, PauliWord({1: X}): 0.5})


def test_sparse_decompose_custom_wires():
    mat = sps.csr_matrix(qp.matrix(qp.Z(0) @ qp.X(1)))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, wire_order=["a", "b"])
    assert pauli_sentence(terms[0]) == PauliSentence({PauliWord({"a": Z, "b": X}): 1.0})


def test_sparse_decompose_empty_raises():
    with pytest.raises(ValueError, match="empty matrix"):
        _generalized_pauli_decompose_sparse(sps.coo_matrix((0, 0)))


def test_sparse_decompose_non_square_raises():
    with pytest.raises(ValueError, match="should be square"):
        _generalized_pauli_decompose_sparse(sps.coo_matrix(np.zeros((2, 4))))


def test_sparse_decompose_non_power_of_two_raises():
    with pytest.raises(ValueError, match="power of 2"):
        _generalized_pauli_decompose_sparse(sps.coo_matrix(np.eye(3)))


# ---------------------------------------------------------------------------
# _check_hermitian_sparse
# ---------------------------------------------------------------------------
def test_check_hermitian_sparse_accepts_hermitian():
    h = sps.csr_matrix([[1.0, 1.0j], [-1.0j, 2.0]])
    assert _check_hermitian_sparse(h) is None


def test_check_hermitian_sparse_rejects_non_hermitian():
    h = sps.csr_matrix([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="not Hermitian"):
        _check_hermitian_sparse(h)


# ---------------------------------------------------------------------------
# pauli_decompose
# ---------------------------------------------------------------------------
def test_pauli_decompose_dense_returns_hamiltonian():
    h = np.diag([1.0, -1.0])
    op = pauli_decompose(h)
    assert isinstance(op, qp.ops.LinearCombination)
    assert np.allclose(qp.matrix(op), h)


def test_pauli_decompose_pauli_true_returns_sentence():
    h = np.diag([1.0, -1.0])
    ps = pauli_decompose(h, pauli=True)
    assert isinstance(ps, PauliSentence)
    assert np.allclose(ps[PauliWord({0: Z})], 1.0)


def test_pauli_decompose_hide_identity():
    # A pure global identity term is preserved; identity factors in mixed words are stripped.
    h = qp.matrix(qp.Z(0) @ qp.I(1) + 0.5 * qp.I(0) @ qp.I(1))
    ps = pauli_decompose(h, pauli=True, hide_identity=True)
    assert ps == PauliSentence({PauliWord({0: Z}): 1.0, PauliWord({}): 0.5})


def test_dense_decompose_hide_identity_pauli_true():
    h = qp.matrix(qp.Z(0) @ qp.I(1))
    coeffs, obs = _generalized_pauli_decompose(h, hide_identity=True, pauli=True)
    assert obs == [[("Z", 0)]]
    assert np.allclose(coeffs, [1.0])


def test_pauli_decompose_custom_wire_order():
    h = np.diag([1.0, -1.0])
    ps = pauli_decompose(h, pauli=True, wire_order=["q"])
    assert PauliWord({"q": Z}) in ps
    assert np.allclose(ps[PauliWord({"q": Z})], 1.0)


def test_pauli_decompose_non_hermitian_raises():
    h = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="not Hermitian"):
        pauli_decompose(h)


def test_pauli_decompose_check_hermitian_false_allows_non_hermitian():
    h = np.array([[0.0, 1.0], [0.0, 0.0]])
    op = pauli_decompose(h, check_hermitian=False)
    assert np.allclose(qp.matrix(op), h)


def test_pauli_decompose_bad_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        pauli_decompose(np.eye(3))


def test_pauli_decompose_sparse_matches_dense():
    m = np.array([[1.0, 2.0 - 1.0j], [2.0 + 1.0j, -1.0]])
    dense = pauli_decompose(m)
    sparse = pauli_decompose(sps.csr_matrix(m))
    assert np.allclose(qp.matrix(dense), qp.matrix(sparse))


def test_pauli_decompose_sparse_pauli_true():
    m = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    ps = pauli_decompose(m, pauli=True)
    assert ps == PauliSentence({PauliWord({0: Z, 1: Z}): 1.0})


def test_pauli_decompose_sparse_non_hermitian_raises():
    h = sps.csr_matrix([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="not Hermitian"):
        pauli_decompose(h)


def test_pauli_decompose_sparse_empty_raises():
    with pytest.raises(ValueError, match="empty matrix"):
        pauli_decompose(sps.coo_matrix((0, 0)))


def test_pauli_decompose_reconstruction_random():
    rng = np.random.default_rng(99)
    m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = m + m.conj().T
    op = pauli_decompose(h)
    assert np.allclose(qp.matrix(op), h, atol=1e-8)


# ---------------------------------------------------------------------------
# pauli_sentence / _pauli_sentence
# ---------------------------------------------------------------------------
def test_pauli_sentence_from_pauli_word():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})


def test_pauli_sentence_passthrough():
    ps = PauliSentence({PauliWord({0: X}): 0.5})
    assert pauli_sentence(ps) is ps


def test_pauli_sentence_from_pauli_ops():
    assert pauli_sentence(qp.X(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert pauli_sentence(qp.Y(1)) == PauliSentence({PauliWord({1: Y}): 1.0})
    assert pauli_sentence(qp.Z(2)) == PauliSentence({PauliWord({2: Z}): 1.0})
    assert pauli_sentence(qp.I(0)) == PauliSentence({PauliWord({}): 1.0})


def test_pauli_sentence_from_hamiltonian():
    h = qp.Hamiltonian([0.5, 1.5], [qp.X(0), qp.Z(1)])
    ps = pauli_sentence(h)
    assert ps == PauliSentence({PauliWord({0: X}): 0.5, PauliWord({1: Z}): 1.5})


def test_private_pauli_sentence_prod():
    ps = _pauli_sentence(qp.X(0) @ qp.Y(1))
    assert ps == PauliSentence({PauliWord({0: X, 1: Y}): 1.0})


def test_private_pauli_sentence_sprod():
    ps = _pauli_sentence(2.0 * qp.X(0))
    assert ps == PauliSentence({PauliWord({0: X}): 2.0})


def test_private_pauli_sentence_sum():
    ps = _pauli_sentence(qp.X(0) + qp.Z(1))
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})


def test_private_pauli_sentence_linear_combination():
    h = qp.Hamiltonian([0.25, -0.75], [qp.Y(0), qp.I(0)])
    ps = _pauli_sentence(h)
    assert ps == PauliSentence({PauliWord({0: Y}): 0.25, PauliWord({}): -0.75})


def test_private_pauli_sentence_invalid_default_dispatch():
    with pytest.raises(ValueError, match="linear combination of Pauli operators"):
        _pauli_sentence(qp.RX(0.1, wires=0))


def test_pauli_sentence_invalid_linear_combination():
    h = qp.Hamiltonian([1.0], [qp.RX(0.1, wires=0)])
    with pytest.raises(ValueError, match="linear combination of Pauli operators"):
        _pauli_sentence(h)


def test_pauli_sentence_invalid_operator():
    with pytest.raises(ValueError):
        pauli_sentence(qp.RX(0.1, wires=0))


# ---------------------------------------------------------------------------
# is_pauli_sentence
# ---------------------------------------------------------------------------
def test_is_pauli_sentence_true_cases():
    assert is_pauli_sentence(qp.X(0)) is True
    assert is_pauli_sentence(qp.X(0) @ qp.Z(1)) is True
    assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0})) is True
    assert is_pauli_sentence(qp.Hamiltonian([1.0], [qp.X(0)])) is True


def test_is_pauli_sentence_false_cases():
    assert is_pauli_sentence(qp.RX(0.1, wires=0)) is False
    assert is_pauli_sentence(qp.Hadamard(0)) is False


# ---------------------------------------------------------------------------
# additional edge cases and invariants
# ---------------------------------------------------------------------------
def test_dense_decompose_from_list_input():
    coeffs, obs = _generalized_pauli_decompose([[1, 0], [0, -1]])
    assert np.allclose(coeffs, [1.0])
    assert pauli_sentence(obs[0]) == PauliSentence({PauliWord({0: Z}): 1.0})


def test_dense_decompose_hide_identity_operator_wires():
    h = qp.matrix(qp.Z(0) @ qp.I(1))
    coeffs, obs = _generalized_pauli_decompose(h, hide_identity=True)
    assert np.allclose(coeffs, [1.0])
    assert list(obs[0].wires) == [0]


def test_dense_decompose_padding_square_non_power_of_two():
    mat = np.arange(9, dtype=float).reshape(3, 3)
    coeffs, obs = _generalized_pauli_decompose(mat, padding=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = mat
    assert np.allclose(_reconstruct(coeffs, obs, [0, 1]), padded)


def test_sparse_decompose_padding_square_non_power_of_two():
    mat = sps.coo_matrix(np.arange(9, dtype=float).reshape(3, 3))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = np.arange(9, dtype=float).reshape(3, 3)
    assert np.allclose(_reconstruct(coeffs, terms, [0, 1]), padded)


def test_sparse_decompose_padding_one_by_one():
    # A 1x1 matrix corresponds to zero qubits, so the single Pauli word is empty.
    coeffs, terms = _generalized_pauli_decompose_sparse(
        sps.coo_matrix([[3.0]]), padding=True, pauli=True
    )
    assert np.allclose(coeffs, [3.0])
    assert terms == [[]]


def test_sparse_decompose_one_by_one_operator_path_raises():
    # The operator path cannot build a tensor product from an empty Pauli word.
    with pytest.raises(TypeError):
        _generalized_pauli_decompose_sparse(sps.coo_matrix([[3.0]]), padding=True)


def test_sparse_decompose_padding_empty_returns_empty():
    coeffs, terms = _generalized_pauli_decompose_sparse(sps.coo_matrix((0, 0)), padding=True)
    assert len(coeffs) == 0
    assert terms == []


def test_check_hermitian_sparse_within_tolerance():
    h = sps.csr_matrix([[1.0, 1.0j], [-1.0j + 1e-12, 2.0]])
    assert _check_hermitian_sparse(h) is None


def test_pauli_decompose_sparse_check_hermitian_false():
    h = sps.csr_matrix([[0.0, 1.0], [0.0, 0.0]])
    op = pauli_decompose(h, check_hermitian=False)
    assert np.allclose(qp.matrix(op), h.toarray())


def test_pauli_decompose_sparse_non_power_of_two_raises():
    with pytest.raises(ValueError, match="power of 2"):
        pauli_decompose(sps.coo_matrix(np.eye(3)))


def test_pauli_decompose_three_qubit_reconstruction():
    rng = np.random.default_rng(2024)
    m = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    h = m + m.conj().T
    op = pauli_decompose(h)
    assert np.allclose(qp.matrix(op), h, atol=1e-7)
    ps = pauli_decompose(h, pauli=True)
    assert all(isinstance(w, PauliWord) for w in ps)


def test_pauli_decompose_check_hermitian_false_keeps_complex():
    h = np.array([[0.0, 1.0j], [0.0, 0.0]])
    op = pauli_decompose(h, check_hermitian=False)
    assert np.allclose(qp.matrix(op), h)


def test_pauli_sentence_complex_sprod_and_identity():
    ps = _pauli_sentence((1.0 + 2.0j) * qp.Z(1))
    assert ps == PauliSentence({PauliWord({1: Z}): 1.0 + 2.0j})
    assert _pauli_sentence(qp.I(3)) == PauliSentence({PauliWord({}): 1.0})


def test_private_pauli_sentence_sum_with_sprod():
    ps = _pauli_sentence(0.5 * qp.X(0) + qp.Y(1))
    assert ps == PauliSentence({PauliWord({0: X}): 0.5, PauliWord({1: Y}): 1.0})


def test_dense_decompose_three_qubit_matches_sparse():
    rng = np.random.default_rng(55)
    m = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    h = m + m.conj().T
    dc, do = _generalized_pauli_decompose(h)
    sc, so = _generalized_pauli_decompose_sparse(sps.csr_matrix(h))
    assert np.allclose(_reconstruct(dc, do, [0, 1, 2]), h, atol=1e-7)
    assert np.allclose(_reconstruct(sc, so, [0, 1, 2]), h, atol=1e-7)
