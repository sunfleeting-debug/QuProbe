"""Comprehensive deterministic pytest suite for ``pennylane.pauli.conversion``.

All symbols under test are imported from the real installed package
``pennylane.pauli.conversion`` (never from ``target_source_readonly``).
"""

from functools import reduce
from operator import matmul

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli.conversion import (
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
from pennylane.pauli.pauli_arithmetic import I, PauliSentence, PauliWord, X, Y, Z, op_map

# ---------------------------------------------------------------------------
# Helpers / shared data
# ---------------------------------------------------------------------------

# Hermitian 2-qubit matrix used throughout the docstrings.
HERMITIAN_A = np.array(
    [
        [-2, -2 + 1j, -2, -2],
        [-2 - 1j, 0, 0, -1],
        [-2, 0, -2, -1],
        [-2, -1, -1, 0],
    ]
)

# Expected decomposition of ``HERMITIAN_A`` (from the module docstring).
EXPECTED_A_TERMS = {
    (("I", 0), ("I", 1)): -1.0,
    (("I", 0), ("X", 1)): -1.5,
    (("I", 0), ("Y", 1)): -0.5,
    (("I", 0), ("Z", 1)): -1.0,
    (("X", 0), ("I", 1)): -1.5,
    (("X", 0), ("X", 1)): -1.0,
    (("X", 0), ("Z", 1)): -0.5,
    (("Y", 0), ("Y", 1)): 1.0,
    (("Z", 0), ("X", 1)): -0.5,
    (("Z", 0), ("Y", 1)): -0.5,
}


def _term_to_operator(term):
    """Build a PennyLane operator from a list of ``(pauli_char, wire)`` pairs."""
    if not term:
        return Identity(0)
    return reduce(matmul, [op_map[ch](w) for ch, w in term])


def _dense_from_pauli_terms(coeffs, terms, wire_order):
    """Reconstruct a matrix from ``pauli=True`` decomposition output."""
    dim = 2 ** len(wire_order)
    total = np.zeros((dim, dim), dtype=complex)
    for coeff, term in zip(coeffs, terms):
        total += complex(coeff) * qp.matrix(_term_to_operator(term), wire_order=list(wire_order))
    return total


def _dense_from_operators(coeffs, operators, wire_order):
    """Reconstruct a matrix from operator-valued decomposition output."""
    dim = 2 ** len(wire_order)
    total = np.zeros((dim, dim), dtype=complex)
    for coeff, op in zip(coeffs, operators):
        total += complex(coeff) * qp.matrix(op, wire_order=list(wire_order))
    return total


def _random_hermitian(n_qubits, seed):
    rng = np.random.default_rng(seed)
    dim = 2**n_qubits
    m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return m + m.conj().T


# ---------------------------------------------------------------------------
# _validate_and_normalize_decomposition_inputs
# ---------------------------------------------------------------------------


class TestValidateAndNormalizeDecompositionInputs:
    def test_default_wire_order_is_range(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
        assert num_qubits == 2
        assert list(wire_order) == [0, 1]

    def test_single_qubit(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
        assert num_qubits == 1
        assert list(wire_order) == [0]

    def test_one_by_one_gives_zero_qubits(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((1, 1))
        assert num_qubits == 0
        assert list(wire_order) == []

    def test_eight_by_eight(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
        assert num_qubits == 3
        assert list(wire_order) == [0, 1, 2]

    def test_custom_wire_order_preserved(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(
            (4, 4), wire_order=["a", "b"]
        )
        assert num_qubits == 2
        assert wire_order == ["a", "b"]

    def test_custom_wire_order_tuple_preserved(self):
        _, wire_order = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=(1, 2, 3))
        assert tuple(wire_order) == (1, 2, 3)

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="number of wires 1 is not compatible"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])

    def test_wire_order_too_long_raises(self):
        with pytest.raises(ValueError, match="not compatible with the number of qubits 2"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

    def test_not_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _validate_and_normalize_decomposition_inputs((2, 4))

    def test_not_square_message_mentions_padding(self):
        with pytest.raises(ValueError, match="padding=True"):
            _validate_and_normalize_decomposition_inputs((3, 5))

    @pytest.mark.parametrize("dim", [3, 5, 6, 7, 9, 12])
    def test_not_power_of_two_raises(self, dim):
        with pytest.raises(ValueError, match="should be a power of 2"):
            _validate_and_normalize_decomposition_inputs((dim, dim))

    def test_sparse_empty_raises(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_sparse_valid(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(
            (16, 16), is_sparse=True
        )
        assert num_qubits == 4
        assert list(wire_order) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose (dense)
# ---------------------------------------------------------------------------


class TestGeneralizedPauliDecompose:
    def test_returns_coeffs_and_operators(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A)
        assert isinstance(coeffs, np.ndarray)
        assert len(coeffs) == len(obs) == len(EXPECTED_A_TERMS)
        assert all(isinstance(o, qp.operation.Operator) for o in obs)

    def test_coefficients_match_docstring(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A, pauli=True)
        result = {tuple(term): complex(c) for c, term in zip(coeffs, obs)}
        assert set(result) == set(EXPECTED_A_TERMS)
        for term, expected in EXPECTED_A_TERMS.items():
            assert result[term] == pytest.approx(expected, abs=1e-12)

    def test_coefficients_satisfy_trace_formula(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A, pauli=True)
        for coeff, term in zip(coeffs, obs):
            op = _term_to_operator(term)
            expected = np.trace(qp.matrix(op).conj().T @ HERMITIAN_A) / 4
            assert complex(coeff) == pytest.approx(expected, abs=1e-10)

    def test_reconstruction_with_operators(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A)
        assert np.allclose(_dense_from_operators(coeffs, obs, [0, 1]), HERMITIAN_A)

    def test_reconstruction_with_pauli_terms(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A, pauli=True)
        assert np.allclose(_dense_from_pauli_terms(coeffs, obs, [0, 1]), HERMITIAN_A)

    def test_pauli_true_returns_wire_char_pairs(self):
        _, obs = _generalized_pauli_decompose(HERMITIAN_A, pauli=True)
        assert all(isinstance(t, list) for t in obs)
        for term in obs:
            for char, wire in term:
                assert char in "IXYZ"
                assert wire in (0, 1)

    @pytest.mark.parametrize("n_qubits,seed", [(1, 1), (2, 2), (3, 3)])
    def test_random_hermitian_reconstruction(self, n_qubits, seed):
        h = _random_hermitian(n_qubits, seed)
        coeffs, obs = _generalized_pauli_decompose(h)
        assert np.allclose(_dense_from_operators(coeffs, obs, range(n_qubits)), h, atol=1e-8)

    def test_hide_identity_removes_identity_factors(self):
        matrix = np.kron(qp.matrix(PauliX(0)), np.eye(2))
        coeffs, obs = _generalized_pauli_decompose(matrix, hide_identity=True, pauli=True)
        assert len(coeffs) == 1
        assert obs[0] == [("X", 0)]

    def test_hide_identity_keeps_pure_identity_term(self):
        # The all-identity term is preserved even with hide_identity=True.
        _, obs = _generalized_pauli_decompose(HERMITIAN_A, hide_identity=True, pauli=True)
        terms = [tuple(t) for t in obs]
        assert (("I", 0), ("I", 1)) in terms

    def test_wire_order_uses_custom_labels(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A, wire_order=["a", "b"], pauli=True)
        all_wires = {w for term in obs for _, w in term}
        assert all_wires == {"a", "b"}
        assert np.allclose(_dense_from_pauli_terms(coeffs, obs, ["a", "b"]), HERMITIAN_A)

    def test_custom_integer_wire_order(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A, wire_order=[4, 7])
        assert np.allclose(_dense_from_operators(coeffs, obs, [4, 7]), HERMITIAN_A)

    def test_padding_rectangular(self):
        matrix = np.array([[-2, -2 + 1j]])
        coeffs, obs = _generalized_pauli_decompose(matrix, padding=True, pauli=True)
        assert np.allclose(coeffs, [-1 + 0j, -1 + 0.5j, -0.5 - 1j, -1 + 0j])
        assert obs == [[("I", 0)], [("X", 0)], [("Y", 0)], [("Z", 0)]]

    def test_padding_non_power_of_two_square(self):
        matrix = np.eye(3)
        coeffs, obs = _generalized_pauli_decompose(matrix, padding=True)
        padded = np.zeros((4, 4))
        padded[:3, :3] = matrix
        assert np.allclose(_dense_from_operators(coeffs, obs, [0, 1]), padded)

    def test_padding_no_op_for_valid_shape(self):
        coeffs_padded, obs_padded = _generalized_pauli_decompose(HERMITIAN_A, padding=True)
        coeffs_plain, obs_plain = _generalized_pauli_decompose(HERMITIAN_A)
        assert np.allclose(coeffs_padded, coeffs_plain)
        assert len(obs_padded) == len(obs_plain)

    def test_not_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _generalized_pauli_decompose(np.array([[-2, -2 + 1j]]))

    def test_not_power_of_two_without_padding_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose(np.eye(3))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _generalized_pauli_decompose(HERMITIAN_A, wire_order=[0])

    def test_zero_matrix_raises(self):
        # No Pauli term survives the zero filter, so there is nothing to stack.
        with pytest.raises(ValueError):
            _generalized_pauli_decompose(np.zeros((2, 2)))

    def test_scaled_pauli_matrix(self):
        matrix = 3.0 * np.kron(qp.matrix(PauliZ(0)), qp.matrix(PauliX(1)))
        coeffs, obs = _generalized_pauli_decompose(matrix, pauli=True)
        assert len(coeffs) == 1
        assert complex(coeffs[0]) == pytest.approx(3.0)
        assert obs[0] == [("Z", 0), ("X", 1)]

    def test_accepts_nested_list_input(self):
        coeffs, obs = _generalized_pauli_decompose([[1, 0], [0, -1]], pauli=True)
        assert obs == [[("Z", 0)]]
        assert complex(coeffs[0]) == pytest.approx(1.0)

    def test_hide_identity_reconstruction(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_A, hide_identity=True)
        assert np.allclose(_dense_from_operators(coeffs, obs, [0, 1]), HERMITIAN_A)

    def test_rectangular_padding_reconstruction(self):
        matrix = np.arange(8).reshape(2, 4)
        coeffs, obs = _generalized_pauli_decompose(matrix, padding=True)
        padded = np.zeros((4, 4))
        padded[:2, :4] = matrix
        assert np.allclose(_dense_from_operators(coeffs, obs, [0, 1]), padded)

    def test_one_by_one_matrix_raises(self):
        with pytest.raises(ValueError):
            _generalized_pauli_decompose(np.array([[2.0]]))


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose_sparse
# ---------------------------------------------------------------------------


class TestGeneralizedPauliDecomposeSparse:
    def test_docstring_example(self):
        matrix = sps.csr_matrix(
            [[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]]
        )
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, wire_order=[0, 1])
        assert np.allclose(coeffs, [1.0, 0.5])
        assert [str(t) for t in terms] == ["Z(0) @ Z(1)", "X(0) @ I(1)"]

    def test_returns_operators_by_default(self):
        matrix = sps.csr_matrix(np.eye(4))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix)
        assert isinstance(coeffs, np.ndarray)
        assert all(isinstance(t, qp.operation.Operator) for t in terms)

    def test_pauli_true_returns_pairs(self):
        matrix = sps.csr_matrix(np.eye(4))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, pauli=True)
        assert terms == [[("I", 0), ("I", 1)]]

    def test_identity_single_term(self):
        matrix = sps.csr_matrix(np.eye(4))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert terms == [[("I", 0), ("I", 1)]]

    def test_z0z1(self):
        matrix = sps.csr_matrix(np.kron(qp.matrix(PauliZ(0)), qp.matrix(PauliZ(1))))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, pauli=True)
        assert terms == [[("Z", 0), ("Z", 1)]]
        assert complex(coeffs[0]) == pytest.approx(1.0)

    def test_msb_first_ordering(self):
        # X on wire 0 must be the leftmost character for wire_order=[0, 1].
        matrix = sps.csr_matrix(np.kron(qp.matrix(PauliX(0)), np.eye(2)))
        _, terms = _generalized_pauli_decompose_sparse(matrix, wire_order=[0, 1], pauli=True)
        assert terms == [[("X", 0), ("I", 1)]]

    def test_duplicate_entries_are_summed(self):
        data = np.array([1.0, 1.0])
        row = np.array([0, 0])
        col = np.array([0, 0])
        coo = sps.coo_matrix((data, (row, col)), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(coo, pauli=True)
        assert np.allclose(coeffs, [1.0, 1.0])
        # 2 * |0><0| = I + Z
        assert {tuple(t) for t in terms} == {tuple([("I", 0)]), tuple([("Z", 0)])}

    def test_explicit_zeros_are_eliminated(self):
        data = np.array([0.0, 0.0])
        row = np.array([0, 1])
        col = np.array([0, 1])
        coo = sps.coo_matrix((data, (row, col)), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(coo, pauli=True)
        assert coeffs.shape == (0,)
        assert coeffs.dtype == complex
        assert terms == []

    def test_all_zero_matrix_returns_empty(self):
        matrix = sps.csr_matrix((2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix)
        assert coeffs.shape == (0,)
        assert coeffs.dtype == complex
        assert terms == []

    def test_hide_identity(self):
        matrix = sps.csr_matrix(np.kron(qp.matrix(PauliX(0)), np.eye(2)))
        coeffs, terms = _generalized_pauli_decompose_sparse(
            matrix, hide_identity=True, pauli=True
        )
        assert terms == [[("X", 0)]]
        assert np.allclose(coeffs, [1.0])

    def test_hide_identity_keeps_identity_term(self):
        matrix = sps.csr_matrix(np.eye(4))
        _, terms = _generalized_pauli_decompose_sparse(matrix, hide_identity=True, pauli=True)
        assert terms == [[("I", 0), ("I", 1)]]

    def test_custom_string_wires(self):
        matrix = sps.csr_matrix(np.eye(4))
        coeffs, terms = _generalized_pauli_decompose_sparse(
            matrix, wire_order=["a", "b"], pauli=True
        )
        assert terms == [[("I", "a"), ("I", "b")]]

    def test_custom_string_wires_reconstruction(self):
        matrix = sps.csr_matrix(HERMITIAN_A)
        coeffs, terms = _generalized_pauli_decompose_sparse(
            matrix, wire_order=["a", "b"], pauli=True
        )
        assert np.allclose(_dense_from_pauli_terms(coeffs, terms, ["a", "b"]), HERMITIAN_A)

    def test_padding_rectangular(self):
        matrix = sps.csr_matrix(np.array([[-2, -2 + 1j]]))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, padding=True, pauli=True)
        assert np.allclose(coeffs, [-1 + 0j, -1 + 0j, -1 + 0.5j, -0.5 - 1j])
        assert terms == [[("I", 0)], [("Z", 0)], [("X", 0)], [("Y", 0)]]

    def test_padding_non_power_of_two_square(self):
        matrix = sps.csr_matrix(np.eye(3))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, padding=True)
        padded = np.zeros((4, 4))
        padded[:3, :3] = np.eye(3)
        assert np.allclose(_dense_from_operators(coeffs, terms, [0, 1]), padded)

    def test_padding_empty_matrix(self):
        matrix = sps.csr_matrix((0, 0))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, padding=True)
        assert coeffs.shape == (0,)
        assert terms == []

    def test_padding_no_op_for_valid_shape(self):
        matrix = sps.csr_matrix(HERMITIAN_A)
        c1, t1 = _generalized_pauli_decompose_sparse(matrix, padding=True)
        c2, t2 = _generalized_pauli_decompose_sparse(matrix)
        assert np.allclose(c1, c2)
        assert len(t1) == len(t2)

    def test_empty_without_padding_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0)))

    def test_rectangular_without_padding_raises(self):
        with pytest.raises(ValueError, match="square"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.ones((2, 4))))

    def test_non_power_of_two_without_padding_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(3)))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(4)), wire_order=[0])

    @pytest.mark.parametrize("n_qubits,seed", [(1, 11), (2, 12), (3, 13)])
    def test_random_hermitian_reconstruction(self, n_qubits, seed):
        dense = _random_hermitian(n_qubits, seed)
        matrix = sps.csr_matrix(dense)
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix)
        assert np.allclose(_dense_from_operators(coeffs, terms, range(n_qubits)), dense, atol=1e-8)

    def test_dense_and_sparse_agree(self):
        dense_result = qp.matrix(pauli_decompose(HERMITIAN_A))
        sparse_result = qp.matrix(pauli_decompose(sps.csr_matrix(HERMITIAN_A)))
        assert np.allclose(dense_result, sparse_result)

    def test_accepts_csr_array(self):
        matrix = sps.csr_array(np.eye(4))
        coeffs, terms = _generalized_pauli_decompose_sparse(matrix, pauli=True)
        assert terms == [[("I", 0), ("I", 1)]]
        assert np.allclose(coeffs, [1.0])

    def test_rectangular_padding_reconstruction(self):
        matrix = np.arange(8).reshape(2, 4)
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(matrix), padding=True
        )
        padded = np.zeros((4, 4))
        padded[:2, :4] = matrix
        assert np.allclose(_dense_from_operators(coeffs, terms, [0, 1]), padded)

    def test_hide_identity_with_string_wires(self):
        # 3-qubit operator X(a) with identities on b and c dropped.
        matrix = sps.csr_matrix(np.kron(qp.matrix(PauliX(0)), np.eye(4)))
        coeffs, terms = _generalized_pauli_decompose_sparse(
            matrix, hide_identity=True, wire_order=["a", "b", "c"], pauli=True
        )
        assert terms == [[("X", "a")]]
        assert np.allclose(coeffs, [1.0])

    def test_coefficients_are_complex(self):
        coeffs, _ = _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(2)))
        assert np.iscomplexobj(coeffs)

    def test_one_by_one_matrix_pauli_true(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix([[2.0]]), pauli=True
        )
        assert np.allclose(coeffs, [2.0])
        assert terms == [[]]

    def test_one_by_one_matrix_operator_output_raises(self):
        with pytest.raises(TypeError):
            _generalized_pauli_decompose_sparse(sps.csr_matrix([[2.0]]))


# ---------------------------------------------------------------------------
# _validate_sparse_matrix_shape
# ---------------------------------------------------------------------------


class TestValidateSparseMatrixShape:
    @pytest.mark.parametrize("dim", [1, 2, 4, 8, 16, 32])
    def test_valid_shapes(self, dim):
        assert _validate_sparse_matrix_shape((dim, dim)) is None

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            _validate_sparse_matrix_shape((0, 0))

    def test_rectangular_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _validate_sparse_matrix_shape((2, 4))

    @pytest.mark.parametrize("dim", [3, 5, 6, 7, 9])
    def test_non_power_of_two_raises(self, dim):
        with pytest.raises(ValueError, match="should be a power of 2"):
            _validate_sparse_matrix_shape((dim, dim))

    def test_empty_checked_before_rectangular(self):
        with pytest.raises(ValueError, match="empty"):
            _validate_sparse_matrix_shape((0, 3))


# ---------------------------------------------------------------------------
# _check_hermitian_sparse
# ---------------------------------------------------------------------------


class TestCheckHermitianSparse:
    def test_hermitian_real_passes(self):
        assert _check_hermitian_sparse(sps.csr_matrix([[1, 2], [2, -1]])) is None

    def test_hermitian_complex_passes(self):
        matrix = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
        assert _check_hermitian_sparse(matrix) is None

    def test_hermitian_within_tolerance_passes(self):
        matrix = sps.csr_matrix(np.array([[1, 1e-9], [0, 1]], dtype=complex))
        assert _check_hermitian_sparse(matrix) is None

    def test_non_hermitian_raises(self):
        matrix = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(matrix)

    def test_non_hermitian_reports_max_diff(self):
        matrix = sps.csr_matrix(np.array([[1, 1e-6], [0, 1]], dtype=complex))
        with pytest.raises(ValueError, match="max diff"):
            _check_hermitian_sparse(matrix)

    def test_just_outside_tolerance_raises(self):
        matrix = sps.csr_matrix(np.array([[0, 1e-7], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(matrix)

    def test_csr_array_fallback_path_hermitian(self):
        # csr_array has no ``getH``, exercising the transpose().conjugate() branch.
        matrix = sps.csr_array(np.eye(4))
        assert not hasattr(matrix, "getH")
        assert _check_hermitian_sparse(matrix) is None

    def test_csr_array_fallback_path_non_hermitian(self):
        matrix = sps.csr_array(np.array([[0, 1], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(matrix)


# ---------------------------------------------------------------------------
# pauli_decompose
# ---------------------------------------------------------------------------


class TestPauliDecompose:
    def test_dense_returns_linear_combination(self):
        result = pauli_decompose(HERMITIAN_A)
        assert isinstance(result, LinearCombination)
        assert len(result) == len(EXPECTED_A_TERMS)

    def test_dense_reconstructs_matrix(self):
        assert np.allclose(qp.matrix(pauli_decompose(HERMITIAN_A)), HERMITIAN_A)

    def test_pauli_true_returns_pauli_sentence(self):
        result = pauli_decompose(HERMITIAN_A, pauli=True)
        assert isinstance(result, PauliSentence)

    def test_pauli_sentence_expected_terms(self):
        result = pauli_decompose(HERMITIAN_A, pauli=True)
        expected = PauliSentence(
            {PauliWord({w: ch for ch, w in term}): coeff for term, coeff in EXPECTED_A_TERMS.items()}
        )
        assert result == expected

    def test_coefficients_are_real_for_hermitian(self):
        result = pauli_decompose(HERMITIAN_A, pauli=True)
        for coeff in result.values():
            assert np.isrealobj(coeff) or abs(np.imag(coeff)) < 1e-12

    def test_identity_matrix(self):
        result = pauli_decompose(np.eye(2), pauli=True)
        assert result == PauliSentence({PauliWord({}): 1.0})

    def test_pauli_x_matrix(self):
        result = pauli_decompose(qp.matrix(PauliX(0)), pauli=True)
        assert result == PauliSentence({PauliWord({0: X}): 1.0})

    def test_hide_identity(self):
        matrix = np.kron(qp.matrix(PauliZ(0)), np.eye(2))
        result = pauli_decompose(matrix, hide_identity=True)
        assert np.allclose(qp.matrix(result, wire_order=[0, 1]), matrix)

    def test_wire_order_custom_labels(self):
        result = pauli_decompose(HERMITIAN_A, pauli=True, wire_order=["a", "b"])
        wire_map = {0: "a", 1: "b"}
        expected = PauliSentence(
            {
                PauliWord({wire_map[w]: ch for ch, w in term}): coeff
                for term, coeff in EXPECTED_A_TERMS.items()
            }
        )
        assert result == expected

    def test_custom_integer_wires(self):
        result = pauli_decompose(HERMITIAN_A, wire_order=[3, 5])
        assert np.allclose(qp.matrix(result, wire_order=[3, 5]), HERMITIAN_A)

    def test_sparse_returns_linear_combination(self):
        result = pauli_decompose(sps.csr_matrix(HERMITIAN_A))
        assert isinstance(result, LinearCombination)
        assert np.allclose(qp.matrix(result), HERMITIAN_A)

    def test_sparse_pauli_true(self):
        result = pauli_decompose(sps.csr_matrix(HERMITIAN_A), pauli=True)
        assert isinstance(result, PauliSentence)
        assert result == pauli_decompose(HERMITIAN_A, pauli=True)

    def test_sparse_simple_z0z1(self):
        matrix = sps.csr_matrix(np.kron(qp.matrix(PauliZ(0)), qp.matrix(PauliZ(1))))
        result = pauli_decompose(matrix, pauli=True)
        assert result == PauliSentence({PauliWord({0: Z, 1: Z}): 1.0})

    def test_non_hermitian_dense_raises(self):
        matrix = np.array([[0, 1], [0, 0]])
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(matrix)

    def test_non_hermitian_sparse_raises(self):
        matrix = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(matrix)

    def test_check_hermitian_false_dense(self):
        matrix = np.array([[0, 1], [0, 0]])
        result = pauli_decompose(matrix, check_hermitian=False, pauli=True)
        assert result == PauliSentence({PauliWord({0: X}): 0.5, PauliWord({0: Y}): 0.5j})

    def test_check_hermitian_false_reconstructs(self):
        matrix = np.array([[0, 1], [0, 0]])
        result = pauli_decompose(matrix, check_hermitian=False)
        assert np.allclose(qp.matrix(result), matrix)

    def test_check_hermitian_false_sparse(self):
        matrix = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        result = pauli_decompose(matrix, check_hermitian=False)
        assert np.allclose(qp.matrix(result), matrix.toarray())

    def test_wrong_shape_dense_raises(self):
        with pytest.raises(ValueError, match=r"shape \(2\*\*n, 2\*\*n\)"):
            pauli_decompose(np.eye(3))

    def test_rectangular_sparse_raises(self):
        with pytest.raises(ValueError, match="square"):
            pauli_decompose(sps.csr_matrix(np.ones((2, 4))))

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="empty"):
            pauli_decompose(sps.csr_matrix((0, 0)))

    def test_check_hermitian_false_pads_non_power_of_two(self):
        # Without the Hermitian shape guard, padding handles a 3x3 matrix.
        result = pauli_decompose(np.eye(3), check_hermitian=False)
        padded = np.zeros((4, 4))
        padded[:3, :3] = np.eye(3)
        assert np.allclose(qp.matrix(result), padded)

    @pytest.mark.parametrize("n_qubits,seed", [(1, 21), (2, 22), (3, 23)])
    def test_random_dense_round_trip(self, n_qubits, seed):
        h = _random_hermitian(n_qubits, seed)
        result = pauli_decompose(h)
        assert np.allclose(qp.matrix(result, wire_order=range(n_qubits)), h, atol=1e-8)

    @pytest.mark.parametrize("n_qubits,seed", [(1, 31), (2, 32), (3, 33)])
    def test_random_sparse_round_trip(self, n_qubits, seed):
        h = _random_hermitian(n_qubits, seed)
        result = pauli_decompose(sps.csr_matrix(h))
        assert np.allclose(qp.matrix(result, wire_order=range(n_qubits)), h, atol=1e-8)

    def test_top_level_alias_matches_module_function(self):
        assert qp.pauli_decompose is pauli_decompose


# ---------------------------------------------------------------------------
# pauli_sentence
# ---------------------------------------------------------------------------


class TestPauliSentence:
    def test_pauli_word(self):
        result = pauli_sentence(PauliWord({0: X}))
        assert result == PauliSentence({PauliWord({0: X}): 1.0})

    def test_pauli_word_multiple_wires(self):
        pw = PauliWord({0: X, 1: Z})
        assert pauli_sentence(pw) == PauliSentence({pw: 1.0})

    def test_pauli_sentence_is_returned_unchanged(self):
        ps = PauliSentence({PauliWord({0: X}): 1.0})
        assert pauli_sentence(ps) is ps

    def test_pauli_x(self):
        assert pauli_sentence(PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})

    def test_pauli_y(self):
        assert pauli_sentence(PauliY(2)) == PauliSentence({PauliWord({2: Y}): 1.0})

    def test_pauli_z(self):
        assert pauli_sentence(PauliZ(1)) == PauliSentence({PauliWord({1: Z}): 1.0})

    def test_identity(self):
        assert pauli_sentence(Identity(0)) == PauliSentence({PauliWord({}): 1.0})

    def test_prod(self):
        result = pauli_sentence(PauliX(0) @ PauliZ(1))
        assert result == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})

    def test_prod_of_sparse_ops(self):
        op = (2.0 * PauliX(0)) @ (3.0 * PauliZ(1))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: X, 1: Z}): 6.0})

    def test_sprod(self):
        assert pauli_sentence(SProd(2j, PauliX(0))) == PauliSentence({PauliWord({0: X}): 2j})

    def test_sum(self):
        result = pauli_sentence(PauliX(0) + PauliZ(1))
        assert result == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})

    def test_sum_with_scalar_coefficients(self):
        result = pauli_sentence(2.0 * PauliX(0) + 3.0 * PauliZ(0))
        assert result == PauliSentence({PauliWord({0: X}): 2.0, PauliWord({0: Z}): 3.0})

    def test_hamiltonian(self):
        ham = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliY(1)])
        result = pauli_sentence(ham)
        expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 2.0})
        assert result == expected

    def test_linear_combination(self):
        lc = LinearCombination([1.0, 2.0], [PauliX(0), PauliY(1)])
        assert pauli_sentence(lc) == PauliSentence(
            {PauliWord({0: X}): 1.0, PauliWord({1: Y}): 2.0}
        )

    def test_uses_existing_pauli_rep(self):
        op = PauliX(0) @ PauliZ(1)
        assert pauli_sentence(op) is op.pauli_rep

    def test_identity_sum(self):
        result = pauli_sentence(PauliX(0) + 0.5 * Identity(0))
        assert result == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({}): 0.5})

    def test_unsupported_operation_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.Hadamard(0))

    def test_hermitian_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.Hermitian(np.eye(2), wires=0))

    def test_prod_with_unsupported_factor_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.Hadamard(0) @ PauliX(1))

    def test_sum_with_unsupported_term_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.Hadamard(0) + PauliX(1))

    def test_linear_combination_with_unsupported_op_raises(self):
        lc = LinearCombination([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(lc)

    def test_sprod_with_unsupported_base_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.s_prod(2.0, qp.Hadamard(0)))


# ---------------------------------------------------------------------------
# _pauli_sentence singledispatch
# ---------------------------------------------------------------------------


class TestPrivatePauliSentenceDispatch:
    def test_dispatch_pauli_x(self):
        assert _pauli_sentence(PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})

    def test_dispatch_pauli_y(self):
        assert _pauli_sentence(PauliY(0)) == PauliSentence({PauliWord({0: Y}): 1.0})

    def test_dispatch_pauli_z(self):
        assert _pauli_sentence(PauliZ(0)) == PauliSentence({PauliWord({0: Z}): 1.0})

    def test_dispatch_identity(self):
        assert _pauli_sentence(Identity(0)) == PauliSentence({PauliWord({}): 1.0})

    def test_dispatch_prod(self):
        assert _pauli_sentence(PauliX(0) @ PauliY(1)) == PauliSentence(
            {PauliWord({0: X, 1: Y}): 1.0}
        )

    def test_dispatch_sprod(self):
        assert _pauli_sentence(3.0 * PauliZ(0)) == PauliSentence({PauliWord({0: Z}): 3.0})

    def test_dispatch_sum(self):
        result = _pauli_sentence(PauliX(0) + PauliY(0))
        assert result == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Y}): 1.0})

    def test_dispatch_linear_combination(self):
        lc = LinearCombination([1.0, 2.0], [PauliX(0), PauliZ(0)])
        assert _pauli_sentence(lc) == PauliSentence(
            {PauliWord({0: X}): 1.0, PauliWord({0: Z}): 2.0}
        )

    def test_dispatch_fallback_raises(self):
        with pytest.raises(ValueError, match="Op must be a linear combination"):
            _pauli_sentence(qp.Hadamard(0))


# ---------------------------------------------------------------------------
# is_pauli_sentence
# ---------------------------------------------------------------------------


class TestIsPauliSentence:
    def test_pauli_ops(self):
        assert is_pauli_sentence(PauliX(0))
        assert is_pauli_sentence(PauliY(0))
        assert is_pauli_sentence(PauliZ(0))
        assert is_pauli_sentence(Identity(0))

    def test_prod_and_sprod(self):
        assert is_pauli_sentence(PauliX(0) @ PauliZ(1))
        assert is_pauli_sentence(2.5 * PauliX(0))

    def test_sum_of_paulis(self):
        assert is_pauli_sentence(PauliX(0) + PauliZ(1))

    def test_pauli_sentence_object(self):
        assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0}))

    def test_non_pauli_ops(self):
        assert not is_pauli_sentence(qp.Hadamard(0))
        assert not is_pauli_sentence(qp.RX(0.3, wires=0))
        assert not is_pauli_sentence(qp.Hermitian(np.eye(2), wires=0))

    def test_returns_bool(self):
        assert isinstance(is_pauli_sentence(PauliX(0)), bool)
        assert isinstance(is_pauli_sentence(qp.Hadamard(0)), bool)

    def test_sprod_of_non_pauli(self):
        assert not is_pauli_sentence(2.0 * qp.Hadamard(0))

    def test_prod_of_non_pauli(self):
        assert not is_pauli_sentence(qp.Hadamard(0) @ PauliX(1))


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------


class TestAdditionalEdgeCases:
    def test_pauli_sentence_of_empty_pauli_word(self):
        assert pauli_sentence(PauliWord({})) == PauliSentence({PauliWord({}): 1.0})

    def test_pauli_sentence_sum_of_prods(self):
        op = PauliX(0) @ PauliZ(1) + PauliY(0)
        assert pauli_sentence(op) == PauliSentence(
            {PauliWord({0: X, 1: Z}): 1.0, PauliWord({0: Y}): 1.0}
        )

    def test_pauli_decompose_sparse_zero_matrix_is_empty_sum(self):
        result = pauli_decompose(sps.csr_matrix((4, 4)))
        assert isinstance(result, LinearCombination)
        assert len(result) == 0

    def test_pauli_decompose_sparse_zero_pauli_sentence_is_empty(self):
        result = pauli_decompose(sps.csr_matrix((4, 4)), pauli=True)
        assert isinstance(result, PauliSentence)
        assert len(result) == 0

    def test_pauli_decompose_dense_zero_raises(self):
        with pytest.raises(ValueError):
            pauli_decompose(np.zeros((2, 2)))

    def test_pauli_decompose_one_by_one_raises(self):
        with pytest.raises(ValueError):
            pauli_decompose(np.array([[2.0]]))

    def test_pauli_decompose_hide_identity_pauli_sentence(self):
        matrix = np.kron(qp.matrix(PauliZ(0)), np.eye(2))
        result = pauli_decompose(matrix, hide_identity=True, pauli=True)
        assert result == PauliSentence({PauliWord({0: Z}): 1.0})

    def test_pauli_decompose_check_hermitian_false_keeps_imaginary_part(self):
        matrix = np.array([[0, 1], [0, 0]])
        result = pauli_decompose(matrix, check_hermitian=False, pauli=True)
        assert abs(np.imag(result[PauliWord({0: Y})]) - 0.5) < 1e-12
        assert abs(np.real(result[PauliWord({0: X})]) - 0.5) < 1e-12

    def test_check_hermitian_sparse_zero_matrix_passes(self):
        assert _check_hermitian_sparse(sps.csr_matrix((4, 4))) is None

    def test_check_hermitian_sparse_larger_complex(self):
        rng = np.random.default_rng(7)
        m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        h = m + m.conj().T
        assert _check_hermitian_sparse(sps.csr_matrix(h)) is None

    def test_sparse_and_dense_pauli_sentences_agree_for_random(self):
        h = _random_hermitian(2, 99)
        dense = pauli_decompose(h, pauli=True)
        sparse = pauli_decompose(sps.csr_matrix(h), pauli=True)
        assert set(dense.keys()) == set(sparse.keys())
        for pw in dense:
            assert dense[pw] == pytest.approx(sparse[pw], abs=1e-10)

    def test_pauli_decompose_coeffs_are_real_dtype(self):
        result = pauli_decompose(HERMITIAN_A)
        assert np.isrealobj(result.coeffs)
        assert result.coeffs.dtype == np.float64

    def test_pauli_decompose_negative_pauli_y(self):
        # [[0, 1j], [-1j, 0]] == -Y
        result = pauli_decompose(np.array([[0, 1j], [-1j, 0]]), pauli=True)
        assert result == PauliSentence({PauliWord({0: Y}): -1.0})

    def test_is_pauli_sentence_hamiltonian(self):
        assert is_pauli_sentence(qp.Hamiltonian([1.0], [PauliX(0)]))

    def test_pauli_sentence_triple_prod(self):
        op = PauliX(0) @ PauliY(1) @ PauliZ(2)
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: X, 1: Y, 2: Z}): 1.0})

    def test_dense_operator_output_uses_string_wires(self):
        _, obs = _generalized_pauli_decompose(HERMITIAN_A, wire_order=["a", "b"])
        assert all(set(o.wires) <= {"a", "b"} for o in obs)
        assert obs[0].wires == qp.wires.Wires(["a", "b"])

    def test_sparse_operator_output_uses_string_wires(self):
        matrix = sps.csr_matrix(np.eye(4))
        _, terms = _generalized_pauli_decompose_sparse(matrix, wire_order=["a", "b"])
        assert terms[0].wires == qp.wires.Wires(["a", "b"])

    def test_validate_sparse_shape_message_includes_shape(self):
        with pytest.raises(ValueError, match=r"got \(2, 4\)"):
            _validate_sparse_matrix_shape((2, 4))
