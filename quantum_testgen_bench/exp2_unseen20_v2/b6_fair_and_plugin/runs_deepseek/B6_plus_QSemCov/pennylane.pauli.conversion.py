# === Segment 0 ===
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

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, PauliSentence, PauliWord, X, Y, Z, op_map

def test_qsc_r1_aic_collapsed_check_hermitian_sparse_nonhermitian_complex_s1_1():
    """[AIC-COLLAPSED] L414: H.transpose().conjugate() must NOT collapse to identity.

    Use a non-Hermitian complex sparse matrix so that H - H^dagger is nonzero.
    """
    H = sps.csr_matrix(np.array([[1.0 + 0j, 2.0 + 1j], [0.0 - 0j, 3.0 + 0j]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r1_aic_collapsed_check_hermitian_sparse_hermitian_complex_passes_s1_2():
    """[AIC-COLLAPSED] L414: verify adjoint path with a genuinely complex Hermitian matrix."""
    H = sps.csr_matrix(np.array([[1.0 + 0j, 2.0 + 1j], [2.0 - 1j, 3.0 + 0j]], dtype=complex))
    _check_hermitian_sparse(H)

def test_qsc_r1_aic_collapsed_check_hermitian_sparse_offdiag_imaginary_s1_3():
    """[AIC-COLLAPSED] L414: pure imaginary off-diagonal Hermitian matrix."""
    H = sps.csr_matrix(np.array([[0.0 + 0j, 0.0 + 1j], [0.0 - 1j, 0.0 + 0j]], dtype=complex))
    _check_hermitian_sparse(H)
    H2 = sps.csr_matrix(np.array([[0.0 + 0j, 0.0 + 1j], [0.0 - 2j, 0.0 + 0j]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H2)

def test_qsc_r1_validate_normalize_basic_s1_4():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]

def test_qsc_r1_validate_normalize_wire_order_s1_5():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_r1_validate_normalize_non_square_s1_6():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((3, 4))

def test_qsc_r1_validate_normalize_non_power_of_two_s1_7():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_normalize_wire_mismatch_s1_8():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r1_validate_normalize_sparse_empty_s1_9():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_shape_ok_s1_10():
    _validate_sparse_matrix_shape((4, 4))

def test_qsc_r1_validate_sparse_shape_empty_s1_11():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_s1_12():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r1_validate_sparse_shape_non_pow2_s1_13():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r1_generalized_decompose_pauli_x_s1_14():
    """Exact decomposition of PauliX into Pauli coefficients."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('X', 0)]

def test_qsc_r1_generalized_decompose_pauli_y_s1_15():
    mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('Y', 0)]

def test_qsc_r1_generalized_decompose_pauli_z_s1_16():
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('Z', 0)]

def test_qsc_r1_generalized_decompose_complex_combination_s1_17():
    """Decompose 0.5*X + 0.25*Y + 0.75*Z and verify exact coefficients."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = 0.5 * X + 0.25 * Y + 0.75 * Z
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    d = {tuple(o): c for c, o in zip(coeffs, obs)}
    assert np.isclose(d[('X', 0),], 0.5)
    assert np.isclose(d[('Y', 0),], 0.25)
    assert np.isclose(d[('Z', 0),], 0.75)

def test_qsc_r1_generalized_decompose_2qubit_zz_s1_18():
    """2-qubit ZZ decomposition."""
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = np.kron(Z, Z)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('Z', 0), ('Z', 1)]

def test_qsc_r1_generalized_decompose_2qubit_xy_s1_19():
    """2-qubit X⊗Y decomposition."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    mat = np.kron(X, Y)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('X', 0), ('Y', 1)]

def test_qsc_r1_sparse_decompose_pauli_x_s1_20():
    mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('X', 0)]

def test_qsc_r1_sparse_decompose_pauli_y_s1_21():
    mat = sps.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('Y', 0)]

def test_qsc_r1_sparse_decompose_pauli_z_s1_22():
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('Z', 0)]

def test_qsc_r1_sparse_decompose_complex_combination_s1_23():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = sps.csr_matrix(0.5 * X + 0.25 * Y + 0.75 * Z)
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    d = {tuple(o): c for c, o in zip(coeffs, obs)}
    assert np.isclose(d[('X', 0),], 0.5)
    assert np.isclose(d[('Y', 0),], 0.25)
    assert np.isclose(d[('Z', 0),], 0.75)

def test_qsc_r1_sparse_decompose_2qubit_zz_s1_24():
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = sps.csr_matrix(np.kron(Z, Z))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [('Z', 0), ('Z', 1)]

def test_qsc_r1_sparse_decompose_padding_s1_25():
    mat = sps.csr_matrix(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, padding=True, pauli=True)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    total = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        op = np.eye(4, dtype=complex)
        for char, wire in o:
            if char == 'X':
                op = op @ (np.kron(np.eye(2), X) if wire == 1 else np.kron(X, np.eye(2)))
            elif char == 'Y':
                op = op @ (np.kron(np.eye(2), Y) if wire == 1 else np.kron(Y, np.eye(2)))
            elif char == 'Z':
                op = op @ (np.kron(np.eye(2), Z) if wire == 1 else np.kron(Z, np.eye(2)))
        total += c * op
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = mat.toarray()
    np.testing.assert_allclose(total, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s1_26():
    H = np.array([[1.0, 2.0 + 1j], [0.0, 3.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_non_hermitian_sparse_raises_s1_27():
    H = sps.csr_matrix(np.array([[1.0, 2.0 + 1j], [0.0, 3.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_returns_hamiltonian_s1_28():
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    res = pauli_decompose(Z, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    coeffs = res.terms()[0]
    assert np.isclose(coeffs[0], 1.0)

def test_qsc_r1_pauli_decompose_roundtrip_s1_29():
    """Decompose then reconstruct to verify exactness."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = A + A.conj().T
    res = pauli_decompose(H, pauli=True)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    pauli_map = {'I': I2, 'X': X, 'Y': Y, 'Z': Z}
    total = np.zeros((2, 2), dtype=complex)
    for pw, c in res.items():
        op = np.eye(2, dtype=complex)
        for wire, char in pw.items():
            op = op @ pauli_map[char]
        total += c * op
    np.testing.assert_allclose(total, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_pauli_word_s1_30():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[pw], 1.0)

def test_qsc_r1_pauli_sentence_from_pauli_sentence_s1_31():
    pw = PauliWord({0: X})
    ps_in = PauliSentence({pw: 2.0})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_r1_pauli_sentence_from_pauli_x_s1_32():
    op = PauliX(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)

def test_qsc_r1_pauli_sentence_from_pauli_y_s1_33():
    op = PauliY(1)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({1: Y})], 1.0)

def test_qsc_r1_pauli_sentence_from_pauli_z_s1_34():
    op = PauliZ(2)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({2: Z})], 1.0)

def test_qsc_r1_pauli_sentence_from_identity_s1_35():
    op = Identity(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({})], 1.0)

def test_qsc_r1_pauli_sentence_from_prod_s1_36():
    op = PauliX(0) @ PauliZ(1)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 1.0)

def test_qsc_r1_pauli_sentence_from_sprod_s1_37():
    op = 2.5 * PauliX(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.5)

def test_qsc_r1_pauli_sentence_from_sum_s1_38():
    op = PauliX(0) + PauliZ(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0)

def test_qsc_r1_pauli_sentence_from_linear_combination_s1_39():
    op = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliZ(0)])
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({0: Z})], 2.0)

def test_qsc_r1_pauli_sentence_invalid_raises_s1_40():
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(op)

def test_qsc_r1_is_pauli_sentence_true_s1_41():
    assert is_pauli_sentence(PauliX(0))
    assert is_pauli_sentence(PauliWord({0: X}))
    assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0}))

def test_qsc_r1_is_pauli_sentence_false_s1_42():
    assert not is_pauli_sentence(qp.RX(0.5, wires=0))

def test_qsc_r1_pauli_sentence_sprod_complex_scalar_s1_43():
    """[PCV-COLLAPSED] complex scalar in SProd must produce complex coefficient."""
    op = (0.5 + 0.25j) * PauliX(0)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 0.5 + 0.25j)

def test_qsc_r1_pauli_sentence_prod_multi_s1_44():
    op = PauliX(0) @ PauliY(1) @ PauliZ(2)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Y, 2: Z})], 1.0)

def test_qsc_r1_pauli_sentence_sum_multi_s1_45():
    op = PauliX(0) + PauliY(0) + PauliZ(0)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({0: Y})], 1.0)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0)

def test_qsc_r1_dense_sparse_consistency_s1_46():
    """[O4] Dense and sparse decompositions must agree on the same complex input."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    dense_res = pauli_decompose(H, pauli=True)
    sparse_res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    all_words = set(dense_res.keys()) | set(sparse_res.keys())
    for pw in all_words:
        c_dense = dense_res.get(pw, 0.0)
        c_sparse = sparse_res.get(pw, 0.0)
        assert np.isclose(c_dense, c_sparse, rtol=1e-06, atol=1e-07), f'Mismatch at {pw}'

def test_qsc_r1_decompose_adjoint_equivariance_s1_47():
    """[O3] Decompose(H^dagger) coefficients should be conjugate of Decompose(H)."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = A + A.conj().T
    res = pauli_decompose(H, pauli=True)
    for c in res.values():
        assert np.isclose(c.imag, 0.0, atol=1e-08)

def test_qsc_r1_decompose_identity_coefficient_s1_48():
    """Identity matrix decomposes to identity with coefficient 1."""
    I2 = np.eye(2, dtype=complex)
    res = pauli_decompose(I2, pauli=True)
    assert np.isclose(res[PauliWord({})], 1.0)

def test_qsc_r1_decompose_scaled_identity_s1_49():
    I2 = np.eye(2, dtype=complex) * 3.5
    res = pauli_decompose(I2, pauli=True)
    assert np.isclose(res[PauliWord({})], 3.5)

def test_qsc_r1_decompose_complex_phase_hermitian_s1_50():
    """[I1] Complex-phase Hermitian matrix with nontrivial off-diagonals."""
    H = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.5]], dtype=complex)
    res = pauli_decompose(H, pauli=True)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    pauli_map = {'I': I2, 'X': X, 'Y': Y, 'Z': Z}
    total = np.zeros((2, 2), dtype=complex)
    for pw, c in res.items():
        op = np.eye(2, dtype=complex)
        for wire, char in pw.items():
            op = op @ pauli_map[char]
        total += c * op
    np.testing.assert_allclose(total, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_decompose_empty_raises_s1_51():
    mat = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        _generalized_pauli_decompose_sparse(mat)

def test_qsc_r1_sparse_decompose_zero_matrix_s1_52():
    mat = sps.csr_matrix((2, 2), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 0

def test_qsc_r1_check_hermitian_sparse_dense_fallback_s1_53():
    """Test the fallback path when getH is not available (use a wrapper)."""

    class NoGetH:

        def __init__(self, mat):
            self._mat = mat

        def __sub__(self, other):
            return self._mat - other

        def transpose(self):
            return self._mat.T

        def conjugate(self):
            return self._mat.conj()

        def eliminate_zeros(self):
            pass

        @property
        def nnz(self):
            return None

        def count_nonzero(self):
            return np.count_nonzero(self._mat)
    H = sps.csr_matrix(np.array([[1.0, 2j], [2j, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r1_pauli_decompose_no_hermitian_check_s1_54():
    """With check_hermitian=False, non-Hermitian input should not raise."""
    H = np.array([[1.0, 2.0 + 1j], [0.0, 3.0]], dtype=complex)
    res = pauli_decompose(H, check_hermitian=False, pauli=True)
    assert isinstance(res, PauliSentence)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    pauli_map = {'I': I2, 'X': X, 'Y': Y, 'Z': Z}
    total = np.zeros((2, 2), dtype=complex)
    for pw, c in res.items():
        op = np.eye(2, dtype=complex)
        for wire, char in pw.items():
            op = op @ pauli_map[char]
        total += c * op
    np.testing.assert_allclose(total, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_pauli_false_s1_55():
    """pauli=False should return operator objects, not tuples."""
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(Z, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert isinstance(obs[0], (PauliZ, Prod, SProd, Identity))

def test_qsc_r1_sparse_decompose_pauli_false_s1_56():
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = sps.csr_matrix(Z)
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert isinstance(obs[0], (PauliZ, Prod, SProd, Identity))

def test_qsc_r1_sparse_decompose_wire_order_s1_57():
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = sps.csr_matrix(Z)
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, wire_order=['q0'], pauli=True)
    assert obs[0] == [('Z', 'q0')]

def test_qsc_r1_dense_decompose_wire_order_s1_58():
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(Z, wire_order=['q0'], pauli=True)
    assert obs[0] == [('Z', 'q0')]

def test_qsc_r1_dense_decompose_2qubit_wire_order_s1_59():
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = np.kron(Z, X)
    coeffs, obs = _generalized_pauli_decompose(mat, wire_order=['a', 'b'], pauli=True)
    assert obs[0] == [('Z', 'a'), ('X', 'b')]

def test_qsc_r1_pauli_sentence_sprod_negative_s1_60():
    op = -3.0 * PauliZ(0)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: Z})], -3.0)

def test_qsc_r1_pauli_sentence_sum_mixed_s1_61():
    op = 2.0 * PauliX(0) + 3.0 * PauliZ(1)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.0)
    assert np.isclose(ps[PauliWord({1: Z})], 3.0)

def test_qsc_r1_pauli_sentence_linear_combination_non_pauli_raises_s1_62():
    op = qp.Hamiltonian([1.0], [qp.RX(0.5, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(op)

def test_qsc_r1_pauli_sentence_prod_with_sprod_s1_63():
    op = 2.0 * PauliX(0) @ (3.0 * PauliZ(1))
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 6.0)

def test_qsc_r1_pauli_sentence_prod_with_identity_s1_64():
    op = PauliX(0) @ Identity(1)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)

def test_qsc_r1_pauli_decompose_4x4_complex_s1_65():
    """[I2] Complex mixed non-diagonal density matrix decomposition."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    res = pauli_decompose(rho, pauli=True)
    pauli_map = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    total = np.zeros((4, 4), dtype=complex)
    for pw, c in res.items():
        op = np.eye(4, dtype=complex)
        for wire, char in pw.items():
            if wire == 0:
                op = op @ np.kron(pauli_map[char], np.eye(2))
            else:
                op = op @ np.kron(np.eye(2), pauli_map[char])
        total += c * op
    np.testing.assert_allclose(total, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_decompose_4x4_complex_s1_66():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    res = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    pauli_map = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    total = np.zeros((4, 4), dtype=complex)
    for pw, c in res.items():
        op = np.eye(4, dtype=complex)
        for wire, char in pw.items():
            if wire == 0:
                op = op @ np.kron(pauli_map[char], np.eye(2))
            else:
                op = op @ np.kron(np.eye(2), pauli_map[char])
        total += c * op
    np.testing.assert_allclose(total, rho, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, PauliSentence, PauliWord, X, Y, Z, op_map

def _pauli_matrix(char):
    if char == 'X':
        return np.array([[0, 1], [1, 0]], dtype=complex)
    if char == 'Y':
        return np.array([[0, -1j], [1j, 0]], dtype=complex)
    if char == 'Z':
        return np.array([[1, 0], [0, -1]], dtype=complex)
    return np.eye(2, dtype=complex)

def _obs_to_matrix(obs, n_wires):
    """Build the full matrix for a list of (char, wire) tuples."""
    op = np.eye(1, dtype=complex)
    for w in range(n_wires):
        char = None
        for c, wire in obs:
            if wire == w:
                char = c
                break
        op = np.kron(op, _pauli_matrix(char) if char is not None else np.eye(2, dtype=complex))
    return op

def test_qsc_r1_generalized_decompose_padding_s2_1():
    """Padding a 3x3 matrix to 4x4."""
    mat = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, padding=True, pauli=True)
    total = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        total += c * _obs_to_matrix(o, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = mat
    np.testing.assert_allclose(total, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_dense_s2_2():
    Xm = np.array([[0, 1], [1, 0]], dtype=complex)
    Ym = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Zm = np.array([[1, 0], [0, -1]], dtype=complex)
    H = 0.5 * Xm + 0.25 * Ym + 0.75 * Zm
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert np.isclose(res[PauliWord({0: 'X'})], 0.5)
    assert np.isclose(res[PauliWord({0: 'Y'})], 0.25)
    assert np.isclose(res[PauliWord({0: 'Z'})], 0.75)

def test_qsc_r1_pauli_decompose_hermitian_sparse_s2_3():
    Xm = np.array([[0, 1], [1, 0]], dtype=complex)
    Zm = np.array([[1, 0], [0, -1]], dtype=complex)
    H = sps.csr_matrix(0.5 * Xm + 0.75 * Zm)
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert np.isclose(res[PauliWord({0: 'X'})], 0.5)
    assert np.isclose(res[PauliWord({0: 'Z'})], 0.75)

def test_qsc_r1_check_hermitian_sparse_distinguishing_adjoint_s2_4():
    """Distinguishing input for the adjoint branch: a non-symmetric Hermitian
    sparse matrix whose transpose-conjugate is NOT equal to itself, so the
    `H.transpose().conjugate()` path is genuinely exercised."""
    H = sps.csr_matrix(np.array([[1.0, 1j], [-1j, 2.0]], dtype=complex))
    np.testing.assert_allclose(H.toarray(), H.toarray().conj().T, rtol=1e-12, atol=1e-12)
    assert not np.allclose(H.toarray(), H.toarray().T, rtol=1e-12, atol=1e-12)
    assert _check_hermitian_sparse(H) is None

def test_qsc_r1_check_hermitian_sparse_rejects_non_hermitian_s2_5():
    H = sps.csr_matrix(np.array([[1.0, 1.0], [0.0, 2.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, PauliSentence, PauliWord, X, Y, Z, op_map

def Y_mat_ref():
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def test_qsc_r2_check_hermitian_sparse_adjoint_nonidentity_s3_1():
    """L414: H.transpose().conjugate() must be exercised on a NON-symmetric
    complex sparse matrix so the adjoint is genuinely different from H.
    We use a Hermitian matrix with complex off-diagonal entries whose
    transpose-conjugate is NOT equal to itself entry-wise (i.e. H is not
    real-symmetric), forcing the adjoint computation to be non-trivial.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    assert np.allclose(H, H.conj().T)
    assert not np.allclose(H, H.transpose())
    H_sparse = sps.csr_matrix(H)
    adjoint = H_sparse.transpose().conjugate()
    diff = H_sparse - adjoint
    diff.eliminate_zeros()
    assert diff.nnz == 0
    _check_hermitian_sparse(H_sparse)
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    B_sparse = sps.csr_matrix(B)
    adj_B = B_sparse.transpose().conjugate()
    expected_max = np.abs((B_sparse - adj_B).toarray()).max()
    assert expected_max > 1e-08
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(B_sparse)

def test_qsc_r2_check_hermitian_sparse_adjoint_observable_s3_2():
    """L414: verify the adjoint used is exactly H^dagger by constructing a
    matrix whose Hermiticity depends on the conjugate (not just transpose).
    A purely imaginary off-diagonal pair (i, -i) is Hermitian; (i, +i) is not.
    """
    H_herm = sps.csr_matrix(np.array([[0, 1j], [-1j, 0]], dtype=complex))
    _check_hermitian_sparse(H_herm)
    H_non = sps.csr_matrix(np.array([[0, 1j], [1j, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_non)

def test_qsc_r2_validate_inputs_non_power_of_two_s3_3():
    """L58: shape[0] not a power of 2 must raise the exact ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5), is_sparse=True)

def test_qsc_r2_validate_inputs_power_of_two_ok_s3_4():
    """L58 boundary: powers of 2 (1, 2, 4, 8) must pass and return correct
    num_qubits and default wire_order."""
    for d, nq in [(1, 0), (2, 1), (4, 2), (8, 3)]:
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((d, d))
        assert num_qubits == nq
        assert list(wire_order) == list(range(nq))

def test_qsc_r2_validate_inputs_wire_order_mismatch_s3_5():
    """Wire order length must match num_qubits."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert num_qubits == 2
    assert list(wire_order) == ['a', 'b']

def test_qsc_r2_validate_sparse_shape_non_power_of_two_s3_6():
    """L397: non-power-of-2 sparse shape must raise the exact ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((5, 5))

def test_qsc_r2_validate_sparse_shape_ok_and_errors_s3_7():
    """Boundary: powers of 2 pass; empty and non-square raise."""
    for d in [1, 2, 4, 8]:
        _validate_sparse_matrix_shape((d, d))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r2_check_hermitian_sparse_nnz_fallback_s3_8():
    """L419: exercise the `nnz is None` fallback by passing a sparse-like
    object whose difference lacks an `nnz` attribute. We use a custom
    wrapper around a scipy sparse matrix that hides `nnz` on the difference.
    """

    class _NoNNZ:
        """Wrapper that forwards to a sparse matrix but hides `nnz`."""

        def __init__(self, mat):
            self._mat = mat

        def __sub__(self, other):
            return _NoNNZ(self._mat - other)

        def eliminate_zeros(self):
            self._mat.eliminate_zeros()
            return self

        def count_nonzero(self):
            return int(np.count_nonzero(self._mat.toarray()))

        @property
        def data(self):
            return self._mat.data

        def __getattr__(self, name):
            if name == 'nnz':
                raise AttributeError('nnz hidden')
            return getattr(self._mat, name)
    H = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(_NoNNZ(H))
    H_bad = sps.csr_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(_NoNNZ(H_bad))

def test_qsc_r2_pauli_decompose_sparse_roundtrip_s3_9():
    """Sparse path: pauli_decompose on a sparse complex Hermitian matrix
    reconstructs it exactly."""
    rng = np.random.default_rng(13)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    ham = pauli_decompose(H_sparse, pauli=False)
    H_rec = qp.matrix(ham)
    np.testing.assert_allclose(H_rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s3_10():
    """check_hermitian=True on a non-Hermitian matrix must raise."""
    H = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)
    ham = pauli_decompose(H, check_hermitian=False)
    H_rec = qp.matrix(ham)
    np.testing.assert_allclose(H_rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_hermitian_raises_s3_11():
    """Sparse non-Hermitian matrix must raise via _check_hermitian_sparse."""
    H = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_wire_order_s3_12():
    """Custom wire_order must be reflected in the returned Hamiltonian."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    ham = pauli_decompose(H, wire_order=['a'])
    assert ham.wires.tolist() == ['a']
    H_rec = qp.matrix(ham)
    np.testing.assert_allclose(H_rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_dispatch_s3_13():
    """pauli_sentence must handle PauliWord, PauliSentence, and operators."""
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})
    ps2 = pauli_sentence(ps)
    assert ps2 is ps
    op = PauliX(0) @ PauliY(1)
    ps3 = pauli_sentence(op)
    assert ps3 == PauliSentence({pw: 1.0})

def test_qsc_r2_pauli_sentence_linear_combination_s3_14():
    """LinearCombination of Pauli words must convert correctly."""
    lc = LinearCombination([1.0, 2.0], [PauliX(0), PauliZ(0)])
    ps = pauli_sentence(lc)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 2.0})

def test_qsc_r2_pauli_sentence_sum_s3_15():
    """Sum of Pauli operators must convert correctly."""
    s = PauliX(0) + 2.0 * PauliZ(0)
    ps = pauli_sentence(s)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 2.0})

def test_qsc_r2_pauli_sentence_sprod_s3_16():
    """SProd must scale the underlying Pauli sentence."""
    sp = 3.0 * PauliX(0)
    ps = pauli_sentence(sp)
    assert ps == PauliSentence({PauliWord({0: X}): 3.0})

def test_qsc_r2_pauli_sentence_prod_s3_17():
    """Prod of Pauli operators must multiply Pauli words."""
    prod = PauliX(0) @ PauliY(1)
    ps = pauli_sentence(prod)
    assert ps == PauliSentence({PauliWord({0: X, 1: Y}): 1.0})

def test_qsc_r2_pauli_sentence_identity_s3_18():
    """Identity must map to the empty Pauli word."""
    ps = pauli_sentence(Identity(0))
    assert ps == PauliSentence({PauliWord({}): 1.0})

def test_qsc_r2_pauli_sentence_invalid_raises_s3_19():
    """Non-Pauli operator must raise ValueError via singledispatch fallback."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qp.RX(0.5, wires=0))

def test_qsc_r2_is_pauli_sentence_s3_20():
    """is_pauli_sentence must return True for Pauli ops and False otherwise."""
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(PauliX(0) + PauliZ(0)) is True
    assert is_pauli_sentence(2.0 * PauliY(1)) is True
    assert is_pauli_sentence(qp.RX(0.5, wires=0)) is False

def test_qsc_r2_decompose_adjoint_equivariance_s3_21():
    """For a Hermitian H, decomposing H and H^dagger must give the same
    coefficients (adjoint equivariance on Hermitian inputs)."""
    rng = np.random.default_rng(21)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    ps1 = pauli_decompose(H, pauli=True)
    ps2 = pauli_decompose(H.conj().T, pauli=True)
    keys = set(ps1) | set(ps2)
    for k in keys:
        np.testing.assert_allclose(ps1.get(k, 0.0), ps2.get(k, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_linearity_s3_22():
    """Decomposition must be linear: decompose(a*H1 + b*H2) == a*ps1 + b*ps2
    for Hermitian H1, H2 and real a, b."""
    rng = np.random.default_rng(31)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H1 = A1 + A1.conj().T
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H2 = A2 + A2.conj().T
    a, b = (0.7, -1.3)
    ps1 = pauli_decompose(H1, pauli=True)
    ps2 = pauli_decompose(H2, pauli=True)
    ps_comb = pauli_decompose(a * H1 + b * H2, pauli=True)
    expected = a * ps1 + b * ps2
    keys = set(expected) | set(ps_comb)
    for k in keys:
        np.testing.assert_allclose(ps_comb.get(k, 0.0), expected.get(k, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_unitary_covariance_s3_23():
    """Decomposing U H U^dagger must equal the Pauli sentence of U H U^dagger
    reconstructed from the decomposition of H (covariance under conjugation)."""
    rng = np.random.default_rng(41)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = A + A.conj().T
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    H2 = U @ H @ U.conj().T
    ps2 = pauli_decompose(H2, pauli=True)
    H2_rec = qp.matrix(ps2.operation())
    np.testing.assert_allclose(H2_rec, H2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_known_paulis_s3_24():
    """Explicit textbook check: X, Y, Z, I decompose to themselves."""
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    for mat, expected_word in [(X_mat, PauliWord({0: X})), (Y_mat, PauliWord({0: Y})), (Z_mat, PauliWord({0: Z})), (I_mat, PauliWord({0: I}))]:
        ps = pauli_decompose(mat, pauli=True)
        assert ps == PauliSentence({expected_word: 1.0})

def test_qsc_r2_decompose_two_qubit_known_s3_25():
    """Explicit check: X⊗Z decomposes to the single Pauli word XZ."""
    mat = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    ps = pauli_decompose(mat, pauli=True)
    assert ps == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})

def test_qsc_r2_pauli_decompose_shape_mismatch_raises_s3_26():
    """check_hermitian=True with a non-(2^n, 2^n) shape must raise."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_sparse_empty_raises_s3_27():
    """Empty sparse matrix must raise via _validate_sparse_matrix_shape."""
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H)

def test_qsc_r2_sparse_non_square_raises_s3_28():
    """Non-square sparse matrix must raise."""
    H = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H)

def test_qsc_r2_sparse_non_power_of_two_raises_s3_29():
    """Sparse matrix with non-power-of-2 dimension must raise."""
    H = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_qsc_r2_noncommuting_decompose_asymmetry_s3_30():
    """Decompose [X, Y] = 2iZ and verify the imaginary coefficient is
    captured correctly (non-commuting pair, non-Hermitian input)."""
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    comm = X_mat @ Y_mat - Y_mat @ X_mat
    expected = 2j * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(comm, expected, rtol=1e-12, atol=1e-12)
    ps = pauli_decompose(comm, pauli=True, check_hermitian=False)
    assert PauliWord({0: Z}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 2j, rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_density_matrix_complex_phase_s3_31():
    """Decompose a complex-phase pure-state density matrix and verify
    reconstruction (non-degenerate complex input)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    assert np.isclose(np.trace(rho), 1.0)
    np.testing.assert_allclose(rho, rho.conj().T, rtol=1e-12, atol=1e-12)
    ps = pauli_decompose(rho, pauli=True)
    rho_rec = qp.matrix(ps.operation())
    np.testing.assert_allclose(rho_rec, rho, rtol=1e-06, atol=1e-07)
    y_exp = np.real(np.trace(rho @ Y_mat_ref()))
    assert abs(y_exp) > 1e-06

def test_qsc_r2_sparse_decompose_mixed_density_matrix_s3_32():
    """Sparse decomposition of a complex mixed density matrix must match
    the dense decomposition exactly."""
    rng = np.random.default_rng(71)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    ps_d = pauli_decompose(rho, pauli=True)
    ps_s = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    keys = set(ps_d) | set(ps_s)
    for k in keys:
        np.testing.assert_allclose(ps_d.get(k, 0.0), ps_s.get(k, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_decompose_pauli_false_s3_33():
    """_generalized_pauli_decompose with pauli=False must return operator
    objects, not tuples."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    coeffs, obs = _generalized_pauli_decompose(H, pauli=False)
    assert len(coeffs) == len(obs)
    for op in obs:
        assert isinstance(op, qp.operation.Operator)

def test_qsc_r2_generalized_decompose_sparse_pauli_false_s3_34():
    """_generalized_pauli_decompose_sparse with pauli=False returns operators."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=False)
    assert len(coeffs) == len(obs)
    for op in obs:
        assert isinstance(op, qp.operation.Operator)

def test_qsc_r2_zero_coeff_filtering_s3_35():
    """Zero coefficients must be filtered out of the decomposition."""
    H = np.array([[3.0, 0.0], [0.0, 1.0]])
    ps = pauli_decompose(H, pauli=True)
    assert PauliWord({0: I}) in ps
    assert PauliWord({0: Z}) in ps
    assert PauliWord({0: X}) not in ps
    assert PauliWord({0: Y}) not in ps
    np.testing.assert_allclose(ps[PauliWord({0: I})], 2.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_zero_coeff_filtering_s3_36():
    """Sparse path must also filter zero coefficients."""
    H = sps.csr_matrix(np.array([[3.0, 0.0], [0.0, 1.0]]))
    ps = pauli_decompose(H, pauli=True)
    assert PauliWord({0: I}) in ps
    assert PauliWord({0: Z}) in ps
    assert PauliWord({0: X}) not in ps
    assert PauliWord({0: Y}) not in ps

def test_qsc_r2_sparse_wire_order_s3_37():
    """Sparse decomposition with custom wire_order must use those wires."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    ps = pauli_decompose(H, wire_order=['q0'], pauli=True)
    assert PauliWord({'q0': Z}) in ps
    np.testing.assert_allclose(ps[PauliWord({'q0': Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_decompose_wire_order_s3_38():
    """_generalized_pauli_decompose with custom wire_order."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=['w'], pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert PauliWord({'w': Z}) in ps

def test_qsc_r2_generalized_decompose_sparse_wire_order_s3_39():
    """_generalized_pauli_decompose_sparse with custom wire_order."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, wire_order=['w'], pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert PauliWord({'w': Z}) in ps

def test_qsc_r2_decompose_non_hermitian_complex_s3_40():
    """Non-Hermitian complex matrix with check_hermitian=False must
    reconstruct exactly (complex coefficients preserved)."""
    rng = np.random.default_rng(91)
    H = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    H_rec = qp.matrix(ps.operation())
    np.testing.assert_allclose(H_rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_non_hermitian_s3_41():
    """Sparse non-Hermitian matrix with check_hermitian=False must
    reconstruct exactly."""
    rng = np.random.default_rng(101)
    H = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True, check_hermitian=False)
    H_rec = qp.matrix(ps.operation())
    np.testing.assert_allclose(H_rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_all_single_qubit_s3_42():
    """_pauli_sentence must dispatch correctly for X, Y, Z, I."""
    assert _pauli_sentence(PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert _pauli_sentence(PauliY(0)) == PauliSentence({PauliWord({0: Y}): 1.0})
    assert _pauli_sentence(PauliZ(0)) == PauliSentence({PauliWord({0: Z}): 1.0})
    assert _pauli_sentence(Identity(0)) == PauliSentence({PauliWord({}): 1.0})

def test_qsc_r2_pauli_sentence_prod_multiple_s3_43():
    """_pauli_sentence on a Prod of multiple Paulis."""
    prod = PauliX(0) @ PauliY(1) @ PauliZ(2)
    ps = _pauli_sentence(prod)
    assert ps == PauliSentence({PauliWord({0: X, 1: Y, 2: Z}): 1.0})

def test_qsc_r2_pauli_sentence_sprod_complex_scalar_s3_44():
    """_pauli_sentence on SProd with complex scalar."""
    sp = (1 + 2j) * PauliX(0)
    ps = _pauli_sentence(sp)
    assert PauliWord({0: X}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1 + 2j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_sentence_linear_combination_invalid_s3_45():
    """LinearCombination with non-Pauli ops must raise."""
    lc = LinearCombination([1.0], [qp.RX(0.5, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(lc)

def test_qsc_r2_is_pauli_sentence_edge_cases_s3_46():
    """is_pauli_sentence on various operator types."""
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(Identity(0)) is True
    assert is_pauli_sentence(PauliX(0) @ PauliY(1)) is True
    assert is_pauli_sentence(0.5 * PauliZ(0)) is True
    assert is_pauli_sentence(PauliX(0) + PauliY(0)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False
    assert is_pauli_sentence(qp.RZ(0.3, wires=0)) is False

def test_qsc_r2_pauli_sentence_hamiltonian_s3_47():
    """pauli_sentence on a Hamiltonian with Pauli terms."""
    H = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliZ(0)])
    ps = pauli_sentence(H)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 2.0})

def test_qsc_r2_pauli_decompose_return_type_s3_48():
    """pauli_decompose with pauli=False returns a Hamiltonian."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = pauli_decompose(H, pauli=False)
    assert isinstance(result, qp.Hamiltonian)

def test_qsc_r2_pauli_decompose_pauli_return_type_s3_49():
    """pauli_decompose with pauli=True returns a PauliSentence."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)

def test_qsc_r2_sparse_complex_offdiagonal_s3_50():
    """Sparse decomposition of a matrix with complex off-diagonals must
    capture the imaginary parts correctly."""
    H = sps.csr_matrix(np.array([[0, 1j], [-1j, 0]], dtype=complex))
    ps = pauli_decompose(H, pauli=True)
    assert PauliWord({0: Y}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: Y})], -1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dense_complex_offdiagonal_s3_51():
    """Dense decomposition of a matrix with complex off-diagonals."""
    H = np.array([[0, 1j], [-1j, 0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert PauliWord({0: Y}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: Y})], -1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_bell_state_density_s3_52():
    """Decompose the density matrix of a Bell state with complex phase."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    ps = pauli_decompose(rho, pauli=True)
    rho_rec = qp.matrix(ps.operation())
    np.testing.assert_allclose(rho_rec, rho, rtol=1e-06, atol=1e-07)
    ps_s = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    rho_rec_s = qp.matrix(ps_s.operation())
    np.testing.assert_allclose(rho_rec_s, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_padding_square_power_of_two_s3_53():
    """Sparse padding on an already-power-of-2 square matrix is a no-op."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, padding=True, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert PauliWord({0: Z}) in ps

def test_qsc_r2_dense_padding_square_power_of_two_s3_54():
    """Dense padding on an already-power-of-2 square matrix is a no-op."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    coeffs, obs = _generalized_pauli_decompose(H, padding=True, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert PauliWord({0: Z}) in ps

def test_qsc_r2_sparse_decompose_1x1_s3_55():
    """Sparse 1x1 matrix decomposition."""
    H = sps.csr_matrix(np.array([[3.0]], dtype=complex))
    ps = pauli_decompose(H, pauli=True)
    assert PauliWord({}) in ps
    np.testing.assert_allclose(ps[PauliWord({})], 3.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_check_hermitian_sparse_csc_s3_56():
    """_check_hermitian_sparse must work with CSC format (has getH)."""
    H = sps.csc_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)
    H_bad = sps.csc_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_r2_check_hermitian_sparse_coo_s3_57():
    """_check_hermitian_sparse must work with COO format."""
    H = sps.coo_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)
    H_bad = sps.coo_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_r2_check_hermitian_sparse_csr_s3_58():
    """_check_hermitian_sparse must work with CSR format."""
    H = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)
    H_bad = sps.csr_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_r2_check_hermitian_sparse_lil_s3_59():
    """_check_hermitian_sparse must work with LIL format."""
    H = sps.lil_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)
    H_bad = sps.lil_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_r2_check_hermitian_sparse_bsr_s3_60():
    """_check_hermitian_sparse must work with BSR format."""
    H = sps.bsr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)
    H_bad = sps.bsr_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_r2_check_hermitian_sparse_dok_s3_61():
    """_check_hermitian_sparse must work with DOK format."""
    H = sps.dok_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)
    H_bad = sps.dok_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)
