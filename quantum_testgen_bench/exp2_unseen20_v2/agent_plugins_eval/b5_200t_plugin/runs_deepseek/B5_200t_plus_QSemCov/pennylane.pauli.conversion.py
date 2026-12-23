# === Segment 0 ===
"""Unit tests for ``pennylane.pauli.conversion``."""

from itertools import product

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PAULI_MATS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _term_matrix(term, num_qubits):
    """Build the dense matrix of a term given as a list of (pauli_char, wire) pairs."""
    lookup = {w: o for o, w in term}
    mat = np.array([[1.0 + 0j]])
    for w in range(num_qubits):
        mat = np.kron(mat, PAULI_MATS[lookup.get(w, "I")])
    return mat


def _reconstruct(coeffs, terms, num_qubits):
    """Reconstruct the dense matrix from coefficients and (pauli_char, wire) terms."""
    out = np.zeros((2**num_qubits, 2**num_qubits), dtype=complex)
    for coeff, term in zip(coeffs, terms):
        out = out + coeff * _term_matrix(term, num_qubits)
    return out


def _reconstruct_ops(coeffs, ops, wire_order):
    """Reconstruct the dense matrix from coefficients and PennyLane operators."""
    n = len(wire_order)
    out = np.zeros((2**n, 2**n), dtype=complex)
    for coeff, op in zip(coeffs, ops):
        out = out + coeff * qp.matrix(op, wire_order=wire_order)
    return out


HERMITIAN_2Q = np.array(
    [
        [-2, -2 + 1j, -2, -2],
        [-2 - 1j, 0, 0, -1],
        [-2, 0, -2, -1],
        [-2, -1, -1, 0],
    ],
    dtype=complex,
)


def _random_hermitian(n, seed=1234):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    return m + m.conj().T


# ---------------------------------------------------------------------------
# _validate_and_normalize_decomposition_inputs
# ---------------------------------------------------------------------------


class TestValidateAndNormalizeDecompositionInputs:
    def test_valid_square_power_of_two(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
        assert num_qubits == 3
        assert list(wire_order) == [0, 1, 2]

    def test_valid_with_custom_wire_order(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(
            (4, 4), wire_order=["a", "b"]
        )
        assert num_qubits == 2
        assert wire_order == ["a", "b"]

    def test_one_by_one_gives_zero_qubits(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((1, 1))
        assert num_qubits == 0
        assert list(wire_order) == []

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="The matrix should be square"):
            _validate_and_normalize_decomposition_inputs((2, 3))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="Dimension of the matrix should be a power of 2"):
            _validate_and_normalize_decomposition_inputs((3, 3))

    def test_incompatible_wire_order_raises(self):
        with pytest.raises(ValueError, match="not compatible with the number of qubits"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=["a"])

    def test_empty_sparse_matrix_raises(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_sparse_flag_does_not_affect_valid_input(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(
            (4, 4), is_sparse=True
        )
        assert num_qubits == 2
        assert list(wire_order) == [0, 1]


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose (dense)
# ---------------------------------------------------------------------------


class TestGeneralizedPauliDecompose:
    def test_known_decomposition_values(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_2Q, pauli=True)
        expected_coeffs = np.array([-1.0, -1.5, -0.5, -1.0, -1.5, -1.0, -0.5, 1.0, -0.5, -0.5])
        expected_terms = [
            [("I", 0), ("I", 1)],
            [("I", 0), ("X", 1)],
            [("I", 0), ("Y", 1)],
            [("I", 0), ("Z", 1)],
            [("X", 0), ("I", 1)],
            [("X", 0), ("X", 1)],
            [("X", 0), ("Z", 1)],
            [("Y", 0), ("Y", 1)],
            [("Z", 0), ("X", 1)],
            [("Z", 0), ("Y", 1)],
        ]
        assert np.allclose(coeffs, expected_coeffs)
        assert obs == expected_terms

    def test_reconstruction_matches_input(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_2Q, pauli=True)
        assert np.allclose(_reconstruct(coeffs, obs, 2), HERMITIAN_2Q)

    def test_returns_operators_by_default(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_2Q)
        assert all(isinstance(o, qp.operation.Operator) for o in obs)
        assert np.allclose(_reconstruct_ops(coeffs, obs, [0, 1]), HERMITIAN_2Q)
        assert obs[0] == qp.Identity(0) @ qp.Identity(1)

    def test_coefficients_complex_dtype(self):
        coeffs, _ = _generalized_pauli_decompose(HERMITIAN_2Q)
        assert np.issubdtype(coeffs.dtype, np.complexfloating)

    def test_custom_wire_order(self):
        coeffs, obs = _generalized_pauli_decompose(
            HERMITIAN_2Q, wire_order=["a", "b"], pauli=True
        )
        assert obs[0] == [("I", "a"), ("I", "b")]
        assert obs[1] == [("I", "a"), ("X", "b")]
        assert obs[4] == [("X", "a"), ("I", "b")]
        assert np.allclose(coeffs, [-1.0, -1.5, -0.5, -1.0, -1.5, -1.0, -0.5, 1.0, -0.5, -0.5])

    def test_custom_wire_order_operators(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_2Q, wire_order=["a", "b"])
        assert obs[0].wires == qp.wires.Wires(["a", "b"])
        assert obs[1] == qp.Identity("a") @ qp.X("b")

    def test_hide_identity_removes_identity_factors(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_2Q, hide_identity=True, pauli=True)
        # the all-identity term is retained as [('I',0),('I',1)] by the implementation
        assert obs[0] == [("I", 0), ("I", 1)]
        # all other terms have identity factors stripped
        for term in obs[1:]:
            assert all(char != "I" for char, _ in term)
        assert obs[1] == [("X", 1)]
        assert obs[4] == [("X", 0)]

    def test_hide_identity_operators(self):
        coeffs, obs = _generalized_pauli_decompose(HERMITIAN_2Q, hide_identity=True)
        assert obs[0] == qp.Identity(0) @ qp.Identity(1)
        assert obs[1] == qp.X(1)
        assert obs[4] == qp.X(0)
        assert np.allclose(_reconstruct_ops(coeffs, obs, [0, 1]), HERMITIAN_2Q)

    def test_identity_matrix(self):
        coeffs, obs = _generalized_pauli_decompose(np.eye(2), pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert obs == [[("I", 0)]]

    def test_single_pauli_terms(self):
        for char, mat in PAULI_MATS.items():
            coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
            assert np.allclose(coeffs, [1.0])
            assert obs == [[(char, 0)]]

    def test_two_qubit_pauli_word(self):
        matrix = qp.matrix(qp.X(0) @ qp.Y(1))
        coeffs, obs = _generalized_pauli_decompose(matrix, pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert obs == [[("X", 0), ("Y", 1)]]

    def test_scaled_pauli_word(self):
        matrix = 2.5 * qp.matrix(qp.Z(0) @ qp.X(1))
        coeffs, obs = _generalized_pauli_decompose(matrix, pauli=True)
        assert np.allclose(coeffs, [2.5])
        assert obs == [[("Z", 0), ("X", 1)]]

    def test_zero_coefficients_are_dropped(self):
        coeffs, obs = _generalized_pauli_decompose(np.array([[1.0, 0.0], [0.0, -1.0]]), pauli=True)
        assert len(coeffs) == 1
        assert obs == [[("Z", 0)]]

    def test_padding_rectangular_matrix(self):
        matrix = np.array([[-2, -2 + 1j]])
        coeffs, obs = _generalized_pauli_decompose(matrix, padding=True, pauli=True)
        assert np.allclose(coeffs, [-1.0, -1.0 + 0.5j, -0.5 - 1.0j, -1.0])
        assert obs == [[("I", 0)], [("X", 0)], [("Y", 0)], [("Z", 0)]]

    def test_padding_rectangular_reconstruction(self):
        matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        coeffs, obs = _generalized_pauli_decompose(matrix, padding=True, pauli=True)
        rec = _reconstruct(coeffs, obs, 2)
        assert np.allclose(rec[:2, :3], matrix)
        assert np.allclose(rec[2:, :], 0)
        assert np.allclose(rec[:, 3:], 0)

    def test_padding_non_power_of_two_square(self):
        matrix = np.eye(3)
        coeffs, obs = _generalized_pauli_decompose(matrix, padding=True, pauli=True)
        rec = _reconstruct(coeffs, obs, 2)
        assert np.allclose(rec[:3, :3], matrix)
        assert np.allclose(rec[3, :], 0)

    def test_padding_true_on_valid_shape_is_noop(self):
        coeffs, obs = _generalized_pauli_decompose(np.eye(2), padding=True, pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert obs == [[("I", 0)]]

    def test_non_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="The matrix should be square"):
            _generalized_pauli_decompose(np.ones((2, 4)))

    def test_non_power_of_two_without_padding_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose(np.eye(3))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _generalized_pauli_decompose(HERMITIAN_2Q, wire_order=[0])

    def test_list_input_supported(self):
        coeffs, obs = _generalized_pauli_decompose([[1, 0], [0, -1]], pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert obs == [[("Z", 0)]]

    def test_three_qubit_reconstruction(self):
        h = _random_hermitian(3, seed=7)
        coeffs, obs = _generalized_pauli_decompose(h, pauli=True)
        assert np.allclose(_reconstruct(coeffs, obs, 3), h)

    def test_does_not_mutate_input(self):
        matrix = HERMITIAN_2Q.copy()
        _generalized_pauli_decompose(matrix)
        assert np.array_equal(matrix, HERMITIAN_2Q)

    def test_no_queuing_of_created_operators(self):
        with qp.tape.QuantumTape() as tape:
            _generalized_pauli_decompose(HERMITIAN_2Q)
        assert tape.operations == []

    def test_autograd_differentiability(self):
        from pennylane import numpy as pnp

        a = pnp.array([[-2.0, -2.0], [-2.0, 0.0]], requires_grad=True)
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(a):
            coeffs, _ = _generalized_pauli_decompose(a)
            qp.RX(qp.math.real(coeffs[2]), 0)
            return qp.expval(qp.Z(0))

        grad = qp.grad(circuit)(a)
        assert grad.shape == (2, 2)
        # coeffs[2] is the Z coefficient (a00 - a11) / 2, and <Z> = cos(angle)
        expected = np.diag([np.sin(1.0) / 2, -np.sin(1.0) / 2])
        assert np.allclose(grad, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose_sparse
# ---------------------------------------------------------------------------


class TestGeneralizedPauliDecomposeSparse:
    def test_docstring_example(self):
        sm = sps.csr_matrix(
            [[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]]
        )
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, wire_order=[0, 1])
        assert np.allclose(coeffs, [1.0, 0.5])
        assert terms == [qp.Z(0) @ qp.Z(1), qp.X(0) @ qp.Identity(1)]

    def test_pauli_flag_returns_pairs(self):
        sm = sps.csr_matrix(
            [[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]]
        )
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, wire_order=[0, 1], pauli=True)
        assert np.allclose(coeffs, [1.0, 0.5])
        assert terms == [[("Z", 0), ("Z", 1)], [("X", 0), ("I", 1)]]

    def test_reconstruction_matches_dense(self):
        h = _random_hermitian(2, seed=11)
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(h), pauli=True)
        assert np.allclose(_reconstruct(coeffs, terms, 2), h)

    def test_agrees_with_dense_implementation(self):
        h = _random_hermitian(2, seed=13)
        c_dense, t_dense = _generalized_pauli_decompose(h, pauli=True)
        c_sparse, t_sparse = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(h), pauli=True
        )
        dense_map = {tuple(t): c for c, t in zip(c_dense, t_dense)}
        sparse_map = {tuple(t): c for c, t in zip(c_sparse, t_sparse)}
        assert set(dense_map) == set(sparse_map)
        for key in dense_map:
            assert np.isclose(dense_map[key], sparse_map[key])

    def test_identity_matrix(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(2)), pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert terms == [[("I", 0)]]

    def test_zero_matrix_returns_empty(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((4, 4)), pauli=True)
        assert len(coeffs) == 0
        assert terms == []
        assert np.issubdtype(coeffs.dtype, np.complexfloating)

    def test_zero_matrix_operators(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((4, 4)))
        assert len(coeffs) == 0
        assert terms == []

    def test_single_pauli_terms(self):
        for char, mat in PAULI_MATS.items():
            coeffs, terms = _generalized_pauli_decompose_sparse(
                sps.csr_matrix(mat), pauli=True
            )
            assert np.allclose(coeffs, [1.0])
            assert terms == [[(char, 0)]]

    def test_two_qubit_pauli_word(self):
        sm = sps.csr_matrix(qp.matrix(qp.X(0) @ qp.Y(1)))
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert terms == [[("X", 0), ("Y", 1)]]

    def test_custom_wire_order(self):
        sm = sps.csr_matrix(qp.matrix(qp.Z(0) @ qp.X(1)))
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sm, wire_order=["a", "b"], pauli=True
        )
        assert terms == [[("Z", "a"), ("X", "b")]]

    def test_hide_identity(self):
        sm = sps.csr_matrix(qp.matrix(qp.X(1), wire_order=[0, 1]))
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, hide_identity=True, pauli=True)
        assert terms == [[("X", 1)]]
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, hide_identity=True)
        assert terms == [qp.X(1)]

    def test_hide_identity_keeps_pure_identity_term(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(np.eye(2)), hide_identity=True, pauli=True
        )
        assert terms == [[("I", 0)]]

    def test_padding_rectangular(self):
        sm = sps.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, padding=True, pauli=True)
        rec = _reconstruct(coeffs, terms, 1)
        assert np.allclose(rec, [[1.0, 2.0], [3.0, 4.0]])

    def test_padding_non_power_of_two(self):
        sm = sps.csr_matrix(np.eye(3))
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, padding=True, pauli=True)
        rec = _reconstruct(coeffs, terms, 2)
        assert np.allclose(rec[:3, :3], np.eye(3))
        assert np.allclose(rec[3, :], 0)

    def test_padding_empty_matrix(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix((0, 0)), padding=True, pauli=True
        )
        assert len(coeffs) == 0
        assert terms == []

    def test_empty_matrix_without_padding_raises(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0)))

    def test_non_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="The matrix should be square"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix((2, 4)))

    def test_non_power_of_two_without_padding_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(3)))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(4)), wire_order=[0])

    def test_duplicate_entries_are_summed(self):
        data = np.array([0.25, 0.25, 0.25, 0.25])
        rows = np.array([0, 0, 1, 1])
        cols = np.array([1, 1, 0, 0])
        sm = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, pauli=True)
        assert np.allclose(coeffs, [0.5])
        assert terms == [[("X", 0)]]

    def test_cancelling_duplicate_entries_are_removed(self):
        data = np.array([1.0, -1.0])
        rows = np.array([0, 0])
        cols = np.array([0, 0])
        sm = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, pauli=True)
        assert len(coeffs) == 0
        assert terms == []

    def test_explicit_stored_zeros_are_eliminated(self):
        sm = sps.csr_matrix(np.eye(2))
        sm[0, 1] = 0.0
        coeffs, terms = _generalized_pauli_decompose_sparse(sm, pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert terms == [[("I", 0)]]

    def test_accepts_other_sparse_formats(self):
        dense = _random_hermitian(2, seed=17)
        for fmt in (sps.csr_matrix, sps.csc_matrix, sps.coo_matrix, sps.lil_matrix):
            coeffs, terms = _generalized_pauli_decompose_sparse(fmt(dense), pauli=True)
            assert np.allclose(_reconstruct(coeffs, terms, 2), dense)

    def test_does_not_queue_operators(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        with qp.tape.QuantumTape() as tape:
            _generalized_pauli_decompose_sparse(sm)
        assert tape.operations == []

    def test_three_qubit_sparse_reconstruction(self):
        h = _random_hermitian(3, seed=19)
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(h), pauli=True)
        assert np.allclose(_reconstruct(coeffs, terms, 3), h)


# ---------------------------------------------------------------------------
# _validate_sparse_matrix_shape
# ---------------------------------------------------------------------------


class TestValidateSparseMatrixShape:
    def test_valid_shape(self):
        assert _validate_sparse_matrix_shape((8, 8)) is None

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            _validate_sparse_matrix_shape((0, 0))

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="The matrix should be square"):
            _validate_sparse_matrix_shape((2, 3))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_sparse_matrix_shape((6, 6))


# ---------------------------------------------------------------------------
# _check_hermitian_sparse
# ---------------------------------------------------------------------------


class TestCheckHermitianSparse:
    def test_hermitian_matrix_passes(self):
        h = sps.csr_matrix(np.array([[1, 1j], [-1j, 1]], dtype=complex))
        assert _check_hermitian_sparse(h) is None

    def test_real_symmetric_matrix_passes(self):
        h = sps.csr_matrix(np.array([[1.0, 2.0], [2.0, 3.0]]))
        assert _check_hermitian_sparse(h) is None

    def test_non_hermitian_raises(self):
        h = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]]))
        with pytest.raises(ValueError, match="The matrix is not Hermitian"):
            _check_hermitian_sparse(h)

    def test_error_message_contains_max_diff(self):
        h = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]]))
        with pytest.raises(ValueError, match="max diff: 2.0"):
            _check_hermitian_sparse(h)

    def test_small_numerical_asymmetry_is_tolerated(self):
        h = sps.csr_matrix(np.array([[1.0, 1e-10], [0.0, 1.0]]))
        assert _check_hermitian_sparse(h) is None

    def test_works_without_getH(self):
        class FakeMat:
            def __init__(self, m):
                self.m = m

            def transpose(self):
                return FakeMat(self.m.T)

            def conjugate(self):
                return FakeMat(self.m.conj())

            def __sub__(self, other):
                return FakeDiff(self.m - other.m)

        class FakeDiff:
            def __init__(self, m):
                self.m = m

            def eliminate_zeros(self):
                pass

            def count_nonzero(self):
                return int(np.count_nonzero(self.m))

            @property
            def data(self):
                return self.m[self.m != 0]

        _check_hermitian_sparse(FakeMat(np.array([[1, 1j], [-1j, 1]], dtype=complex)))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(FakeMat(np.array([[1, 2], [3, 4]], dtype=complex)))


# ---------------------------------------------------------------------------
# pauli_decompose
# ---------------------------------------------------------------------------


class TestPauliDecompose:
    def test_returns_linear_combination(self):
        res = pauli_decompose(HERMITIAN_2Q)
        assert isinstance(res, qp.ops.LinearCombination)
        assert np.allclose(qp.matrix(res), HERMITIAN_2Q)

    def test_expected_coefficients_and_ops(self):
        res = pauli_decompose(HERMITIAN_2Q)
        assert np.allclose(
            res.coeffs, [-1.0, -1.5, -0.5, -1.0, -1.5, -1.0, -0.5, 1.0, -0.5, -0.5]
        )
        assert res.ops[0] == qp.Identity(0) @ qp.Identity(1)
        assert res.ops[1] == qp.Identity(0) @ qp.X(1)
        assert res.ops[4] == qp.X(0) @ qp.Identity(1)

    def test_returns_pauli_sentence(self):
        res = pauli_decompose(HERMITIAN_2Q, pauli=True)
        assert isinstance(res, PauliSentence)
        expected = PauliSentence(
            {
                PauliWord({}): -1.0,
                PauliWord({1: "X"}): -1.5,
                PauliWord({1: "Y"}): -0.5,
                PauliWord({1: "Z"}): -1.0,
                PauliWord({0: "X"}): -1.5,
                PauliWord({0: "X", 1: "X"}): -1.0,
                PauliWord({0: "X", 1: "Z"}): -0.5,
                PauliWord({0: "Y", 1: "Y"}): 1.0,
                PauliWord({0: "Z", 1: "X"}): -0.5,
                PauliWord({0: "Z", 1: "Y"}): -0.5,
            }
        )
        assert res == expected

    def test_pauli_sentence_reconstruction(self):
        res = pauli_decompose(HERMITIAN_2Q, pauli=True)
        assert np.allclose(qp.matrix(res, wire_order=[0, 1]), HERMITIAN_2Q)

    def test_hide_identity(self):
        res = pauli_decompose(HERMITIAN_2Q, hide_identity=True)
        assert np.allclose(qp.matrix(res), HERMITIAN_2Q)
        assert res.ops[1] == qp.X(1)
        assert res.ops[4] == qp.X(0)

    def test_hide_identity_pauli(self):
        res = pauli_decompose(HERMITIAN_2Q, hide_identity=True, pauli=True)
        assert np.allclose(qp.matrix(res, wire_order=[0, 1]), HERMITIAN_2Q)
        assert PauliWord({1: "X"}) in res
        assert PauliWord({0: "X"}) in res

    def test_custom_wire_order(self):
        res = pauli_decompose(HERMITIAN_2Q, wire_order=["a", "b"])
        assert res.wires == qp.wires.Wires(["a", "b"])
        assert np.allclose(qp.matrix(res, wire_order=["a", "b"]), HERMITIAN_2Q)

    def test_custom_wire_order_pauli(self):
        res = pauli_decompose(HERMITIAN_2Q, wire_order=["a", "b"], pauli=True)
        assert PauliWord({"b": "X"}) in res
        assert np.allclose(qp.matrix(res, wire_order=["a", "b"]), HERMITIAN_2Q)

    def test_wire_order_as_tuple(self):
        res = pauli_decompose(HERMITIAN_2Q, wire_order=("a", "b"))
        assert res.wires == qp.wires.Wires(["a", "b"])

    def test_single_qubit(self):
        res = pauli_decompose(np.array([[1.0, 0.0], [0.0, -1.0]]))
        assert res == qp.Hamiltonian([1.0], [qp.Z(0)])
        res = pauli_decompose(np.array([[1.0, 0.0], [0.0, -1.0]]), pauli=True)
        assert res == PauliSentence({PauliWord({0: "Z"}): 1.0})

    def test_identity_matrix(self):
        res = pauli_decompose(np.eye(4))
        assert res == qp.Hamiltonian([1.0], [qp.Identity(0) @ qp.Identity(1)])

    def test_three_qubit_reconstruction(self):
        h = _random_hermitian(3, seed=23)
        res = pauli_decompose(h)
        assert np.allclose(qp.matrix(res), h)
        res_ps = pauli_decompose(h, pauli=True)
        assert np.allclose(qp.matrix(res_ps, wire_order=[0, 1, 2]), h)

    def test_coefficients_are_real_for_hermitian_input(self):
        h = _random_hermitian(2, seed=29)
        res = pauli_decompose(h)
        assert np.allclose(np.imag(res.coeffs), 0.0, atol=1e-10)
        res_ps = pauli_decompose(h, pauli=True)
        assert all(np.isclose(np.imag(c), 0.0, atol=1e-10) for c in res_ps.values())

    def test_non_hermitian_raises(self):
        with pytest.raises(ValueError, match="The matrix is not Hermitian"):
            pauli_decompose(np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_non_hermitian_check_disabled(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        res = pauli_decompose(matrix, check_hermitian=False)
        assert np.allclose(qp.matrix(res), matrix)
        assert np.iscomplexobj(res.coeffs)

    def test_non_hermitian_check_disabled_pauli(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        res = pauli_decompose(matrix, check_hermitian=False, pauli=True)
        assert np.allclose(qp.matrix(res, wire_order=[0]), matrix)

    def test_non_square_dense_raises(self):
        with pytest.raises(ValueError, match="should have shape"):
            pauli_decompose(np.ones((2, 3)))

    def test_non_power_of_two_dense_raises(self):
        with pytest.raises(ValueError, match="should have shape"):
            pauli_decompose(np.eye(3))

    def test_non_square_dense_check_hermitian_false_pads(self):
        matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        res = pauli_decompose(matrix, check_hermitian=False)
        rec = qp.matrix(res)
        assert rec.shape == (4, 4)
        assert np.allclose(rec[:2, :3], matrix)

    def test_non_power_of_two_dense_check_hermitian_false_pads(self):
        matrix = np.eye(3)
        res = pauli_decompose(matrix, check_hermitian=False)
        rec = qp.matrix(res)
        assert rec.shape == (4, 4)
        assert np.allclose(rec[:3, :3], matrix)

    def test_incompatible_wire_order_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            pauli_decompose(HERMITIAN_2Q, wire_order=["a"])

    def test_does_not_mutate_input(self):
        matrix = HERMITIAN_2Q.copy()
        pauli_decompose(matrix)
        assert np.array_equal(matrix, HERMITIAN_2Q)

    def test_no_queuing(self):
        with qp.tape.QuantumTape() as tape:
            pauli_decompose(HERMITIAN_2Q)
        assert tape.operations == []

    def test_autograd_input(self):
        from pennylane import numpy as pnp

        a = pnp.array([[1.0, 0.5], [0.5, -1.0]], requires_grad=True)
        res = pauli_decompose(a)
        assert np.allclose(qp.matrix(res), np.array([[1.0, 0.5], [0.5, -1.0]]))


class TestPauliDecomposeSparse:
    def test_returns_linear_combination(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        res = pauli_decompose(sm)
        assert isinstance(res, qp.ops.LinearCombination)
        assert np.allclose(qp.matrix(res), HERMITIAN_2Q)

    def test_returns_pauli_sentence(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        res = pauli_decompose(sm, pauli=True)
        assert isinstance(res, PauliSentence)
        assert np.allclose(qp.matrix(res, wire_order=[0, 1]), HERMITIAN_2Q)

    def test_docstring_example(self):
        sm = sps.csr_matrix(
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
        )
        res = pauli_decompose(sm)
        assert res == qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])

    def test_hide_identity(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        res = pauli_decompose(sm, hide_identity=True)
        assert np.allclose(qp.matrix(res), HERMITIAN_2Q)

    def test_custom_wire_order(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        res = pauli_decompose(sm, wire_order=["a", "b"])
        assert res.wires == qp.wires.Wires(["a", "b"])
        assert np.allclose(qp.matrix(res, wire_order=["a", "b"]), HERMITIAN_2Q)

    def test_zero_matrix(self):
        res = pauli_decompose(sps.csr_matrix((4, 4)))
        assert isinstance(res, qp.ops.LinearCombination)
        assert len(res.ops) == 0
        res_ps = pauli_decompose(sps.csr_matrix((4, 4)), pauli=True)
        assert isinstance(res_ps, PauliSentence)
        assert len(res_ps) == 0

    def test_non_hermitian_raises(self):
        sm = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]]))
        with pytest.raises(ValueError, match="The matrix is not Hermitian"):
            pauli_decompose(sm)

    def test_non_hermitian_check_disabled(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
        sm = sps.csr_matrix(matrix)
        res = pauli_decompose(sm, check_hermitian=False)
        assert np.allclose(qp.matrix(res), matrix)

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            pauli_decompose(sps.csr_matrix((0, 0)))

    def test_non_square_sparse_raises(self):
        with pytest.raises(ValueError, match="The matrix should be square"):
            pauli_decompose(sps.csr_matrix((2, 3)))

    def test_non_power_of_two_sparse_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            pauli_decompose(sps.csr_matrix(np.eye(3)))

    def test_incompatible_wire_order_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            pauli_decompose(sps.csr_matrix(np.eye(4)), wire_order=["a"])

    def test_matches_dense_decomposition(self):
        h = _random_hermitian(2, seed=31)
        lc_dense = pauli_decompose(h)
        lc_sparse = pauli_decompose(sps.csr_matrix(h))
        # term ordering differs between the dense and sparse routines
        dense_map = dict(zip(lc_dense.ops, lc_dense.coeffs))
        sparse_map = dict(zip(lc_sparse.ops, lc_sparse.coeffs))
        assert set(dense_map) == set(sparse_map)
        for op in dense_map:
            assert np.isclose(dense_map[op], sparse_map[op])
        assert np.allclose(qp.matrix(lc_sparse), h)

    def test_no_queuing(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        with qp.tape.QuantumTape() as tape:
            pauli_decompose(sm)
        assert tape.operations == []

    def test_sparse_array_supported(self):
        matrix = np.array([[1.0, 0.5], [0.5, -1.0]])
        res = pauli_decompose(sps.csr_array(matrix))
        assert np.allclose(qp.matrix(res), matrix)


# ---------------------------------------------------------------------------
# pauli_sentence
# ---------------------------------------------------------------------------


class TestPauliSentenceConversion:
    def test_pauli_word_input(self):
        pw = PauliWord({0: "X", 1: "Y"})
        res = pauli_sentence(pw)
        assert isinstance(res, PauliSentence)
        assert res == PauliSentence({pw: 1.0})

    def test_empty_pauli_word_input(self):
        pw = PauliWord({})
        assert pauli_sentence(pw) == PauliSentence({pw: 1.0})

    def test_pauli_sentence_returns_same_object(self):
        ps = PauliSentence({PauliWord({0: "X"}): 2.0})
        assert pauli_sentence(ps) is ps

    def test_operator_with_pauli_rep(self):
        op = qp.X(0) @ qp.Y(1)
        res = pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: "X", 1: "Y"}): 1.0})

    def test_identity_operator(self):
        res = pauli_sentence(qp.Identity(0))
        assert res == PauliSentence({PauliWord({}): 1.0})

    def test_pauli_x(self):
        assert pauli_sentence(qp.X(0)) == PauliSentence({PauliWord({0: "X"}): 1.0})

    def test_pauli_y(self):
        assert pauli_sentence(qp.Y(1)) == PauliSentence({PauliWord({1: "Y"}): 1.0})

    def test_pauli_z(self):
        assert pauli_sentence(qp.Z(2)) == PauliSentence({PauliWord({2: "Z"}): 1.0})

    def test_prod_operator(self):
        res = pauli_sentence(qp.prod(qp.X(0), qp.Y(1)))
        assert res == PauliSentence({PauliWord({0: "X", 1: "Y"}): 1.0})

    def test_prod_with_identity(self):
        res = pauli_sentence(qp.prod(qp.X(0), qp.Identity(1)))
        assert res == PauliSentence({PauliWord({0: "X"}): 1.0})

    def test_sprod_operator(self):
        res = pauli_sentence(2.0 * qp.X(0))
        assert res == PauliSentence({PauliWord({0: "X"}): 2.0})

    def test_sprod_of_prod(self):
        res = pauli_sentence(qp.prod(2.0 * qp.X(0), qp.Y(1)))
        assert res == PauliSentence({PauliWord({0: "X", 1: "Y"}): 2.0})

    def test_sum_operator(self):
        res = pauli_sentence(qp.X(0) + qp.Z(1))
        assert res == PauliSentence(
            {PauliWord({0: "X"}): 1.0, PauliWord({1: "Z"}): 1.0}
        )

    def test_sum_with_duplicate_terms(self):
        res = pauli_sentence(qp.X(0) + qp.X(0))
        assert res == PauliSentence({PauliWord({0: "X"}): 2.0})

    def test_hamiltonian_operator(self):
        h = qp.Hamiltonian([1.0, 2.0], [qp.X(0), qp.Z(1)])
        res = pauli_sentence(h)
        assert res == PauliSentence(
            {PauliWord({0: "X"}): 1.0, PauliWord({1: "Z"}): 2.0}
        )

    def test_hamiltonian_with_identity(self):
        h = qp.Hamiltonian([1.0], [qp.Identity(0)])
        assert pauli_sentence(h) == PauliSentence({PauliWord({}): 1.0})

    def test_non_pauli_operator_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.Hadamard(0))

    def test_non_pauli_sum_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.X(0) + qp.Hadamard(1))

    def test_non_pauli_prod_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.prod(qp.X(0), qp.Hadamard(1)))

    def test_non_pauli_sprod_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(2.0 * qp.Hadamard(0))

    def test_non_pauli_hamiltonian_raises(self):
        h = qp.Hamiltonian([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(h)

    def test_arbitrary_object_raises(self):
        # non-operator objects fail while probing the ``pauli_rep`` attribute
        with pytest.raises(AttributeError):
            pauli_sentence("not an operator")

    def test_three_qubit_product(self):
        res = pauli_sentence(qp.X(0) @ qp.Y(1) @ qp.Z(2))
        assert res == PauliSentence({PauliWord({0: "X", 1: "Y", 2: "Z"}): 1.0})


class TestPrivatePauliSentenceDispatch:
    def test_dispatch_pauli_x(self):
        assert _pauli_sentence(qp.X(0)) == PauliSentence({PauliWord({0: "X"}): 1.0})

    def test_dispatch_pauli_y(self):
        assert _pauli_sentence(qp.Y(0)) == PauliSentence({PauliWord({0: "Y"}): 1.0})

    def test_dispatch_pauli_z(self):
        assert _pauli_sentence(qp.Z(0)) == PauliSentence({PauliWord({0: "Z"}): 1.0})

    def test_dispatch_identity(self):
        assert _pauli_sentence(qp.Identity(0)) == PauliSentence({PauliWord({}): 1.0})

    def test_dispatch_prod(self):
        res = _pauli_sentence(qp.prod(qp.X(0), qp.Z(1)))
        assert res == PauliSentence({PauliWord({0: "X", 1: "Z"}): 1.0})

    def test_dispatch_sprod(self):
        res = _pauli_sentence(3.0 * qp.Z(1))
        assert res == PauliSentence({PauliWord({1: "Z"}): 3.0})

    def test_dispatch_linear_combination(self):
        lc = qp.Hamiltonian([1.0, 2.0], [qp.X(0), qp.Y(1)])
        res = _pauli_sentence(lc)
        assert res == PauliSentence(
            {PauliWord({0: "X"}): 1.0, PauliWord({1: "Y"}): 2.0}
        )

    def test_dispatch_sum(self):
        res = _pauli_sentence(qp.X(0) + qp.Y(1) + qp.Z(2))
        assert res == PauliSentence(
            {
                PauliWord({0: "X"}): 1.0,
                PauliWord({1: "Y"}): 1.0,
                PauliWord({2: "Z"}): 1.0,
            }
        )

    def test_dispatch_unsupported_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(qp.Hadamard(0))

    def test_dispatch_pauli_word_unsupported(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(PauliWord({0: "X"}))

    def test_dispatch_linear_combination_with_non_pauli_raises(self):
        lc = qp.Hamiltonian([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(lc)


# ---------------------------------------------------------------------------
# is_pauli_sentence
# ---------------------------------------------------------------------------


class TestIsPauliSentence:
    @pytest.mark.parametrize(
        "op",
        [
            qp.X(0),
            qp.Y(1),
            qp.Z(2),
            qp.Identity(0),
            qp.X(0) @ qp.Y(1),
            qp.X(0) + qp.Z(1),
            2.0 * qp.X(0),
            qp.Hamiltonian([1.0, 2.0], [qp.X(0), qp.Z(1)]),
            PauliSentence({PauliWord({0: "X"}): 1.0}),
            PauliWord({0: "X"}),
        ],
    )
    def test_true_for_pauli_representable(self, op):
        assert is_pauli_sentence(op) is True

    @pytest.mark.parametrize(
        "op",
        [
            qp.Hadamard(0),
            qp.X(0) + qp.Hadamard(1),
            qp.prod(qp.X(0), qp.Hadamard(1)),
            2.0 * qp.Hadamard(0),
            qp.Hamiltonian([1.0], [qp.Hadamard(0)]),
        ],
    )
    def test_false_for_non_pauli(self, op):
        assert is_pauli_sentence(op) is False

    def test_returns_bool(self):
        assert isinstance(is_pauli_sentence(qp.X(0)), bool)
        assert isinstance(is_pauli_sentence(qp.Hadamard(0)), bool)

    def test_object_without_pauli_rep_raises(self):
        with pytest.raises(AttributeError):
            is_pauli_sentence("not an operator")


# ---------------------------------------------------------------------------
# Cross-function invariants
# ---------------------------------------------------------------------------


class TestCrossFunctionInvariants:
    @pytest.mark.parametrize("num_qubits", [1, 2, 3])
    def test_dense_and_sparse_agree_on_hermitian_matrices(self, num_qubits):
        h = _random_hermitian(num_qubits, seed=100 + num_qubits)
        dense_ps = pauli_decompose(h, pauli=True)
        sparse_ps = pauli_decompose(sps.csr_matrix(h), pauli=True)
        assert np.allclose(qp.matrix(dense_ps, wire_order=list(range(num_qubits))), h)
        assert np.allclose(qp.matrix(sparse_ps, wire_order=list(range(num_qubits))), h)
        assert set(dense_ps.keys()) == set(sparse_ps.keys())
        for key in dense_ps:
            assert np.isclose(dense_ps[key], sparse_ps[key])

    def test_pauli_decompose_output_roundtrips_through_pauli_sentence(self):
        h = _random_hermitian(2, seed=41)
        lc = pauli_decompose(h)
        ps = pauli_sentence(lc)
        assert np.allclose(qp.matrix(ps, wire_order=[0, 1]), h)

    def test_pauli_sentence_of_decomposition_is_pauli_sentence(self):
        ps = pauli_decompose(HERMITIAN_2Q, pauli=True)
        assert is_pauli_sentence(ps)

    def test_full_pauli_basis_completeness(self):
        """Every 2-qubit Pauli word is recovered from its own matrix."""
        ops = {"I": qp.Identity, "X": qp.PauliX, "Y": qp.PauliY, "Z": qp.PauliZ}
        for chars in product("IXYZ", repeat=2):
            op = ops[chars[0]](0) @ ops[chars[1]](1)
            matrix = qp.matrix(op)
            coeffs, terms = _generalized_pauli_decompose(matrix, pauli=True)
            assert np.allclose(coeffs, [1.0])
            assert terms == [[(chars[0], 0), (chars[1], 1)]]

    def test_decomposition_of_linear_combination_of_paulis(self):
        op = 0.5 * qp.X(0) - 1.25 * (qp.Z(0) @ qp.Y(1)) + 2.0 * qp.Identity(0)
        matrix = qp.matrix(op)
        lc = pauli_decompose(matrix)
        assert np.allclose(lc.coeffs, [2.0, 0.5, -1.25])
        assert np.allclose(qp.matrix(lc), matrix)


# ---------------------------------------------------------------------------
# Additional edge cases and branch coverage
# ---------------------------------------------------------------------------


class TestAbstractBranch:
    """The ``is_abstract`` guard skips value-dependent filtering/validation."""

    def test_dense_decompose_keeps_zero_coefficients_when_abstract(self, monkeypatch):
        import pennylane.pauli.conversion as conv

        monkeypatch.setattr(conv, "is_abstract", lambda *a, **k: True)
        coeffs, terms = _generalized_pauli_decompose(np.eye(2), pauli=True)
        # all four Pauli words are retained, including the three zero coefficients
        assert len(coeffs) == 4
        assert terms == [[("I", 0)], [("X", 0)], [("Y", 0)], [("Z", 0)]]
        assert np.allclose(coeffs, [1.0, 0.0, 0.0, 0.0])

    def test_pauli_decompose_skips_hermitian_check_when_abstract(self, monkeypatch):
        import pennylane.pauli.conversion as conv

        monkeypatch.setattr(conv, "is_abstract", lambda *a, **k: True)
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        # no ValueError is raised even though the matrix is not Hermitian;
        # the imaginary parts are discarded afterwards, leaving the Hermitian part
        res = pauli_decompose(matrix)
        expected = 0.5 * (matrix + matrix.T)
        assert np.allclose(qp.matrix(res), expected)


class TestOneByOneMatrices:
    """1x1 matrices correspond to zero-qubit decompositions."""

    def test_sparse_pauli_true(self):
        res = pauli_decompose(sps.csr_matrix([[3.0]]), pauli=True)
        assert res == PauliSentence({PauliWord({}): 3.0})

    def test_sparse_pauli_false_raises(self):
        # the single empty term cannot be reduced into an operator
        with pytest.raises(TypeError):
            pauli_decompose(sps.csr_matrix([[3.0]]))

    def test_dense_raises(self):
        with pytest.raises(ValueError, match="need at least one array to stack"):
            pauli_decompose(np.array([[3.0]]))

    def test_sparse_wire_order_mismatch(self):
        with pytest.raises(ValueError, match="not compatible"):
            pauli_decompose(sps.csr_matrix([[3.0]]), wire_order=["a"], pauli=True)


class TestZeroDimensionEdgeCases:
    def test_sparse_padding_zero_rows(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix((0, 2)), padding=True, pauli=True
        )
        assert len(coeffs) == 0
        assert terms == []

    def test_sparse_padding_zero_cols(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix((2, 0)), padding=True, pauli=True
        )
        assert len(coeffs) == 0
        assert terms == []

    def test_dense_zero_matrix_raises(self):
        with pytest.raises(ValueError):
            _generalized_pauli_decompose(np.zeros((2, 2)))

    def test_dense_zero_matrix_pauli_decompose_raises(self):
        with pytest.raises(ValueError):
            pauli_decompose(np.zeros((2, 2)))


class TestFourQubitDecomposition:
    def test_dense_and_sparse_reconstruct_four_qubits(self):
        h = _random_hermitian(4, seed=53)
        lc_dense = pauli_decompose(h)
        lc_sparse = pauli_decompose(sps.csr_matrix(h))
        assert np.allclose(qp.matrix(lc_dense), h)
        assert np.allclose(qp.matrix(lc_sparse), h)
        assert len(lc_dense.ops) == 256
        assert len(lc_sparse.ops) == 256


class TestMixedWireLabels:
    def test_mixed_int_and_str_wires(self):
        h = _random_hermitian(2, seed=61)
        wires = ["a", 1]
        res = pauli_decompose(h, wire_order=wires)
        assert res.wires == qp.wires.Wires(wires)
        assert np.allclose(qp.matrix(res, wire_order=wires), h)

    def test_mixed_wires_pauli_sentence(self):
        h = _random_hermitian(2, seed=67)
        wires = ["a", 1]
        ps = pauli_decompose(h, wire_order=wires, pauli=True)
        assert np.allclose(qp.matrix(ps, wire_order=wires), h)

    def test_mixed_wires_sparse(self):
        h = _random_hermitian(2, seed=71)
        wires = ["a", 1]
        res = pauli_decompose(sps.csr_matrix(h), wire_order=wires)
        assert res.wires == qp.wires.Wires(wires)
        assert np.allclose(qp.matrix(res, wire_order=wires), h)


class TestMorePauliSentenceDispatch:
    def test_sprod_of_sum(self):
        res = _pauli_sentence(2.0 * (qp.X(0) + qp.Y(1)))
        assert res == PauliSentence(
            {PauliWord({0: "X"}): 2.0, PauliWord({1: "Y"}): 2.0}
        )

    def test_prod_of_sprods(self):
        res = _pauli_sentence(qp.prod(2.0 * qp.X(0), qp.Identity(1), 3.0 * qp.Z(2)))
        assert res == PauliSentence({PauliWord({0: "X", 2: "Z"}): 6.0})

    def test_prod_of_three_paulis(self):
        res = _pauli_sentence(qp.prod(qp.X(0), qp.Y(1), qp.Z(2)))
        assert res == PauliSentence({PauliWord({0: "X", 1: "Y", 2: "Z"}): 1.0})

    def test_pauli_sentence_returns_existing_pauli_rep(self):
        op = 2.0 * qp.X(0)
        assert pauli_sentence(op) is op.pauli_rep

    def test_pauli_sentence_of_linear_combination_returns_pauli_rep(self):
        lc = pauli_decompose(np.eye(4))
        assert pauli_sentence(lc) is lc.pauli_rep

    def test_pauli_sentence_of_pauli_sentence_identity(self):
        ps = pauli_decompose(np.eye(4), pauli=True)
        assert pauli_sentence(ps) is ps

    def test_sprod_does_not_mutate_cached_pauli_rep(self):
        lc = qp.X(0) + qp.Y(1)
        before = dict(lc.pauli_rep)
        scaled = _pauli_sentence(2.0 * lc)
        assert scaled == PauliSentence(
            {PauliWord({0: "X"}): 2.0, PauliWord({1: "Y"}): 2.0}
        )
        assert dict(lc.pauli_rep) == before


class TestSparseHideIdentityPauliDecompose:
    def test_hide_identity_pauli_sentence(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        res = pauli_decompose(sm, hide_identity=True, pauli=True)
        assert np.allclose(qp.matrix(res, wire_order=[0, 1]), HERMITIAN_2Q)
        assert PauliWord({1: "X"}) in res
        assert PauliWord({0: "X"}) in res

    def test_hide_identity_linear_combination_ops(self):
        sm = sps.csr_matrix(HERMITIAN_2Q)
        res = pauli_decompose(sm, hide_identity=True)
        assert all(len(op.wires) <= 2 for op in res.ops)
        assert any(len(op.wires) == 1 for op in res.ops)
        assert np.allclose(qp.matrix(res), HERMITIAN_2Q)


class TestDecompositionTermOrdering:
    def test_dense_terms_follow_product_order(self):
        """Dense decomposition iterates Pauli words in ``product('IXYZ', repeat=n)`` order."""
        coeffs, terms = _generalized_pauli_decompose(HERMITIAN_2Q, pauli=True)
        order = [("".join(c for c, _ in t)) for t in terms]
        expected = [
            "".join(p)
            for p in product("IXYZ", repeat=2)
            if "".join(p) in set(order)
        ]
        assert order == expected

    def test_sparse_terms_are_unique(self):
        h = _random_hermitian(2, seed=73)
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(h), pauli=True)
        keys = [tuple(t) for t in terms]
        assert len(keys) == len(set(keys))

    def test_no_duplicate_terms_in_pauli_sentence(self):
        h = _random_hermitian(2, seed=79)
        ps = pauli_decompose(h, pauli=True)
        assert len(ps) == len(list(ps.keys()))


class TestSparseOneByOneDetails:
    def test_sparse_one_by_one_pauli_true_has_empty_term(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix([[3.0]]), pauli=True
        )
        assert np.allclose(coeffs, [3.0])
        assert terms == [[]]

    def test_sparse_one_by_one_hide_identity(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix([[3.0]]), pauli=True, hide_identity=True
        )
        assert np.allclose(coeffs, [3.0])
        assert terms == [[]]

    def test_sparse_one_by_one_padding_is_noop(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix([[3.0]]), padding=True, pauli=True
        )
        assert np.allclose(coeffs, [3.0])
        assert terms == [[]]

    def test_dense_one_by_one_padding_true_still_raises(self):
        with pytest.raises(ValueError, match="need at least one array to stack"):
            _generalized_pauli_decompose(np.array([[3.0]]), padding=True, pauli=True)


class TestSparseShapeValidationPrecedesHermitianCheck:
    """Sparse inputs are shape-validated even when ``check_hermitian=False``."""

    def test_non_square_sparse_check_hermitian_false(self):
        with pytest.raises(ValueError, match="The matrix should be square"):
            pauli_decompose(sps.csr_matrix((2, 3)), check_hermitian=False)

    def test_non_power_of_two_sparse_check_hermitian_false(self):
        with pytest.raises(ValueError, match="power of 2"):
            pauli_decompose(sps.csr_matrix(np.eye(3)), check_hermitian=False)

    def test_empty_sparse_check_hermitian_false(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            pauli_decompose(sps.csr_matrix((0, 0)), check_hermitian=False)


class TestHermitianSparseStoredZeros:
    def test_stored_zeros_do_not_trigger_false_positive(self):
        h = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
        h[0, 1] = 0.0
        h[1, 0] = 0.0
        assert _check_hermitian_sparse(h) is None

    def test_antisymmetric_imaginary_part_raises(self):
        h = sps.csr_matrix(np.array([[1.0, 1j], [1j, 1.0]]))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(h)

    def test_hermitian_three_qubit_sparse_passes(self):
        h = _random_hermitian(3, seed=83)
        assert _check_hermitian_sparse(sps.csr_matrix(h)) is None

    def test_non_hermitian_three_qubit_sparse_raises(self):
        h = _random_hermitian(3, seed=89)
        h[0, 1] += 1.0
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(sps.csr_matrix(h))


class TestPauliDecomposeHermitianCheckOrder:
    def test_dense_shape_error_raised_before_hermitian_error(self):
        # a non-square matrix is not Hermitian either, but the shape error wins
        with pytest.raises(ValueError, match="should have shape"):
            pauli_decompose(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_dense_hermitian_check_uses_allclose_tolerance(self):
        h = np.array([[1.0, 0.5], [0.5, -1.0]]) + 1e-12 * np.array([[0.0, 1.0], [1.0, 0.0]])
        res = pauli_decompose(h)
        assert np.allclose(np.imag(res.coeffs), 0.0)
        assert np.allclose(qp.matrix(res), h, atol=1e-10)

    def test_complex_hermitian_with_imaginary_offdiagonals(self):
        h = np.array([[0.0, 1j], [-1j, 0.0]])
        res = pauli_decompose(h)
        # i|0><1| - i|1><0| = -Y
        assert np.allclose(res.coeffs, [-1.0])
        assert res.ops == [qp.PauliY(0)]

# === Segment 1 ===
from itertools import product
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _random_complex_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _random_hermitian_s1(d, seed=42):
    A = _random_complex_matrix(d, seed)
    return (A + A.conj().T) / 2

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _reconstruct_from_ps(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence on wires 0..n_qubits-1."""
    dim = 2 ** n_qubits
    mat = np.zeros((dim, dim), dtype=complex)
    for pw, coeff in ps.items():
        op = pw.operation(wire_order=range(n_qubits))
        mat += coeff * qp.matrix(op, wire_order=range(n_qubits))
    return mat

def _reconstruct_from_ham(ham, n_qubits):
    dim = 2 ** n_qubits
    mat = np.zeros((dim, dim), dtype=complex)
    for coeff, op in zip(ham.coeffs, ham.ops):
        mat += coeff * qp.matrix(op, wire_order=range(n_qubits))
    return mat

def test_qsc_r1_validate_inputs_square_power_of_two_s1_1():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_r1_validate_inputs_errors_s1_2():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_shape_errors_s1_3():
    _validate_sparse_matrix_shape((4, 4))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_check_hermitian_sparse_accepts_and_rejects_s1_4():
    H = _random_hermitian_s1(4, seed=7)
    _check_hermitian_sparse(sps.csr_matrix(H))
    A = _random_complex_matrix(4, seed=8)
    assert np.max(np.abs(A - A.conj().T)) > 0.001
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(A))

def test_qsc_r1_generalized_dense_complex_nonhermitian_s1_5():
    """[I4] + [O1]: general complex non-Hermitian matrix round-trips exactly."""
    A = _random_complex_matrix(4, seed=11)
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_dense_complex_1qubit_imaginary_parts_s1_6():
    """[PCV-COLLAPSED]: verify exact imaginary components of coefficients."""
    A = np.array([[0.3 + 0.7j, -0.2 + 0.5j], [0.4 - 0.1j, 0.9 - 0.6j]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    recon = _reconstruct_from_ps(ps, 1)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_generalized_dense_padding_rectangular_s1_7():
    """padding=True pads rectangular matrices to next power of 2."""
    A = np.array([[1.0 + 0.5j, 2.0], [3.0, 4.0 - 1j], [0.5, -0.5j]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True, padding=True)
    ps = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(coeffs, obs)})
    recon = _reconstruct_from_ps(ps, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :2] = A
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_sparse_complex_nonhermitian_s1_8():
    """[I4] + [O1]: sparse decomposition matches dense on complex non-Hermitian."""
    A = _random_complex_matrix(4, seed=19)
    A[0, 1] = 0
    A[2, 3] = 0
    S = sps.csr_matrix(A)
    coeffs_d, obs_d = _generalized_pauli_decompose(A, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(S, pauli=True)
    ps_d = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(coeffs_d, obs_d)})
    ps_s = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(coeffs_s, obs_s)})
    np.testing.assert_allclose(_reconstruct_from_ps(ps_s, 2), A, rtol=1e-06, atol=1e-07)
    for pw in set(ps_d) | set(ps_s):
        np.testing.assert_allclose(ps_d.get(pw, 0), ps_s.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_sparse_empty_after_elimination_s1_9():
    """A sparse matrix that becomes empty after eliminate_zeros still decomposes."""
    S = sps.csr_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(S, pauli=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_r1_pauli_decompose_hermitian_dense_hamiltonian_s1_10():
    """[I2] + [O1]: Hermitian complex density matrix -> Hamiltonian reconstruction."""
    rng = np.random.default_rng(23)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    ham = pauli_decompose(rho, check_hermitian=True)
    recon = _reconstruct_from_ham(ham, 2)
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)
    assert np.allclose(np.imag(ham.coeffs), 0, atol=1e-08)

def test_qsc_r1_pauli_decompose_hermitian_pauli_sentence_s1_11():
    rho = _random_hermitian_s1(4, seed=29)
    ps = pauli_decompose(rho, pauli=True, check_hermitian=True)
    assert isinstance(ps, PauliSentence)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_hermitian_s1_12():
    rho = _random_hermitian_s1(4, seed=31)
    S = sps.csr_matrix(rho)
    ham = pauli_decompose(S, check_hermitian=True)
    recon = _reconstruct_from_ham(ham, 2)
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_nonhermitian_raises_s1_13():
    A = _random_complex_matrix(4, seed=37)
    assert np.max(np.abs(A - A.conj().T)) > 0.001
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A, check_hermitian=True)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A), check_hermitian=True)

def test_qsc_r1_pauli_decompose_nonhermitian_allowed_s1_14():
    """check_hermitian=False allows complex non-Hermitian matrices."""
    A = _random_complex_matrix(4, seed=41)
    ham = pauli_decompose(A, check_hermitian=False)
    recon = _reconstruct_from_ham(ham, 2)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(ham.coeffs))) > 0.001

def test_qsc_r1_pauli_decompose_hide_identity_s1_15():
    rho = _random_hermitian_s1(4, seed=43)
    ham_full = pauli_decompose(rho, hide_identity=False)
    ham_hidden = pauli_decompose(rho, hide_identity=True)
    diff = _reconstruct_from_ham(ham_full, 2) - _reconstruct_from_ham(ham_hidden, 2)
    np.testing.assert_allclose(diff, np.eye(4) * diff[0, 0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_wire_order_s1_16():
    rho = _random_hermitian_s1(4, seed=47)
    ham = pauli_decompose(rho, wire_order=['q0', 'q1'])
    dim = 4
    mat = np.zeros((dim, dim), dtype=complex)
    for coeff, op in zip(ham.coeffs, ham.ops):
        mat += coeff * qp.matrix(op, wire_order=['q0', 'q1'])
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_rectangular_padding_s1_17():
    """Rectangular matrix with check_hermitian=False and padding."""
    A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex)
    ham = pauli_decompose(A, check_hermitian=False)
    recon = _reconstruct_from_ham(ham, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :2] = A
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_1qubit_exact_pauli_s1_18():
    """Exact known Pauli combination: 0.5*X + 0.3*Y - 0.2*Z + 0.7*I."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    H = 0.5 * X + 0.3 * Y - 0.2 * Z + 0.7 * I
    ps = pauli_decompose(H, pauli=True)
    expected = PauliSentence({PauliWord({0: 'X'}): 0.5, PauliWord({0: 'Y'}): 0.3, PauliWord({0: 'Z'}): -0.2, PauliWord({}): 0.7})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_pauli_word_s1_19():
    pw = PauliWord({0: 'X', 1: 'Y'})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[pw], 1.0)

def test_qsc_r1_pauli_sentence_identity_passthrough_s1_20():
    ps = PauliSentence({PauliWord({0: 'Z'}): 0.5})
    out = pauli_sentence(ps)
    assert out is ps

def test_qsc_r1_pauli_sentence_from_ops_s1_21():
    """[I6]: odd-Y Pauli strings and products."""
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliX(2))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y', 2: 'X'}): 1.0})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_sprod_complex_scalar_s1_22():
    """[PCV-COLLAPSED]: complex scalar in SProd propagates exactly."""
    scalar = 0.3 + 0.7j
    op = qp.s_prod(scalar, qp.PauliY(0))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'Y'}): scalar})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_sum_s1_23():
    op = qp.sum(qp.PauliX(0), qp.s_prod(0.5 + 0.2j, qp.PauliZ(1)))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 0.5 + 0.2j})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_linear_combination_s1_24():
    op = qp.ops.LinearCombination([0.4, 0.6j], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X'}): 0.4, PauliWord({1: 'Z'}): 0.6j})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_linear_combination_non_pauli_raises_s1_25():
    op = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_qsc_r1_pauli_sentence_unsupported_op_raises_s1_26():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.Hadamard(0))

def test_qsc_r1_pauli_sentence_identity_op_s1_27():
    ps = pauli_sentence(qp.Identity(0))
    expected = PauliSentence({PauliWord({}): 1.0})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_single_paulis_s1_28():
    for op_cls, label in [(qp.PauliX, 'X'), (qp.PauliY, 'Y'), (qp.PauliZ, 'Z')]:
        ps = pauli_sentence(op_cls(2))
        expected = PauliSentence({PauliWord({2: label}): 1.0})
        for pw in set(ps) | set(expected):
            np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_pauli_sentence_true_false_s1_29():
    assert is_pauli_sentence(qp.PauliX(0))
    assert is_pauli_sentence(qp.prod(qp.PauliX(0), qp.PauliY(1)))
    assert is_pauli_sentence(qp.sum(qp.PauliX(0), qp.PauliZ(1)))
    assert is_pauli_sentence(PauliSentence({PauliWord({0: 'X'}): 1.0}))
    assert not is_pauli_sentence(qp.Hadamard(0))
    assert not is_pauli_sentence(qp.RX(0.3, wires=0))

def test_qsc_r1_roundtrip_dense_sparse_hamiltonian_s1_30():
    """[O3] + [O4]: dense and sparse decompositions agree on Hermitian input."""
    rho = _random_hermitian_s1(4, seed=53)
    ham_d = pauli_decompose(rho, check_hermitian=True)
    ham_s = pauli_decompose(sps.csr_matrix(rho), check_hermitian=True)
    np.testing.assert_allclose(_reconstruct_from_ham(ham_d, 2), _reconstruct_from_ham(ham_s, 2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_unitary_conjugation_covariance_s1_31():
    """[O2]: Pauli decomposition of U rho U† equals conjugated decomposition."""
    rho = _random_hermitian_s1(4, seed=59)
    U = _random_unitary(4, seed=61)
    rho2 = U @ rho @ U.conj().T
    ps1 = pauli_decompose(rho, pauli=True)
    ps2 = pauli_decompose(rho2, pauli=True)
    np.testing.assert_allclose(_reconstruct_from_ps(ps2, 2), U @ _reconstruct_from_ps(ps1, 2) @ U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_s1_32():
    """[O3]: decomposition of A† is the adjoint of decomposition of A."""
    A = _random_complex_matrix(4, seed=67)
    ps_A = pauli_decompose(A, pauli=True, check_hermitian=False)
    ps_Ad = pauli_decompose(A.conj().T, pauli=True, check_hermitian=False)
    np.testing.assert_allclose(_reconstruct_from_ps(ps_Ad, 2), _reconstruct_from_ps(ps_A, 2).conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_odd_y_pauli_string_decomposition_s1_33():
    """[I6]: odd-Y Pauli string decomposes with exact imaginary coefficient."""
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    op = np.kron(X, Y)
    ps = pauli_decompose(op, pauli=True, check_hermitian=False)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y'}): 1.0})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_3qubit_complex_decomposition_s1_34():
    """[I4] + [O1]: 3-qubit (dim 8) complex non-Hermitian decomposition."""
    A = _random_complex_matrix(8, seed=71)
    ps = pauli_decompose(A, pauli=True, check_hermitian=False)
    recon = _reconstruct_from_ps(ps, 3)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3qubit_sparse_complex_decomposition_s1_35():
    A = _random_complex_matrix(8, seed=73)
    A[0, 1] = 0
    A[3, 5] = 0
    A[6, 7] = 0
    S = sps.csr_matrix(A)
    ps = pauli_decompose(S, pauli=True, check_hermitian=False)
    recon = _reconstruct_from_ps(ps, 3)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_identity_only_s1_36():
    """Identity matrix decomposes to a single identity term."""
    I4 = np.eye(4, dtype=complex)
    ps = pauli_decompose(I4, pauli=True)
    expected = PauliSentence({PauliWord({}): 1.0})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_zero_sparse_s1_37():
    S = sps.csr_matrix((4, 4), dtype=complex)
    ps = pauli_decompose(S, pauli=True)
    assert len(ps) == 0

def test_qsc_r1_sparse_1x1_padding_s1_38():
    A = sps.csr_matrix(np.array([[2.5 + 1j]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(A, pauli=True, padding=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 2.5 + 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hamiltonian_ops_are_observables_s1_39():
    """Returned Hamiltonian ops should be valid observables."""
    rho = _random_hermitian_s1(4, seed=79)
    ham = pauli_decompose(rho, check_hermitian=True)
    assert isinstance(ham, qp.Hamiltonian)
    for op in ham.ops:
        assert qp.pauli.is_pauli_word(op) or isinstance(op, qp.Identity)

def test_qsc_r1_pauli_decompose_pauli_sentence_type_s1_40():
    rho = _random_hermitian_s1(4, seed=83)
    ps = pauli_decompose(rho, pauli=True)
    assert isinstance(ps, PauliSentence)
    for pw in ps:
        assert isinstance(pw, PauliWord)

def test_qsc_r1_pauli_sentence_prod_with_complex_sprod_s1_41():
    """[I6] + [PCV-COLLAPSED]: product of SProd with complex scalar and Pauli."""
    scalar = 0.2 - 0.9j
    op = qp.prod(qp.s_prod(scalar, qp.PauliX(0)), qp.PauliY(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y'}): scalar})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_sum_of_products_s1_42():
    op = qp.sum(qp.prod(qp.PauliX(0), qp.PauliZ(1)), qp.s_prod(0.5j, qp.prod(qp.PauliY(0), qp.PauliY(1))))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 1.0, PauliWord({0: 'Y', 1: 'Y'}): 0.5j})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_imaginary_offdiag_s1_43():
    """[I2]: Hermitian matrix with purely imaginary off-diagonals (Y-like)."""
    H = np.array([[0.5, 0.3j], [-0.3j, -0.5]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    expected = PauliSentence({PauliWord({0: 'Y'}): -0.3, PauliWord({0: 'Z'}): 0.5})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_2qubit_entangled_hamiltonian_s1_44():
    """[I1] + [O1]: entangled state projector decomposed exactly."""
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    ps = pauli_decompose(rho, pauli=True)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(recon), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_3qubit_hermitian_s1_45():
    """[I2] + [O1]: 3-qubit Hermitian matrix decomposition."""
    H = _random_hermitian_s1(8, seed=89)
    ps = pauli_decompose(H, pauli=True)
    recon = _reconstruct_from_ps(ps, 3)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_3qubit_sparse_hermitian_s1_46():
    H = _random_hermitian_s1(8, seed=97)
    H[0, 1] = 0
    H[1, 0] = 0
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True)
    recon = _reconstruct_from_ps(ps, 3)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_non_square_raises_s1_47():
    S = sps.csr_matrix((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(S, check_hermitian=False)

def test_qsc_r1_pauli_decompose_sparse_non_power_of_two_raises_s1_48():
    S = sps.csr_matrix((6, 6), dtype=complex)
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(S, check_hermitian=False)

def test_qsc_r1_pauli_decompose_sparse_empty_raises_s1_49():
    S = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(S, check_hermitian=False)

def test_qsc_r1_pauli_decompose_wire_order_mismatch_raises_s1_50():
    rho = _random_hermitian_s1(4, seed=101)
    with pytest.raises(ValueError, match='number of wires'):
        pauli_decompose(rho, wire_order=[0])

def test_qsc_r1_pauli_decompose_hermitian_tolerance_s1_51():
    """Slightly non-Hermitian within tolerance should pass."""
    H = _random_hermitian_s1(4, seed=103)
    H[0, 1] += 1e-10
    ham = pauli_decompose(H, check_hermitian=True)
    assert isinstance(ham, qp.Hamiltonian)

def test_qsc_r1_pauli_decompose_hermitian_just_outside_tolerance_s1_52():
    """Non-Hermitian beyond tolerance should raise."""
    H = _random_hermitian_s1(4, seed=107)
    H[0, 1] += 0.001
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r1_pauli_sentence_from_hamiltonian_s1_53():
    """Hamiltonian with Pauli terms converts to PauliSentence."""
    H = qp.Hamiltonian([0.5, 0.3j], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(H)
    expected = PauliSentence({PauliWord({0: 'X'}): 0.5, PauliWord({1: 'Z'}): 0.3j})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_hamiltonian_non_pauli_raises_s1_54():
    H = qp.Hamiltonian([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(H)

def test_qsc_r1_pauli_decompose_roundtrip_pauli_sentence_to_hamiltonian_s1_55():
    """[O3]: pauli_decompose -> PauliSentence -> Hamiltonian -> matrix round-trip."""
    rho = _random_hermitian_s1(4, seed=109)
    ps = pauli_decompose(rho, pauli=True)
    ham = qp.Hamiltonian([c for c in ps.values()], [pw.operation(wire_order=range(2)) for pw in ps])
    recon = _reconstruct_from_ham(ham, 2)
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_dense_pauli_false_returns_ops_s1_56():
    """pauli=False returns operator objects, not wire-label tuples."""
    A = _random_complex_matrix(4, seed=113)
    coeffs, obs = _generalized_pauli_decompose(A, pauli=False)
    assert len(coeffs) == len(obs)
    for op in obs:
        assert isinstance(op, qp.operation.Operator)

def test_qsc_r1_generalized_sparse_pauli_false_returns_ops_s1_57():
    A = _random_complex_matrix(4, seed=127)
    S = sps.csr_matrix(A)
    coeffs, obs = _generalized_pauli_decompose_sparse(S, pauli=False)
    assert len(coeffs) == len(obs)
    for op in obs:
        assert isinstance(op, qp.operation.Operator)

def test_qsc_r1_pauli_decompose_1qubit_sparse_s1_58():
    H = np.array([[0.5, 0.3j], [-0.3j, -0.5]], dtype=complex)
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True)
    expected = PauliSentence({PauliWord({0: 'Y'}): -0.3, PauliWord({0: 'Z'}): 0.5})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_2qubit_known_operator_s1_59():
    """Exact 2-qubit operator: X⊗Z + 0.5*Y⊗I."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(X, Z) + 0.5 * np.kron(Y, I)
    ps = pauli_decompose(op, pauli=True, check_hermitian=False)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 1.0, PauliWord({0: 'Y'}): 0.5})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_2qubit_known_operator_sparse_s1_60():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(X, Z) + 0.5 * np.kron(Y, I)
    S = sps.csr_matrix(op)
    ps = pauli_decompose(S, pauli=True, check_hermitian=False)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 1.0, PauliWord({0: 'Y'}): 0.5})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_3qubit_known_operator_s1_61():
    """3-qubit operator with odd-Y string."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    ps = pauli_decompose(op, pauli=True, check_hermitian=False)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y', 2: 'Z'}): 1.0, PauliWord({2: 'X'}): 0.25})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_3qubit_known_operator_sparse_s1_62():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    S = sps.csr_matrix(op)
    ps = pauli_decompose(S, pauli=True, check_hermitian=False)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y', 2: 'Z'}): 1.0, PauliWord({2: 'X'}): 0.25})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_s1_63():
    """Hermitian 3-qubit operator with odd-Y string."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    ps = pauli_decompose(op, pauli=True, check_hermitian=True)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y', 2: 'Z'}): 1.0, PauliWord({2: 'X'}): 0.25})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_sparse_s1_64():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    S = sps.csr_matrix(op)
    ps = pauli_decompose(S, pauli=True, check_hermitian=True)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y', 2: 'Z'}): 1.0, PauliWord({2: 'X'}): 0.25})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_hamiltonian_s1_65():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    ham = pauli_decompose(op, check_hermitian=True)
    recon = _reconstruct_from_ham(ham, 3)
    np.testing.assert_allclose(recon, op, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_hamiltonian_sparse_s1_66():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    S = sps.csr_matrix(op)
    ham = pauli_decompose(S, check_hermitian=True)
    recon = _reconstruct_from_ham(ham, 3)
    np.testing.assert_allclose(recon, op, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_hamiltonian_wire_order_s1_67():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    ham = pauli_decompose(op, check_hermitian=True, wire_order=['a', 'b', 'c'])
    dim = 8
    mat = np.zeros((dim, dim), dtype=complex)
    for coeff, o in zip(ham.coeffs, ham.ops):
        mat += coeff * qp.matrix(o, wire_order=['a', 'b', 'c'])
    np.testing.assert_allclose(mat, op, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_hamiltonian_wire_order_sparse_s1_68():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    S = sps.csr_matrix(op)
    ham = pauli_decompose(S, check_hermitian=True, wire_order=['a', 'b', 'c'])
    dim = 8
    mat = np.zeros((dim, dim), dtype=complex)
    for coeff, o in zip(ham.coeffs, ham.ops):
        mat += coeff * qp.matrix(o, wire_order=['a', 'b', 'c'])
    np.testing.assert_allclose(mat, op, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_hamiltonian_wire_order_pauli_s1_69():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    ps = pauli_decompose(op, pauli=True, check_hermitian=True, wire_order=['a', 'b', 'c'])
    expected = PauliSentence({PauliWord({'a': 'X', 'b': 'Y', 'c': 'Z'}): 1.0, PauliWord({'c': 'X'}): 0.25})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_3qubit_known_hamiltonian_wire_order_pauli_sparse_s1_70():
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    op = np.kron(np.kron(X, Y), Z) + 0.25 * np.kron(np.kron(I, I), X)
    S = sps.csr_matrix(op)
    ps = pauli_decompose(S, pauli=True, check_hermitian=True, wire_order=['a', 'b', 'c'])
    expected = PauliSentence({PauliWord({'a': 'X', 'b': 'Y', 'c': 'Z'}): 1.0, PauliWord({'c': 'X'}): 0.25})
    for pw in set(ps) | set(expected):
        np.testing.assert_allclose(ps.get(pw, 0), expected.get(pw, 0), rtol=1e-06, atol=1e-07)

# === Segment 2 ===
from itertools import product
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _pauli_matrix(word):
    """Explicit dense matrix for a Pauli word string (little-endian wire order)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_coeffs_obs(coeffs, obs):
    """Reconstruct dense matrix from (coeffs, obs) returned by generalized decompose."""
    d = None
    total = None
    for c, o in zip(coeffs, obs):
        if isinstance(o, list):
            n = max((w for _, w in o)) + 1
            word = ['I'] * n
            for ch, w in o:
                word[w] = ch
            mat = _pauli_matrix(''.join(word))
        else:
            mat = qp.matrix(o)
        if total is None:
            total = np.zeros_like(mat, dtype=complex)
        total = total + complex(c) * mat
    return total

def _random_complex_matrix_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _random_hermitian_s2(d, seed=42):
    A = _random_complex_matrix_s2(d, seed)
    return (A + A.conj().T) / 2

def test_qsc_r2_validate_inputs_non_power_of_two_raises_s2_1():
    """Line 58: non-power-of-two square dimension must raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5), is_sparse=True)

def test_qsc_r2_validate_inputs_valid_powers_of_two_s2_2():
    """Valid power-of-two shapes return (num_qubits, wire_order)."""
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']
    n, wires = _validate_and_normalize_decomposition_inputs((1, 1))
    assert n == 0
    assert list(wires) == []

def test_qsc_r2_validate_inputs_wire_order_mismatch_s2_3():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r2_validate_sparse_shape_non_power_of_two_raises_s2_4():
    """Line 397: non-power-of-two sparse shape must raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((5, 5))

def test_qsc_r2_validate_sparse_shape_valid_and_other_errors_s2_5():
    assert _validate_sparse_matrix_shape((4, 4)) is None
    assert _validate_sparse_matrix_shape((8, 8)) is None
    assert _validate_sparse_matrix_shape((1, 1)) is None
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r2_pauli_decompose_sparse_non_power_of_two_raises_s2_6():
    """End-to-end: sparse non-power-of-two matrix triggers line 397 via pauli_decompose."""
    H = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_qsc_r2_dense_vs_sparse_decomposition_agreement_s2_7():
    """[O4] Dense and sparse generalized decompositions must agree on the same matrix."""
    M = _random_complex_matrix_s2(4, seed=7)
    coeffs_d, obs_d = _generalized_pauli_decompose(M, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), pauli=True)
    ps_d = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_d, obs_d)})
    ps_s = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_s, obs_s)})
    rec_d = _reconstruct_from_coeffs_obs(coeffs_d, obs_d)
    rec_s = _reconstruct_from_coeffs_obs(coeffs_s, obs_s)
    np.testing.assert_allclose(rec_d, M, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_s, M, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_d, rec_s, rtol=1e-06, atol=1e-07)
    for pw in set(ps_d) | set(ps_s):
        np.testing.assert_allclose(ps_d.get(pw, 0), ps_s.get(pw, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_hermitian_roundtrip_s2_8():
    """[O4] Sparse Hermitian decomposition reconstructs the matrix."""
    H = _random_hermitian_s2(4, seed=13)
    H_sparse = sps.csr_matrix(H)
    lc = pauli_decompose(H_sparse, pauli=False)
    mat = qp.matrix(lc)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s2_9():
    M = _random_complex_matrix_s2(4, seed=17)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(M)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(M))

def test_qsc_r2_check_hermitian_sparse_contracts_s2_10():
    H = _random_hermitian_s2(4, seed=19)
    assert _check_hermitian_sparse(sps.csr_matrix(H)) is None
    M = _random_complex_matrix_s2(4, seed=23)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(M))

def test_qsc_r2_wire_order_mapping_s2_11():
    """wire_order must be reflected in the returned observables."""
    H = _random_hermitian_s2(4, seed=31)
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=['a', 'b'], pauli=True)
    wires_used = set()
    for term in obs:
        for _, w in term:
            wires_used.add(w)
    assert wires_used.issubset({'a', 'b'})
    assert 'a' in wires_used or 'b' in wires_used

def test_qsc_r2_padding_rectangular_dense_s2_12():
    """padding=True allows rectangular matrices to be decomposed."""
    M = _random_complex_matrix_s2(3, seed=37)
    coeffs, obs = _generalized_pauli_decompose(M, padding=True, pauli=True)
    rec = _reconstruct_from_coeffs_obs(coeffs, obs)
    assert rec.shape == (4, 4)
    np.testing.assert_allclose(rec[:3, :3], M, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec[3, :], 0, atol=1e-07)
    np.testing.assert_allclose(rec[:, 3], 0, atol=1e-07)

def test_qsc_r2_padding_rectangular_sparse_s2_13():
    M = _random_complex_matrix_s2(3, seed=41)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), padding=True, pauli=True)
    rec = _reconstruct_from_coeffs_obs(coeffs, obs)
    assert rec.shape == (4, 4)
    np.testing.assert_allclose(rec[:3, :3], M, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_conversions_s2_14():
    """pauli_sentence / is_pauli_sentence on various operator types."""
    pw = PauliWord({0: 'X', 1: 'Y'})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0
    ps_in = PauliSentence({pw: 2.0})
    assert pauli_sentence(ps_in) is ps_in
    x = qp.PauliX(0)
    assert is_pauli_sentence(x) is True
    ps_x = pauli_sentence(x)
    assert ps_x[PauliWord({0: 'X'})] == 1.0
    sp = 3.0 * qp.PauliZ(1)
    ps_sp = pauli_sentence(sp)
    assert ps_sp[PauliWord({1: 'Z'})] == 3.0
    prod = qp.PauliX(0) @ qp.PauliY(1)
    ps_prod = pauli_sentence(prod)
    assert ps_prod[PauliWord({0: 'X', 1: 'Y'})] == 1.0
    s = qp.PauliX(0) + 2.0 * qp.PauliZ(1)
    ps_sum = pauli_sentence(s)
    assert ps_sum[PauliWord({0: 'X'})] == 1.0
    assert ps_sum[PauliWord({1: 'Z'})] == 2.0

def test_qsc_r2_pauli_sentence_invalid_raises_s2_15():
    """Non-Pauli linear combination must raise ValueError."""
    lc = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(lc)

def test_qsc_r2_pauli_decompose_identity_and_single_qubit_s2_16():
    """Exact decomposition of known Pauli operators."""
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ps = pauli_decompose(Z, pauli=True)
    assert ps[PauliWord({0: 'Z'})] == pytest.approx(1.0, abs=1e-07)
    assert len(ps) == 1
    XY = _pauli_matrix('XY')
    ps2 = pauli_decompose(XY, pauli=True)
    assert ps2[PauliWord({0: 'X', 1: 'Y'})] == pytest.approx(1.0, abs=1e-07)
    assert len(ps2) == 1

def test_qsc_r2_pauli_decompose_odd_y_phase_s2_17():
    """[I6] Odd number of Y factors must produce correct imaginary coefficient."""
    Y = _pauli_matrix('Y')
    ps = pauli_decompose(Y, pauli=True)
    assert ps[PauliWord({0: 'Y'})] == pytest.approx(1.0, abs=1e-07)
    XYX = _pauli_matrix('XYX')
    ps2 = pauli_decompose(XYX, pauli=True)
    assert ps2[PauliWord({0: 'X', 1: 'Y', 2: 'X'})] == pytest.approx(1.0, abs=1e-07)

def test_qsc_r2_pauli_decompose_hermitian_imaginary_part_zero_s2_18():
    """check_hermitian=True must return real coefficients."""
    H = _random_hermitian_s2(4, seed=43)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    ps = pauli_decompose(H, pauli=True)
    for c in ps.values():
        assert np.isreal(c) or abs(np.imag(c)) < 1e-07

def test_qsc_r2_pauli_decompose_empty_sparse_raises_s2_19():
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H)

def test_qsc_r2_pauli_decompose_rectangular_sparse_raises_s2_20():
    H = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H)

def test_qsc_r2_generalized_decompose_sparse_zero_matrix_s2_21():
    Z = sps.csr_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(Z, pauli=True)
    assert len(coeffs) == 0 or np.allclose(coeffs, 0, atol=1e-07)

def test_qsc_r2_pauli_decompose_linear_combination_type_s2_22():
    """pauli=False returns a Hamiltonian/LinearCombination with correct matrix."""
    H = _random_hermitian_s2(4, seed=47)
    lc = pauli_decompose(H, pauli=False)
    assert isinstance(lc, (qp.Hamiltonian, qp.ops.LinearCombination))
    np.testing.assert_allclose(qp.matrix(lc), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_check_hermitian_false_s2_23():
    """check_hermitian=False allows non-Hermitian matrices."""
    M = _random_complex_matrix_s2(4, seed=53)
    lc = pauli_decompose(M, check_hermitian=False, pauli=False)
    np.testing.assert_allclose(qp.matrix(lc), M, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_identity_s2_24():
    """Identity operator maps to empty PauliWord with coefficient 1."""
    ps = pauli_sentence(qp.Identity(0))
    assert ps[PauliWord({})] == 1.0

def test_qsc_r2_pauli_sentence_y_and_z_s2_25():
    ps_y = pauli_sentence(qp.PauliY(2))
    assert ps_y[PauliWord({2: 'Y'})] == 1.0
    ps_z = pauli_sentence(qp.PauliZ(3))
    assert ps_z[PauliWord({3: 'Z'})] == 1.0

def test_qsc_r2_is_pauli_sentence_false_for_non_pauli_s2_26():
    """is_pauli_sentence returns False for non-Pauli operators."""
    assert is_pauli_sentence(qp.Hadamard(0)) is False
    assert is_pauli_sentence(qp.RX(0.5, 0)) is False

def test_qsc_r2_sparse_decompose_eliminates_zeros_s2_27():
    """Sparse decomposition with explicit zeros should still reconstruct correctly."""
    H = _random_hermitian_s2(4, seed=59)
    H_sparse = sps.csr_matrix(H)
    H_sparse = H_sparse + sps.csr_matrix((4, 4), dtype=complex)
    lc = pauli_decompose(H_sparse, pauli=False)
    np.testing.assert_allclose(qp.matrix(lc), H, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
from itertools import product
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _pauli_matrix_s3(word):
    """Explicit dense matrix for a Pauli word string (little-endian wire order)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_coeffs_obs_s3(coeffs, obs):
    """Reconstruct dense matrix from (coeffs, obs) returned by generalized decompose.

    Handles both list-of-(char, wire) representations and operator objects, and
    infers the total number of wires from the largest wire index / operator size.
    """
    n_wires = 0
    for o in obs:
        if isinstance(o, list):
            if len(o) > 0:
                n_wires = max(n_wires, max((w for _, w in o)) + 1)
        else:
            n_wires = max(n_wires, len(o.wires))
    total = np.zeros((2 ** n_wires, 2 ** n_wires), dtype=complex)
    for c, o in zip(coeffs, obs):
        if isinstance(o, list):
            word = ['I'] * n_wires
            for ch, w in o:
                word[w] = ch
            mat = _pauli_matrix_s3(''.join(word))
        else:
            mat = qp.matrix(o)
            if mat.shape[0] < total.shape[0]:
                pad = total.shape[0] // mat.shape[0]
                mat = np.kron(np.eye(pad, dtype=complex), mat)
        total = total + complex(c) * mat
    return total

def _random_complex_matrix_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _random_hermitian_s3(d, seed=42):
    A = _random_complex_matrix_s3(d, seed)
    return (A + A.conj().T) / 2

def test_qsc_r2_hide_identity_removes_identity_term_s3_1():
    """hide_identity=True must drop the all-identity term but preserve reconstruction."""
    H = _random_hermitian_s3(4, seed=29)
    coeffs_full, obs_full = _generalized_pauli_decompose(H, hide_identity=False, pauli=True)
    coeffs_hidden, obs_hidden = _generalized_pauli_decompose(H, hide_identity=True, pauli=True)
    rec_full = _reconstruct_from_coeffs_obs_s3(coeffs_full, obs_full)
    np.testing.assert_allclose(rec_full, H, rtol=1e-06, atol=1e-07)
    rec_hidden = _reconstruct_from_coeffs_obs_s3(coeffs_hidden, obs_hidden)
    diff = H - rec_hidden
    np.testing.assert_allclose(diff, np.trace(diff) / 4 * np.eye(4), rtol=1e-06, atol=1e-07)
