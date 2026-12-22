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
