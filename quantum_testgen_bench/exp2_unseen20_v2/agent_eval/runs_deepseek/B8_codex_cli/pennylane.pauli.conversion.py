"""Comprehensive, deterministic pytest suite for ``pennylane.pauli.conversion``.

All symbols are imported from the real installed package
``pennylane.pauli.conversion`` (never from ``target_source_readonly``).
"""

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp
from pennylane.ops import Identity, LinearCombination
from pennylane.ops.op_math import Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z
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


# --------------------------------------------------------------------------- #
# Shared fixtures / helpers
# --------------------------------------------------------------------------- #
# A 2-qubit Hermitian matrix used across multiple tests (matches the docstring).
A2 = np.array(
    [
        [-2, -2 + 1j, -2, -2],
        [-2 - 1j, 0, 0, -1],
        [-2, 0, -2, -1],
        [-2, -1, -1, 0],
    ]
)

# Original (non-Hermitian) docstring matrix, used to check pure-algebra output.
A2_NH = np.array(
    [
        [-2, -2 + 1j, -2, -2],
        [-2 - 1j, 0, 0, -1],
        [-2, 0, -2, -1],
        [-2, -1, -1, 1j],
    ]
)


def _random_hermitian(n, seed=1234):
    """Deterministic random Hermitian matrix of size 2**n."""
    rng = np.random.default_rng(seed)
    dim = 2**n
    m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return m + m.conj().T


def _dense_reconstruct(A):
    """Reconstruct a Hermitian matrix from its LinearCombination decomposition."""
    return qp.matrix(pauli_decompose(A))


# --------------------------------------------------------------------------- #
# _validate_and_normalize_decomposition_inputs
# --------------------------------------------------------------------------- #
class TestValidateAndNormalize:
    def test_square_power_of_two_default_wires(self):
        n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
        assert n == 2
        assert list(wires) == [0, 1]

    def test_single_qubit(self):
        n, wires = _validate_and_normalize_decomposition_inputs((2, 2))
        assert n == 1
        assert list(wires) == [0]

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _validate_and_normalize_decomposition_inputs((2, 4))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_and_normalize_decomposition_inputs((3, 3))

    def test_wire_order_wrong_length_raises(self):
        with pytest.raises(ValueError, match="not compatible with the number of qubits"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])

    def test_wire_order_accepted(self):
        n, wires = _validate_and_normalize_decomposition_inputs(
            (4, 4), wire_order=["a", "b"]
        )
        assert n == 2
        assert wires == ["a", "b"]

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)



# --------------------------------------------------------------------------- #
# _validate_sparse_matrix_shape
# --------------------------------------------------------------------------- #
class TestValidateSparseMatrixShape:
    def test_empty_raises(self):
        with pytest.raises(ValueError, match="Cannot decompose an empty matrix"):
            _validate_sparse_matrix_shape((0, 0))

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _validate_sparse_matrix_shape((2, 3))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_sparse_matrix_shape((5, 5))

    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_valid_shapes(self, size):
        # Should not raise.
        _validate_sparse_matrix_shape((size, size))


# --------------------------------------------------------------------------- #
# _check_hermitian_sparse
# --------------------------------------------------------------------------- #
class TestCheckHermitianSparse:
    def test_hermitian_passes(self):
        H = sps.csr_matrix(A2)
        _check_hermitian_sparse(H)  # no raise

    def test_non_hermitian_raises(self):
        H = sps.csr_matrix([[0, 1], [0, 0]])
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(H)

    def test_works_for_multiple_formats(self):
        for fmt in ("csr", "csc", "coo", "lil", "dok"):
            H = sps.csr_matrix(A2).asformat(fmt)
            _check_hermitian_sparse(H)  # no raise for Hermitian input

    def test_non_hermitian_offdiagonal(self):
        H = sps.csr_matrix([[1, 2j], [2j, 0]])  # conj of (0,1) is -2j != 2j
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(H)


# --------------------------------------------------------------------------- #
# _generalized_pauli_decompose (dense)
# --------------------------------------------------------------------------- #
class TestGeneralizedPauliDecompose:
    def test_returns_tuple(self):
        coeffs, obs = _generalized_pauli_decompose(A2)
        assert isinstance(coeffs, np.ndarray)
        assert isinstance(obs, list)
        assert len(coeffs) == len(obs)

    def test_docstring_coefficients(self):
        coeffs, _ = _generalized_pauli_decompose(A2_NH)
        expected = np.array(
            [
                -1 + 0.25j,
                -1.5 + 0j,
                -0.5 + 0j,
                -1 - 0.25j,
                -1.5 + 0j,
                -1 + 0j,
                -0.5 + 0j,
                1 - 0j,
                0 - 0.25j,
                -0.5 + 0j,
                -0.5 + 0j,
                0 + 0.25j,
            ]
        )
        assert np.allclose(coeffs, expected)

    def test_docstring_obs_default_wires(self):
        _, obs = _generalized_pauli_decompose(A2_NH)
        labels = [str(o) for o in obs]
        assert labels == [
            "I(0) @ I(1)",
            "I(0) @ X(1)",
            "I(0) @ Y(1)",
            "I(0) @ Z(1)",
            "X(0) @ I(1)",
            "X(0) @ X(1)",
            "X(0) @ Z(1)",
            "Y(0) @ Y(1)",
            "Z(0) @ I(1)",
            "Z(0) @ X(1)",
            "Z(0) @ Y(1)",
            "Z(0) @ Z(1)",
        ]

    def test_custom_wire_order(self):
        _, obs = _generalized_pauli_decompose(A2_NH, wire_order=["a", "b"])
        assert str(obs[1]) == "I('a') @ X('b')"
        assert str(obs[4]) == "X('a') @ I('b')"

    def test_pauli_true_returns_wire_char_tuples(self):
        coeffs, obs = _generalized_pauli_decompose(A2_NH, pauli=True)
        assert obs[0] == [("I", 0), ("I", 1)]
        assert obs[1] == [("I", 0), ("X", 1)]
        assert len(coeffs) == len(obs)

    def test_pauli_true_custom_wires(self):
        _, obs = _generalized_pauli_decompose(A2_NH, pauli=True, wire_order=["a", "b"])
        assert obs[1] == [("I", "a"), ("X", "b")]

    def test_identity_only_kept_even_with_hide_identity(self):
        coeffs, obs = _generalized_pauli_decompose(np.eye(2), hide_identity=True)
        assert np.allclose(coeffs, [1.0])
        assert str(obs[0]) == "I(0)"

    def test_hide_identity_drops_identity_factors(self):
        coeffs, obs = _generalized_pauli_decompose(A2, hide_identity=True, pauli=True)
        # The all-identity term is preserved, but its factors are trimmed to [("I",0),("I",1)].
        assert [("I", 0), ("I", 1)] in obs
        # The I(0) @ X(1) term loses its identity factor.
        assert [("X", 1)] in obs
        assert [("X", 0)] in obs
        assert len(coeffs) == len(obs)

    def test_zero_matrix_raises_empty_stack(self):
        # All coefficients vanish, leaving nothing to stack -> ValueError.
        with pytest.raises(ValueError, match="stack"):
            _generalized_pauli_decompose(np.zeros((2, 2)))

    def test_padding_rectangular(self):
        coeffs, obs = _generalized_pauli_decompose(np.array([[-2, -2 + 1j]]), padding=True)
        assert np.allclose(coeffs, [-1 + 0j, -1 + 0.5j, -0.5 - 1j, -1 + 0j])
        assert [str(o) for o in obs] == ["I(0)", "X(0)", "Y(0)", "Z(0)"]

    def test_padding_non_power_of_two_square(self):
        M = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 2]], dtype=complex)
        coeffs, obs = _generalized_pauli_decompose(M, padding=True)
        # Result should reconstruct the padded matrix (3x3 -> 4x4).
        total = np.zeros((4, 4), dtype=complex)
        for coeff, term in zip(coeffs, obs):
            total += coeff * qp.matrix(term if isinstance(term, Prod) else term, wire_order=[0, 1])
        padded = np.zeros((4, 4), dtype=complex)
        padded[:3, :3] = M
        assert np.allclose(total, padded)

    def test_plain_list_input(self):
        coeffs, obs = _generalized_pauli_decompose([[1, 0], [0, -1]])
        assert np.allclose(coeffs, [1.0])
        assert str(obs[0]) == "Z(0)"

    def test_non_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _generalized_pauli_decompose(np.zeros((2, 4)))

    def test_non_power_of_two_without_padding_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose(np.eye(3))

    def test_reconstruction_hermitian(self):
        H = _random_hermitian(2, seed=7)
        coeffs, obs = _generalized_pauli_decompose(H)
        total = np.zeros_like(H)
        for coeff, term in zip(coeffs, obs):
            total += coeff * qp.matrix(term, wire_order=[0, 1])
        assert np.allclose(total, H)

    def test_reconstruction_non_hermitian(self):
        coeffs, obs = _generalized_pauli_decompose(A2_NH)
        total = np.zeros((4, 4), dtype=complex)
        for coeff, term in zip(coeffs, obs):
            total += coeff * qp.matrix(term, wire_order=[0, 1])
        assert np.allclose(total, A2_NH)


# --------------------------------------------------------------------------- #
# _generalized_pauli_decompose_sparse
# --------------------------------------------------------------------------- #
class TestGeneralizedPauliDecomposeSparse:
    def test_basic_diagonal(self):
        sp = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        coeffs, obs = _generalized_pauli_decompose_sparse(sp)
        assert np.allclose(coeffs, [1.0])
        assert str(obs[0]) == "Z(0) @ Z(1)"

    def test_pauli_true_format(self):
        sp = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        coeffs, terms = _generalized_pauli_decompose_sparse(sp, pauli=True)
        assert terms == [[("Z", 0), ("Z", 1)]]
        assert np.allclose(coeffs, [1.0])

    def test_custom_wire_order_pauli(self):
        sp = sps.eye(2, format="csr")
        _, terms = _generalized_pauli_decompose_sparse(sp, pauli=True, wire_order=["w"])
        assert terms == [[("I", "w")]]

    def test_hide_identity_identity_only_kept(self):
        sp = sps.eye(2, format="csr")
        _, terms = _generalized_pauli_decompose_sparse(sp, hide_identity=True, pauli=True)
        assert terms == [[("I", 0)]]

    def test_hide_identity_drops_factors(self):
        sp = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        # Z(0) @ Z(1) has no identity factors -> unchanged.
        _, terms = _generalized_pauli_decompose_sparse(sp, hide_identity=True, pauli=True)
        assert terms == [[("Z", 0), ("Z", 1)]]

    def test_zero_matrix_empty(self):
        sp = sps.csr_matrix((2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(sp)
        assert coeffs.shape == (0,)
        assert coeffs.dtype == complex
        assert terms == []

    def test_zero_matrix_empty_pauli(self):
        sp = sps.csr_matrix((2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(sp, pauli=True)
        assert len(coeffs) == 0
        assert terms == []

    def test_duplicate_coo_entries_summed(self):
        # COO allows duplicate (row, col); duplicates must be summed.
        rows = [0, 0]
        cols = [0, 0]
        data = [1.0, 1.0]
        sp = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(sp, pauli=True)
        # 2 * |0><0| = I + Z
        assert [("I", 0)] in terms
        assert [("Z", 0)] in terms
        expected = {tuple(t): c for t, c in zip(terms, coeffs)}
        assert np.isclose(expected[(("I", 0),)].real, 1.0)
        assert np.isclose(expected[(("Z", 0),)].real, 1.0)

    def test_padding_rectangular(self):
        r = sps.csr_matrix(np.array([[1.0, 0.0, 0.5]]))
        coeffs, terms = _generalized_pauli_decompose_sparse(r, padding=True)
        assert len(coeffs) == len(terms)
        # Shape (1, 3) pads up to the next power-of-two square, i.e. (4, 4).
        total = np.zeros((4, 4), dtype=complex)
        for coeff, term in zip(coeffs, terms):
            total += coeff * qp.matrix(term, wire_order=[0, 1])
        padded = np.zeros((4, 4), dtype=complex)
        padded[0, :3] = [1.0, 0.0, 0.5]
        assert np.allclose(total, padded)

    def test_padding_non_power_of_two(self):
        M = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 2]], dtype=complex)
        sp = sps.csr_matrix(M)
        coeffs, terms = _generalized_pauli_decompose_sparse(sp, padding=True)
        total = np.zeros((4, 4), dtype=complex)
        for coeff, term in zip(coeffs, terms):
            total += coeff * qp.matrix(term, wire_order=[0, 1])
        padded = np.zeros((4, 4), dtype=complex)
        padded[:3, :3] = M
        assert np.allclose(total, padded)

    def test_empty_zero_when_padding(self):
        sp = sps.csr_matrix((0, 0))
        coeffs, terms = _generalized_pauli_decompose_sparse(sp, padding=True)
        assert len(coeffs) == 0
        assert terms == []

    def test_empty_raises_without_padding(self):
        sp = sps.csr_matrix((0, 0))
        with pytest.raises(ValueError, match="empty matrix"):
            _generalized_pauli_decompose_sparse(sp)

    def test_non_square_raises_without_padding(self):
        sp = sps.csr_matrix((2, 4))
        with pytest.raises(ValueError, match="should be square"):
            _generalized_pauli_decompose_sparse(sp)

    def test_non_power_of_two_raises_without_padding(self):
        sp = sps.csr_matrix((3, 3))
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose_sparse(sp)

    @pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "lil"])
    def test_works_with_formats(self, fmt):
        sp = sps.csr_matrix(A2).asformat(fmt)
        coeffs, terms = _generalized_pauli_decompose_sparse(sp, pauli=True)
        # Compare against dense decomposition as PauliSentence.
        dense_ps = pauli_decompose(A2, pauli=True)
        result = PauliSentence(
            {
                PauliWord({w: o for o, w in term}): c
                for c, term in zip(coeffs, terms)
            }
        )
        assert result == dense_ps

    def test_reconstruction_random_sparse_hermitian(self):
        H = _random_hermitian(2, seed=11)
        sp = sps.csr_matrix(H)
        coeffs, terms = _generalized_pauli_decompose_sparse(sp)
        total = np.zeros((4, 4), dtype=complex)
        for coeff, term in zip(coeffs, terms):
            total += coeff * qp.matrix(term, wire_order=[0, 1])
        assert np.allclose(total, H)


# --------------------------------------------------------------------------- #
# pauli_decompose
# --------------------------------------------------------------------------- #
class TestPauliDecompose:
    def test_returns_linear_combination(self):
        H = pauli_decompose(A2)
        assert isinstance(H, LinearCombination)

    def test_returns_pauli_sentence(self):
        ps = pauli_decompose(A2, pauli=True)
        assert isinstance(ps, PauliSentence)

    def test_dense_reconstruction(self):
        assert np.allclose(qp.matrix(pauli_decompose(A2)), A2)

    def test_sparse_reconstruction(self):
        sp = sps.csr_matrix(A2)
        H = pauli_decompose(sp)
        assert isinstance(H, LinearCombination)
        assert np.allclose(qp.matrix(H), A2)

    def test_sparse_pauli_true_equals_dense(self):
        sp = sps.csr_matrix(A2)
        assert pauli_decompose(sp, pauli=True) == pauli_decompose(A2, pauli=True)

    def test_coefficients_real_when_check_hermitian(self):
        ps = pauli_decompose(A2, pauli=True)
        for coeff in ps.values():
            assert np.isrealobj(coeff) or abs(np.imag(coeff)) < 1e-9

    def test_custom_wire_order(self):
        ps = pauli_decompose(np.eye(4), pauli=True, wire_order=["a", "b"])
        assert str(ps) == "1.0 * I"

    def test_wire_order_labels(self):
        ps = pauli_decompose(A2, pauli=True, wire_order=["a", "b"])
        labels = {str(w) for w in ps.keys()}
        assert "X(b)" in labels
        assert "X(a)" in labels
        assert "X(a) @ X(b)" in labels

    def test_hide_identity_dense(self):
        H = pauli_decompose(A2, hide_identity=True)
        # No bare identity term should remain.
        terms = [str(o) for o in H.operands]
        assert all(t != "I(0) @ I(1)" for t in terms)

    def test_identity_matrix(self):
        ps = pauli_decompose(np.eye(2), pauli=True)
        assert ps == PauliSentence({PauliWord({}): 1.0})

    def test_non_hermitian_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(np.array([[0, 1], [0, 0]]))

    def test_sparse_non_hermitian_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(sps.csr_matrix([[0, 1], [0, 0]]))

    def test_check_hermitian_false_allows_non_hermitian(self):
        ps = pauli_decompose(np.array([[0, 1], [0, 0]]), check_hermitian=False, pauli=True)
        assert ps == PauliSentence({PauliWord({0: X}): 0.5, PauliWord({0: Y}): 0.5j})

    def test_shape_error_non_power_of_two_dense(self):
        with pytest.raises(ValueError, match=r"shape \(2\*\*n, 2\*\*n\)"):
            pauli_decompose(np.eye(3))

    def test_shape_error_rectangular_dense(self):
        with pytest.raises(ValueError, match=r"shape \(2\*\*n, 2\*\*n\)"):
            pauli_decompose(np.ones((2, 4)))

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            pauli_decompose(sps.csr_matrix((0, 0)))

    def test_sparse_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            pauli_decompose(sps.csr_matrix((2, 4)))

    def test_sparse_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            pauli_decompose(sps.csr_matrix((3, 3)))

    def test_coefficients_match_generalized(self):
        H = pauli_decompose(A2)
        coeffs, _ = _generalized_pauli_decompose(A2)
        assert np.allclose(np.asarray(H.coeffs), coeffs)
        assert len(H.operands) == len(coeffs)

    def test_single_qubit_pauli(self):
        ps = pauli_decompose(qp.matrix(qp.X(0)), pauli=True)
        assert ps == PauliSentence({PauliWord({0: X}): 1.0})

    def test_does_not_leave_queued_ops(self):
        # Decomposition must not record operators in an active tape.
        with qp.tape.QuantumTape() as tape:
            pauli_decompose(A2)
        assert len(tape.operations) == 0

    def test_pauli_sentence_branch_does_not_queue(self):
        with qp.tape.QuantumTape() as tape:
            pauli_decompose(A2, pauli=True)
        assert len(tape.operations) == 0


# --------------------------------------------------------------------------- #
# pauli_sentence
# --------------------------------------------------------------------------- #
class TestPauliSentence:
    def test_pauli_word(self):
        pw = PauliWord({0: X, 1: Z})
        assert pauli_sentence(pw) == PauliSentence({pw: 1.0})

    def test_pauli_sentence_passthrough(self):
        ps = PauliSentence({PauliWord({0: X}): 2.0})
        assert pauli_sentence(ps) is ps

    def test_operator_with_pauli_rep(self):
        op = qp.X(0)
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: X}): 1.0})

    def test_prod_operator(self):
        op = qp.prod(qp.X(0), qp.Z(1))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})

    def test_sprod_operator(self):
        op = qp.s_prod(0.5, qp.X(0))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: X}): 0.5})

    def test_sum_operator(self):
        op = qp.X(0) + qp.Z(1)
        expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})
        assert pauli_sentence(op) == expected

    def test_hamiltonian(self):
        op = qp.Hamiltonian([1.0], [qp.X(0)])
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: X}): 1.0})

    def test_identity(self):
        assert pauli_sentence(qp.I()) == PauliSentence({PauliWord({}): 1.0})

    def test_non_pauli_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.Hadamard(0))

    def test_non_pauli_hamiltonian_raises(self):
        op = qp.Hamiltonian([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(op)


# --------------------------------------------------------------------------- #
# is_pauli_sentence
# --------------------------------------------------------------------------- #
class TestIsPauliSentence:
    def test_true_for_pauli_ops(self):
        assert is_pauli_sentence(qp.X(0)) is True
        assert is_pauli_sentence(qp.X(0) @ qp.Z(1)) is True
        assert is_pauli_sentence(PauliSentence()) is True

    def test_false_for_non_pauli(self):
        assert is_pauli_sentence(qp.Hadamard(0)) is False


# --------------------------------------------------------------------------- #
# _pauli_sentence singledispatch
# --------------------------------------------------------------------------- #
class TestPauliSentenceDispatch:
    def test_dispatch_pauli_x(self):
        assert _pauli_sentence(qp.X(0)) == PauliSentence({PauliWord({0: X}): 1.0})

    def test_dispatch_pauli_y(self):
        assert _pauli_sentence(qp.Y(1)) == PauliSentence({PauliWord({1: Y}): 1.0})

    def test_dispatch_pauli_z(self):
        assert _pauli_sentence(qp.Z(2)) == PauliSentence({PauliWord({2: Z}): 1.0})

    def test_dispatch_identity(self):
        assert _pauli_sentence(qp.I()) == PauliSentence({PauliWord({}): 1.0})

    def test_dispatch_prod(self):
        op = qp.prod(qp.X(0), qp.Z(1))
        assert _pauli_sentence(op) == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})

    def test_dispatch_sprod_scales_coeffs(self):
        op = qp.s_prod(3.0, qp.X(0))
        assert _pauli_sentence(op) == PauliSentence({PauliWord({0: X}): 3.0})

    def test_dispatch_sum(self):
        op = qp.X(0) + qp.Z(1)
        expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})
        assert _pauli_sentence(op) == expected

    def test_dispatch_linear_combination_valid(self):
        op = qp.Hamiltonian([1.0, 2.0], [qp.X(0), qp.Z(1)])
        expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})
        assert _pauli_sentence(op) == expected

    def test_dispatch_linear_combination_invalid(self):
        op = qp.Hamiltonian([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(op)

    def test_dispatch_sum_with_non_pauli_raises(self):
        op = qp.X(0) + qp.Hadamard(1)
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(op)

    def test_dispatch_prod_with_non_pauli_raises(self):
        op = qp.prod(qp.X(0), qp.Hadamard(1))
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(op)

    def test_dispatch_sprod_with_non_pauli_raises(self):
        op = qp.s_prod(2.0, qp.Hadamard(0))
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(op)

    def test_dispatch_default_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            _pauli_sentence(qp.Hadamard(0))

    def test_dispatch_registered_types(self):
        # The singledispatch registry should contain the expected operator types.
        reg = _pauli_sentence.registry
        assert reg[qp.ops.PauliX] is not None
        assert reg[qp.ops.PauliY] is not None
        assert reg[qp.ops.PauliZ] is not None
        assert reg[qp.ops.Identity] is not None
        assert reg[qp.ops.Prod] is not None
        assert reg[qp.ops.SProd] is not None
        assert reg[qp.ops.Sum] is not None
        assert reg[qp.ops.LinearCombination] is not None


# --------------------------------------------------------------------------- #
# Cross-cutting consistency invariants
# --------------------------------------------------------------------------- #
class TestConsistency:
    @staticmethod
    def _ps_allclose(ps1, ps2, atol=1e-9):
        if set(ps1.keys()) != set(ps2.keys()):
            return False
        return all(np.isclose(ps1[k], ps2[k], atol=atol) for k in ps1.keys())

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_dense_sparse_pauli_agree(self, seed):
        H = _random_hermitian(2, seed=seed)
        sp = sps.csr_matrix(H)
        assert self._ps_allclose(
            pauli_decompose(H, pauli=True), pauli_decompose(sp, pauli=True)
        )

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_reconstruction_various_sizes(self, n):
        H = _random_hermitian(n, seed=n + 100)
        dense = pauli_decompose(H)
        assert np.allclose(qp.matrix(dense), H)

    def test_hamiltonian_and_pauli_sentence_consistent(self):
        H = _random_hermitian(2, seed=42)
        lc = pauli_decompose(H)
        ps = pauli_decompose(H, pauli=True)
        assert pauli_sentence(lc) == ps

    def test_is_pauli_sentence_of_decomposition(self):
        H = _random_hermitian(2, seed=99)
        assert is_pauli_sentence(pauli_decompose(H)) is True
        assert is_pauli_sentence(pauli_decompose(H, pauli=True)) is True


# --------------------------------------------------------------------------- #
# Additional edge cases and stronger invariants (refinement pass)
# --------------------------------------------------------------------------- #
class TestSparseHideIdentity:
    """hide_identity behaviour for the sparse decomposition."""

    @staticmethod
    def _x_on_0():
        # Matrix of X(0) @ I(1): introduces a genuine identity factor.
        return sps.csr_matrix(qp.matrix(qp.X(0) @ qp.I(1)))

    def test_identity_factor_dropped(self):
        _, terms = _generalized_pauli_decompose_sparse(
            self._x_on_0(), hide_identity=True, pauli=True
        )
        assert terms == [[("X", 0)]]

    def test_identity_factor_kept(self):
        _, terms = _generalized_pauli_decompose_sparse(
            self._x_on_0(), hide_identity=False, pauli=True
        )
        assert terms == [[("X", 0), ("I", 1)]]

    def test_hide_identity_operator_output(self):
        _, terms = _generalized_pauli_decompose_sparse(self._x_on_0(), hide_identity=True)
        assert str(terms[0]) == "X(0)"

    def test_pauli_decompose_hide_identity_sparse(self):
        H = pauli_decompose(self._x_on_0(), hide_identity=True)
        assert all("I(" not in str(op) for op in H.operands)


class TestPauliDecomposeMore:
    def test_wire_order_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible with the number of qubits"):
            pauli_decompose(np.eye(4), wire_order=[0])

    def test_trace_invariant(self):
        for seed in (3, 4):
            M = _random_hermitian(2, seed=seed)
            reconstructed = qp.matrix(pauli_decompose(M))
            assert np.isclose(np.trace(reconstructed), np.trace(M))

    def test_output_is_hermitian(self):
        M = _random_hermitian(2, seed=5)
        mat = qp.matrix(pauli_decompose(M))
        assert np.allclose(mat, mat.conj().T)

    def test_single_qubit_y(self):
        ps = pauli_decompose(qp.matrix(qp.Y(0)), pauli=True)
        assert ps == PauliSentence({PauliWord({0: Y}): 1.0})

    def test_hamiltonian_round_trip(self):
        H = qp.Hamiltonian([0.5, -1.0], [qp.X(0) @ qp.Z(1), qp.Y(1)])
        mat = qp.matrix(H, wire_order=[0, 1])
        ps = pauli_decompose(mat, pauli=True)
        assert ps == H.pauli_rep

    def test_dtype_of_sentence_coeffs(self):
        ps = pauli_decompose(A2, pauli=True)
        for coeff in ps.values():
            assert np.iscomplexobj(coeff) or np.isrealobj(coeff)

    def test_zero_matrix_dense_pauli_true_raises(self):
        # Dense zero matrix has no surviving terms -> stack error.
        with pytest.raises(ValueError):
            pauli_decompose(np.zeros((2, 2)), pauli=True, check_hermitian=False)

    def test_zero_matrix_sparse_ok(self):
        ps = pauli_decompose(sps.csr_matrix((2, 2)), pauli=True)
        assert ps == PauliSentence({})


class TestPauliSentenceMore:
    def test_is_pauli_sentence_prod_and_sum(self):
        assert is_pauli_sentence(qp.X(0) @ qp.Z(1)) is True
        assert is_pauli_sentence(qp.X(0) + qp.Z(1)) is True

    def test_sprod_zero_scalar(self):
        op = qp.s_prod(0.0, qp.X(0))
        assert _pauli_sentence(op) == PauliSentence({PauliWord({0: X}): 0.0})

    def test_pauli_sentence_multi_term_hamiltonian(self):
        op = qp.Hamiltonian([0.5, -1.0], [qp.X(0) @ qp.Z(1), qp.Y(1)])
        expected = PauliSentence({PauliWord({0: X, 1: Z}): 0.5, PauliWord({1: Y}): -1.0})
        assert pauli_sentence(op) == expected

    def test_large_combination(self):
        ops = [qp.X(i) for i in range(4)]
        coeffs = [1.0, -2.0, 0.5, 3.0]
        op = qp.Hamiltonian(coeffs, ops)
        ps = pauli_sentence(op)
        for i, c in enumerate(coeffs):
            assert np.isclose(ps[PauliWord({i: X})], c)


class TestOutputTypesAndFinalInvariants:
    def test_generalized_coeffs_are_complex_array(self):
        coeffs, _ = _generalized_pauli_decompose(A2_NH)
        assert isinstance(coeffs, np.ndarray)
        assert np.iscomplexobj(coeffs)

    def test_generalized_obs_are_operators(self):
        _, obs = _generalized_pauli_decompose(A2)
        assert all(isinstance(o, qp.operation.Operator) for o in obs)

    def test_single_qubit_obs_are_pauli_ops(self):
        _, obs = _generalized_pauli_decompose(qp.matrix(qp.Y(0)))
        assert len(obs) == 1
        assert obs[0] == qp.Y(0)

    def test_pauli_sentence_single_y(self):
        assert pauli_sentence(qp.Y(1)) == PauliSentence({PauliWord({1: Y}): 1.0})

    def test_pauli_sentence_single_z(self):
        assert pauli_sentence(qp.Z(2)) == PauliSentence({PauliWord({2: Z}): 1.0})

    @pytest.mark.parametrize(
        "matrix",
        [qp.matrix(qp.I(0)), qp.matrix(qp.Y(0)), qp.matrix(qp.Z(0)), qp.matrix(qp.Hadamard(0))],
    )
    def test_dense_sparse_reconstruction_agree(self, matrix):
        dense = qp.matrix(pauli_decompose(matrix))
        sparse = qp.matrix(pauli_decompose(sps.csr_matrix(matrix)))
        assert np.allclose(dense, matrix)
        assert np.allclose(sparse, matrix)

    def test_number_of_terms_bounded_by_4_to_n(self):
        for n in (1, 2):
            M = _random_hermitian(n, seed=n)
            ps = pauli_decompose(M, pauli=True)
            assert len(ps) <= 4**n

    def test_complex_valued_coefficients_for_non_hermitian(self):
        # check_hermitian=False keeps complex coefficients.
        ps = pauli_decompose(A2_NH, pauli=True, check_hermitian=False)
        assert any(abs(np.imag(c)) > 1e-9 for c in ps.values())

    def test_sentence_keys_are_pauli_words(self):
        ps = pauli_decompose(A2, pauli=True)
        assert all(isinstance(k, PauliWord) for k in ps.keys())
