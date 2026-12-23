# === Segment 0 ===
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

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination
from pennylane.ops.op_math import Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _random_complex_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _random_hermitian_s1(d, seed=42):
    A = _random_complex_matrix(d, seed)
    return (A + A.conj().T) / 2

def _pauli_matrix(word):
    """Explicit Kronecker product matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_ps(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence over n_qubits wires."""
    total = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
    for pw, coeff in ps.items():
        word = ['I'] * n_qubits
        for w, p in pw.items():
            word[w] = p
        total += coeff * _pauli_matrix(''.join(word))
    return total

def test_qsc_noobs_r1_validate_inputs_valid_s1_1():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_noobs_r1_validate_inputs_errors_s1_2():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r1_validate_sparse_shape_errors_s1_3():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))
    _validate_sparse_matrix_shape((8, 8))

def test_qsc_noobs_r1_check_hermitian_sparse_s1_4():
    H = sps.csr_matrix(_random_hermitian_s1(4, seed=7))
    _check_hermitian_sparse(H)
    A = _random_complex_matrix(4, seed=11)
    non_herm = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(non_herm)

def test_qsc_noobs_r1_generalized_dense_roundtrip_complex_s1_5():
    M = _random_complex_matrix(4, seed=3)
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_dense_padding_s1_6():
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True, padding=True)
    ps = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(coeffs, obs)})
    recon = _reconstruct_from_ps(ps, 2)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = M
    np.testing.assert_allclose(recon, padded, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_dense_wire_order_s1_7():
    M = _random_hermitian_s1(4, seed=9)
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True, wire_order=['a', 'b'])
    ps = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(coeffs, obs)})
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b')
    total = np.zeros((4, 4), dtype=complex)
    for pw, coeff in ps.items():
        word = ['I', 'I']
        for w, p in pw.items():
            word[0 if w == 'a' else 1] = p
        total += coeff * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(total, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_roundtrip_complex_s1_8():
    M = _random_complex_matrix(4, seed=13)
    S = sps.csr_matrix(M)
    coeffs, obs = _generalized_pauli_decompose_sparse(S, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(coeffs, obs)})
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_matches_dense_s1_9():
    M = _random_hermitian_s1(4, seed=17)
    S = sps.csr_matrix(M)
    c_d, o_d = _generalized_pauli_decompose(M, pauli=True)
    c_s, o_s = _generalized_pauli_decompose_sparse(S, pauli=True)
    ps_d = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(c_d, o_d)})
    ps_s = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(c_s, o_s)})
    np.testing.assert_allclose(_reconstruct_from_ps(ps_d, 2), _reconstruct_from_ps(ps_s, 2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_padding_s1_10():
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=complex)
    S = sps.csr_matrix(M)
    coeffs, obs = _generalized_pauli_decompose_sparse(S, pauli=True, padding=True)
    ps = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(coeffs, obs)})
    recon = _reconstruct_from_ps(ps, 2)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = M
    np.testing.assert_allclose(recon, padded, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_empty_after_elimination_s1_11():
    S = sps.csr_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(S, pauli=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_noobs_r1_generalized_sparse_empty_padding_s1_12():
    S = sps.csr_matrix((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(S, pauli=True, padding=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_noobs_r1_pauli_decompose_hermitian_dense_s1_13():
    H = _random_hermitian_s1(4, seed=21)
    ham = pauli_decompose(H, pauli=False)
    mat = qp.matrix(ham)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hermitian_pauli_sentence_s1_14():
    H = _random_hermitian_s1(4, seed=23)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_s1_15():
    H = _random_hermitian_s1(4, seed=25)
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_non_hermitian_raises_s1_16():
    A = _random_complex_matrix(4, seed=27)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A, check_hermitian=True)

def test_qsc_noobs_r1_pauli_decompose_non_hermitian_allowed_s1_17():
    A = _random_complex_matrix(4, seed=29)
    ps = pauli_decompose(A, pauli=True, check_hermitian=False)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_non_hermitian_raises_s1_18():
    A = _random_complex_matrix(4, seed=31)
    S = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(S, check_hermitian=True)

def test_qsc_noobs_r1_pauli_decompose_wire_order_s1_19():
    H = _random_hermitian_s1(4, seed=35)
    ps = pauli_decompose(H, pauli=True, wire_order=['q0', 'q1'])
    for pw in ps:
        for w in pw:
            assert w in ('q0', 'q1')

def test_qsc_noobs_r1_pauli_decompose_rectangular_padding_s1_20():
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=complex)
    ps = pauli_decompose(M, pauli=True, check_hermitian=False)
    recon = _reconstruct_from_ps(ps, 2)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = M
    np.testing.assert_allclose(recon, padded, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_identity_only_s1_21():
    H = 3.7 * np.eye(4)
    ps = pauli_decompose(H, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({})], 3.7, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_zero_matrix_s1_22():
    S = sps.csr_matrix((4, 4), dtype=complex)
    ps = pauli_decompose(S, pauli=True)
    assert len(ps) == 0

def test_qsc_noobs_r1_pauli_decompose_3qubit_complex_s1_23():
    H = _random_hermitian_s1(8, seed=47)
    ps = pauli_decompose(H, pauli=True)
    recon = _reconstruct_from_ps(ps, 3)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_complex_s1_24():
    H = _random_hermitian_s1(8, seed=49)
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True)
    recon = _reconstruct_from_ps(ps, 3)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_1qubit_complex_s1_25():
    H = _random_hermitian_s1(2, seed=51)
    ps = pauli_decompose(H, pauli=True)
    recon = _reconstruct_from_ps(ps, 1)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_1qubit_complex_s1_26():
    H = _random_hermitian_s1(2, seed=53)
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True)
    recon = _reconstruct_from_ps(ps, 1)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_non_square_raises_s1_27():
    S = sps.csr_matrix((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(S, check_hermitian=False)

def test_qsc_noobs_r1_pauli_decompose_sparse_non_power_of_2_raises_s1_28():
    S = sps.csr_matrix((3, 3), dtype=complex)
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(S, check_hermitian=False)

def test_qsc_noobs_r1_pauli_decompose_sparse_empty_raises_s1_29():
    S = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(S, check_hermitian=False)

def test_qsc_noobs_r1_pauli_decompose_wire_order_mismatch_raises_s1_30():
    H = _random_hermitian_s1(4, seed=55)
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(H, wire_order=[0, 1, 2])

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_mismatch_raises_s1_31():
    H = _random_hermitian_s1(4, seed=57)
    S = sps.csr_matrix(H)
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(S, wire_order=[0, 1, 2])

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_type_s1_32():
    H = _random_hermitian_s1(4, seed=59)
    ham = pauli_decompose(H, pauli=False)
    assert isinstance(ham, qp.Hamiltonian)

def test_qsc_noobs_r1_pauli_decompose_pauli_sentence_type_s1_33():
    H = _random_hermitian_s1(4, seed=61)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)

def test_qsc_noobs_r1_pauli_decompose_sparse_hamiltonian_type_s1_34():
    H = _random_hermitian_s1(4, seed=63)
    S = sps.csr_matrix(H)
    ham = pauli_decompose(S, pauli=False)
    assert isinstance(ham, qp.Hamiltonian)

def test_qsc_noobs_r1_pauli_decompose_sparse_pauli_sentence_type_s1_35():
    H = _random_hermitian_s1(4, seed=65)
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True)
    assert isinstance(ps, PauliSentence)

def test_qsc_noobs_r1_pauli_decompose_hermitian_sparse_complex_offdiag_s1_36():
    H = np.array([[1.0, 0.5 + 0.3j, 0.0, 0.0], [0.5 - 0.3j, -1.0, 0.0, 0.0], [0.0, 0.0, 0.2, 0.1j], [0.0, 0.0, -0.1j, -0.2]], dtype=complex)
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_dense_sparse_equivalence_s1_37():
    H = _random_hermitian_s1(4, seed=67)
    S = sps.csr_matrix(H)
    ps_d = pauli_decompose(H, pauli=True)
    ps_s = pauli_decompose(S, pauli=True)
    for pw in set(ps_d) | set(ps_s):
        np.testing.assert_allclose(ps_d.get(pw, 0.0), ps_s.get(pw, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_3qubit_sparse_equivalence_s1_38():
    H = _random_hermitian_s1(8, seed=69)
    S = sps.csr_matrix(H)
    ps_d = pauli_decompose(H, pauli=True)
    ps_s = pauli_decompose(S, pauli=True)
    for pw in set(ps_d) | set(ps_s):
        np.testing.assert_allclose(ps_d.get(pw, 0.0), ps_s.get(pw, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_wire_order_sparse_s1_39():
    H = _random_hermitian_s1(4, seed=73)
    S = sps.csr_matrix(H)
    ps = pauli_decompose(S, pauli=True, wire_order=['a', 'b'])
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b')

def test_qsc_noobs_r1_pauli_decompose_1x1_sparse_padding_s1_40():
    M = np.array([[2.5 + 1j]], dtype=complex)
    S = sps.csr_matrix(M)
    ps = pauli_decompose(S, pauli=True, check_hermitian=False)
    recon = _reconstruct_from_ps(ps, 0)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_complex_phase_coefficients_s1_41():
    H = 0.5 * _pauli_matrix('X') + 0.3 * _pauli_matrix('Y') + 0.2 * _pauli_matrix('Z') + 0.1 * _pauli_matrix('I')
    ps = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 0.3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 0.2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({})], 0.1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_non_hermitian_complex_coeffs_s1_42():
    M = 0.5 * _pauli_matrix('X') + 0.3j * _pauli_matrix('Y') + 0.2 * _pauli_matrix('Z')
    ps = pauli_decompose(M, pauli=True, check_hermitian=False)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 0.3j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 0.2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_adjoint_equivariance_s1_43():
    H = _random_hermitian_s1(4, seed=41)
    ps = pauli_decompose(H, pauli=True)
    for coeff in ps.values():
        assert np.isclose(np.imag(coeff), 0.0, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_roundtrip_hamiltonian_s1_44():
    H = _random_hermitian_s1(4, seed=43)
    ham = pauli_decompose(H, pauli=False)
    ps = pauli_sentence(ham)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_roundtrip_hamiltonian_s1_45():
    H = _random_hermitian_s1(4, seed=45)
    S = sps.csr_matrix(H)
    ham = pauli_decompose(S, pauli=False)
    ps = pauli_sentence(ham)
    recon = _reconstruct_from_ps(ps, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_sentence_from_pauli_word_s1_46():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_noobs_r1_pauli_sentence_from_pauli_sentence_s1_47():
    ps_in = PauliSentence({PauliWord({0: X}): 0.5, PauliWord({1: Z}): -1.5j})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_noobs_r1_pauli_sentence_from_pauli_ops_s1_48():
    assert pauli_sentence(qp.PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert pauli_sentence(qp.PauliY(1)) == PauliSentence({PauliWord({1: Y}): 1.0})
    assert pauli_sentence(qp.PauliZ(2)) == PauliSentence({PauliWord({2: Z}): 1.0})
    assert pauli_sentence(qp.Identity(0)) == PauliSentence({PauliWord({}): 1.0})

def test_qsc_noobs_r1_pauli_sentence_from_prod_s1_49():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Y, 2: Z}): 1.0})
    assert ps == expected

def test_qsc_noobs_r1_pauli_sentence_from_sprod_s1_50():
    op = 2.5j * qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): 2.5j})
    assert ps == expected

def test_qsc_noobs_r1_pauli_sentence_from_sum_s1_51():
    op = qp.PauliX(0) + 0.5 * qp.PauliY(1) + 1j * qp.PauliZ(0) @ qp.PauliZ(1)
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 0.5, PauliWord({0: Z, 1: Z}): 1j})
    assert ps == expected

def test_qsc_noobs_r1_pauli_sentence_invalid_raises_s1_52():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.Hadamard(0))

def test_qsc_noobs_r1_pauli_sentence_from_hamiltonian_s1_53():
    H = qp.Hamiltonian([0.5, -0.3j], [qp.PauliX(0), qp.PauliY(1)])
    ps = pauli_sentence(H)
    expected = PauliSentence({PauliWord({0: X}): 0.5, PauliWord({1: Y}): -0.3j})
    assert ps == expected

def test_qsc_noobs_r1_pauli_sentence_from_prod_with_identity_s1_54():
    op = qp.prod(qp.Identity(0), qp.PauliX(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({1: X}): 1.0})
    assert ps == expected

def test_qsc_noobs_r1_pauli_sentence_from_sprod_complex_scalar_s1_55():
    op = (1.2 - 0.8j) * qp.PauliZ(0)
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: Z}): 1.2 - 0.8j})
    assert ps == expected

def test_qsc_noobs_r1_pauli_sentence_from_sum_with_identity_s1_56():
    op = qp.Identity(0) + 2.0 * qp.PauliX(1)
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0, PauliWord({1: X}): 2.0})
    assert ps == expected

def test_qsc_noobs_r1_pauli_sentence_from_sum_of_prods_s1_57():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1)) + 0.5 * qp.prod(qp.PauliZ(0), qp.PauliZ(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Y}): 1.0, PauliWord({0: Z, 1: Z}): 0.5})
    assert ps == expected

def test_qsc_noobs_r1_is_pauli_sentence_s1_58():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliY(1)) is True
    assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0})) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False
    assert is_pauli_sentence(qp.RX(0.3, 0)) is False

def test_qsc_noobs_r1_private_pauli_sentence_dispatch_s1_59():
    assert _pauli_sentence(qp.PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert _pauli_sentence(qp.PauliY(0)) == PauliSentence({PauliWord({0: Y}): 1.0})
    assert _pauli_sentence(qp.PauliZ(0)) == PauliSentence({PauliWord({0: Z}): 1.0})
    assert _pauli_sentence(qp.Identity(0)) == PauliSentence({PauliWord({}): 1.0})

def test_qsc_noobs_r1_private_pauli_sentence_prod_s1_60():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    ps = _pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X, 1: Y}): 1.0})

def test_qsc_noobs_r1_private_pauli_sentence_sprod_s1_61():
    op = 3.0 * qp.PauliZ(0)
    ps = _pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: Z}): 3.0})

def test_qsc_noobs_r1_private_pauli_sentence_sum_s1_62():
    op = qp.PauliX(0) + qp.PauliY(1)
    ps = _pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0})

def test_qsc_noobs_r1_private_pauli_sentence_invalid_s1_63():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qp.Hadamard(0))

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination
from pennylane.ops.op_math import Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _pauli_matrix_s2(word):
    """Explicit Kronecker product matrix for a Pauli word string (leftmost = wire 0)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_terms(coeffs, obs_terms, num_qubits):
    """Reconstruct dense matrix from (coeffs, list-of-(char, wire) terms)."""
    dim = 2 ** num_qubits
    out = np.zeros((dim, dim), dtype=complex)
    for c, term in zip(coeffs, obs_terms):
        word = ['I'] * num_qubits
        for ch, w in term:
            word[w] = ch
        out += c * _pauli_matrix_s2(''.join(word))
    return out

def _random_complex_matrix_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _random_hermitian_s2(d, seed=42):
    A = _random_complex_matrix_s2(d, seed)
    return (A + A.conj().T) / 2

def test_qsc_noobs_r2_validate_inputs_non_power_of_two_raises_s2_1():
    """Line 58: non-power-of-two square dimension must raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5), is_sparse=True)

def test_qsc_noobs_r2_validate_inputs_valid_and_wire_order_s2_2():
    """Valid power-of-two shapes return (num_qubits, wire_order) with exact values."""
    n, wo = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wo) == [0, 1]
    n, wo = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wo) == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r2_validate_sparse_shape_non_power_of_two_raises_s2_3():
    """Line 397: _validate_sparse_matrix_shape rejects non-power-of-two dims."""
    assert _validate_sparse_matrix_shape((8, 8)) is None
    assert _validate_sparse_matrix_shape((1, 1)) is None
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_noobs_r2_check_hermitian_sparse_fallback_count_nonzero_s2_4():
    """Line 419: exercise the `nnz is None` fallback via a sparse-like object
    that lacks `.nnz` but supports subtraction, eliminate_zeros, getH and count_nonzero."""

    class _NoNNZ:
        """Thin wrapper around a scipy sparse matrix that hides `.nnz`."""

        def __init__(self, mat):
            self._m = mat

        def getH(self):
            return _NoNNZ(self._m.getH())

        def __sub__(self, other):
            return _NoNNZ(self._m - other._m)

        def eliminate_zeros(self):
            self._m.eliminate_zeros()
            return self

        def count_nonzero(self):
            return self._m.count_nonzero()

        @property
        def data(self):
            return self._m.data
    H = sps.csr_matrix(np.array([[1.0, 1j], [-1j, 2.0]], dtype=complex))
    assert _check_hermitian_sparse(_NoNNZ(H)) is None
    H_bad = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(_NoNNZ(H_bad))

def test_qsc_noobs_r2_check_hermitian_sparse_standard_paths_s2_5():
    """Standard scipy sparse path: Hermitian passes, non-Hermitian raises with max diff."""
    H = sps.csr_matrix(_random_hermitian_s2(4, seed=7))
    assert _check_hermitian_sparse(H) is None
    H_bad = sps.csr_matrix(_random_complex_matrix_s2(4, seed=11))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_noobs_r2_dense_vs_sparse_decomposition_agreement_s2_6():
    """[O4] Dense and sparse generalized decompositions must agree exactly."""
    M = _random_complex_matrix_s2(4, seed=3)
    coeffs_d, obs_d = _generalized_pauli_decompose(M, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), pauli=True)
    rec_d = _reconstruct_from_terms(coeffs_d, obs_d, 2)
    rec_s = _reconstruct_from_terms(coeffs_s, obs_s, 2)
    np.testing.assert_allclose(rec_d, M, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_s, M, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_d, rec_s, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_hermitian_exact_coefficients_s2_7():
    """[O1] pauli_decompose on a known Hermitian matrix recovers exact Pauli coefficients."""
    H = 1.0 * _pauli_matrix_s2('II') + 0.5 * _pauli_matrix_s2('XI') + 0.25 * _pauli_matrix_s2('ZZ')
    H = H.astype(complex)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    expected = {PauliWord({0: I, 1: I}): 1.0, PauliWord({0: X, 1: I}): 0.5, PauliWord({0: Z, 1: Z}): 0.25}
    assert set(ps.keys()) == set(expected.keys())
    for pw, val in expected.items():
        np.testing.assert_allclose(ps[pw], val, rtol=1e-06, atol=1e-07)
    lc = pauli_decompose(H, pauli=False)
    assert isinstance(lc, LinearCombination)
    np.testing.assert_allclose(qp.matrix(lc), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_sparse_hermitian_roundtrip_s2_8():
    """[O4] Sparse Hermitian input decomposes and reconstructs exactly."""
    H = _random_hermitian_s2(4, seed=21)
    H_sparse = sps.csr_matrix(H)
    ps = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(ps, PauliSentence)
    rec = np.zeros((4, 4), dtype=complex)
    for pw, coeff in ps.items():
        word = ['I'] * 2
        for w, ch in pw.items():
            word[w] = ch
        rec += coeff * _pauli_matrix_s2(''.join(word))
    np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_raises_s2_9():
    """Non-Hermitian dense and sparse inputs raise ValueError."""
    M = _random_complex_matrix_s2(4, seed=5)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(M)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(M))

def test_qsc_noobs_r2_pauli_decompose_check_hermitian_false_complex_coeffs_s2_10():
    """With check_hermitian=False, complex coefficients are preserved exactly."""
    M = _random_complex_matrix_s2(4, seed=9)
    ps = pauli_decompose(M, pauli=True, check_hermitian=False)
    rec = np.zeros((4, 4), dtype=complex)
    for pw, coeff in ps.items():
        word = ['I'] * 2
        for w, ch in pw.items():
            word[w] = ch
        rec += coeff * _pauli_matrix_s2(''.join(word))
    np.testing.assert_allclose(rec, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wire_order_mapping_s2_11():
    """wire_order relabels the wires in the returned PauliSentence."""
    H = 0.5 * _pauli_matrix_s2('XI') + 0.25 * _pauli_matrix_s2('ZZ')
    H = H.astype(complex)
    ps = pauli_decompose(H, pauli=True, wire_order=['a', 'b'])
    assert PauliWord({'a': X, 'b': I}) in ps
    assert PauliWord({'a': Z, 'b': Z}) in ps
    np.testing.assert_allclose(ps[PauliWord({'a': X, 'b': I})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({'a': Z, 'b': Z})], 0.25, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_padding_rectangular_matrix_s2_12():
    """padding=True pads a rectangular matrix to the next power-of-two square."""
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True, padding=True)
    rec = _reconstruct_from_terms(coeffs, obs, 2)
    np.testing.assert_allclose(rec[:2, :3], M, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec[2:, :], 0.0, atol=1e-07)
    np.testing.assert_allclose(rec[:, 3:], 0.0, atol=1e-07)

def test_qsc_noobs_r2_is_pauli_sentence_contract_s2_13():
    """is_pauli_sentence returns True for Pauli ops and False for non-Pauli ops."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(PauliWord({0: X})) is True
    assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0})) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False
    assert is_pauli_sentence(qp.RX(0.3, 0)) is False

def test_qsc_noobs_r2_pauli_decompose_roundtrip_identity_s2_14():
    """[O3] Decompose -> reconstruct -> decompose yields identical coefficients."""
    H = _random_hermitian_s2(4, seed=33)
    ps1 = pauli_decompose(H, pauli=True)
    rec = np.zeros((4, 4), dtype=complex)
    for pw, coeff in ps1.items():
        word = ['I'] * 2
        for w, ch in pw.items():
            word[w] = ch
        rec += coeff * _pauli_matrix_s2(''.join(word))
    ps2 = pauli_decompose(rec, pauli=True)
    assert set(ps1.keys()) == set(ps2.keys())
    for pw in ps1:
        np.testing.assert_allclose(ps1[pw], ps2[pw], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_sparse_padding_rectangular_s2_15():
    """Sparse padding path pads rectangular sparse matrices correctly."""
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), pauli=True, padding=True)
    rec = _reconstruct_from_terms(coeffs, obs, 2)
    np.testing.assert_allclose(rec[:2, :3], M, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec[2:, :], 0.0, atol=1e-07)
    np.testing.assert_allclose(rec[:, 3:], 0.0, atol=1e-07)

def test_qsc_noobs_r2_sparse_empty_padding_s2_16():
    """Sparse padding of an empty matrix produces a 1x1 zero decomposition."""
    empty = sps.csr_matrix((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, pauli=True, padding=True)
    assert len(coeffs) == 0
    assert len(obs) == 0
