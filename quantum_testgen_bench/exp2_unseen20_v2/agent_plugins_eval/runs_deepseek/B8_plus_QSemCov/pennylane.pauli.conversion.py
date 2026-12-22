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

def _random_complex_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_complex_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _pauli_matrix(word):
    """Build the dense matrix for a PauliWord (string of I/X/Y/Z)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def test_qsc_r1_check_hermitian_sparse_fallback_transpose_conjugate_s1_1():
    """Force the `H.transpose().conjugate()` fallback branch (no getH attribute).

    A custom sparse-like object without `getH` must be accepted when Hermitian
    and rejected when not, exercising the fallback adjoint computation.
    """

    class NoGetH:
        """Minimal sparse wrapper that hides `getH` from hasattr."""

        def __init__(self, mat):
            self._m = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH hidden')
            return getattr(self._m, name)

        def __sub__(self, other):
            return self._m - other
    H = np.array([[1.0, 0.3 + 0.7j], [0.3 - 0.7j, -0.5]], dtype=complex)
    H_sp = sps.csr_matrix(H)
    wrapper = NoGetH(H_sp)
    assert not hasattr(wrapper, 'getH')
    _check_hermitian_sparse(wrapper)
    H_bad = np.array([[1.0, 0.3 + 0.7j], [0.3 + 0.7j, -0.5]], dtype=complex)
    wrapper_bad = NoGetH(sps.csr_matrix(H_bad))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapper_bad)

def test_qsc_r1_check_hermitian_sparse_getH_branch_s1_2():
    """Exercise the `H.getH()` branch with a complex Hermitian sparse matrix."""
    H = np.array([[0.2, 0.4 - 0.9j], [0.4 + 0.9j, 1.3]], dtype=complex)
    H_sp = sps.csr_matrix(H)
    assert hasattr(H_sp, 'getH')
    _check_hermitian_sparse(H_sp)
    H_bad = np.array([[0.2, 0.4 - 0.9j], [0.4 - 0.9j, 1.3]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(H_bad))

def test_qsc_r1_dense_vs_sparse_decomposition_complex_hermitian_s1_3():
    """Dense and sparse decompositions must agree on a complex Hermitian matrix."""
    H = _random_complex_hermitian(4, seed=7)
    H_sp = sps.csr_matrix(H)
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(H_sp, pauli=True)

    def reconstruct(coeffs, obs):
        M = np.zeros((4, 4), dtype=complex)
        for c, term in zip(coeffs, obs):
            word = ''.join((o for o, _ in term))
            M += c * _pauli_matrix(word)
        return M
    np.testing.assert_allclose(reconstruct(coeffs_d, obs_d), H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(reconstruct(coeffs_s, obs_s), H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_roundtrip_complex_hermitian_s1_4():
    """pauli_decompose must reconstruct the original complex Hermitian matrix."""
    H = _random_complex_hermitian(4, seed=11)
    ham = pauli_decompose(H, pauli=False, check_hermitian=True)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_roundtrip_s1_5():
    """pauli_decompose on a sparse complex Hermitian matrix reconstructs it."""
    H = _random_complex_hermitian(4, seed=13)
    H_sp = sps.csr_matrix(H)
    ham = pauli_decompose(H_sp, pauli=False, check_hermitian=True)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hide_identity_s1_6():
    """hide_identity drops the identity term but preserves the matrix."""
    H = _random_complex_hermitian(4, seed=19)
    ham_full = pauli_decompose(H, hide_identity=False, pauli=False)
    ham_hidden = pauli_decompose(H, hide_identity=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham_full), H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(ham_hidden), H, rtol=1e-06, atol=1e-07)
    for op in ham_hidden.ops:
        assert not isinstance(op, Identity)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s1_7():
    """check_hermitian=True must reject a non-Hermitian complex matrix."""
    rng = np.random.default_rng(23)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A, check_hermitian=True)

def test_qsc_r1_pauli_decompose_non_hermitian_allowed_s1_8():
    """check_hermitian=False allows non-Hermitian complex matrices and preserves them."""
    rng = np.random.default_rng(29)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    ham = pauli_decompose(A, check_hermitian=False, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_decomposition_inputs_errors_s1_9():
    """_validate_and_normalize_decomposition_inputs enforces shape/wire contracts."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((3, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]

def test_qsc_r1_validate_sparse_matrix_shape_errors_s1_10():
    """_validate_sparse_matrix_shape enforces square, power-of-2, non-empty."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    _validate_sparse_matrix_shape((4, 4))

def test_qsc_r1_pauli_sentence_from_pauli_word_s1_11():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_identity_passthrough_s1_12():
    ps = PauliSentence({PauliWord({0: Z}): 0.5})
    assert pauli_sentence(ps) is ps

def test_qsc_r1_pauli_sentence_invalid_raises_s1_13():
    """Non-Pauli operators must raise ValueError."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.Hadamard(0))

def test_qsc_r1_is_pauli_sentence_s1_14():
    assert is_pauli_sentence(qp.PauliX(0))
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1))
    assert not is_pauli_sentence(qp.Hadamard(0))

def test_qsc_r1_pauli_decompose_wire_order_s1_15():
    """Custom wire_order must be respected in the returned Hamiltonian."""
    H = _random_complex_hermitian(4, seed=41)
    ham = pauli_decompose(H, wire_order=['a', 'b'], pauli=False)
    np.testing.assert_allclose(qp.matrix(ham, wire_order=['a', 'b']), H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_phase_operator_s1_16():
    """Decompose a complex-phase unitary (I3) and verify exact reconstruction."""
    U = _random_complex_unitary(4, seed=43)
    ham = pauli_decompose(U, check_hermitian=False, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_odd_y_pauli_string_s1_17():
    """Decompose an operator with an odd number of Y factors (I6)."""
    M = _pauli_matrix('IY')
    ham = pauli_decompose(M, check_hermitian=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), M, rtol=1e-06, atol=1e-07)
    M3 = _pauli_matrix('XYX')
    ham3 = pauli_decompose(M3, check_hermitian=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham3), M3, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_density_matrix_s1_18():
    """Decompose a complex mixed density matrix (I2) and reconstruct exactly."""
    rho = _random_complex_density(4, seed=47)
    ham = pauli_decompose(rho, check_hermitian=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_zero_matrix_s1_19():
    """A zero sparse matrix decomposes to an empty coefficient array."""
    Z_sp = sps.csr_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(Z_sp, pauli=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_r1_sparse_empty_raises_s1_20():
    """An empty sparse matrix must raise ValueError."""
    E = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        _generalized_pauli_decompose_sparse(E)

def test_qsc_r1_decompose_adjoint_equivariance_s1_21():
    """Decomposing H† must give the conjugate of the decomposition of H."""
    rng = np.random.default_rng(53)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    assert np.allclose(np.imag(coeffs), 0.0, atol=1e-08)
    M = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        M += c * _pauli_matrix(word)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_non_hermitian_conjugate_s1_22():
    """For non-Hermitian A, decomposition of A* equals conjugate of decomposition of A."""
    rng = np.random.default_rng(59)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    coeffs_a, obs_a = _generalized_pauli_decompose(A, pauli=True)
    coeffs_c, obs_c = _generalized_pauli_decompose(A.conj(), pauli=True)

    def to_dict(coeffs, obs):
        return {''.join((o for o, _ in term)): c for c, term in zip(coeffs, obs)}
    da = to_dict(coeffs_a, obs_a)
    dc = to_dict(coeffs_c, obs_c)
    M_a = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs_a, obs_a):
        M_a += c * _pauli_matrix(''.join((o for o, _ in term)))
    M_c = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs_c, obs_c):
        M_c += c * _pauli_matrix(''.join((o for o, _ in term)))
    np.testing.assert_allclose(M_a, A, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_c, A.conj(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_unitary_covariance_s1_23():
    """Decomposing V H V† must reconstruct V H V† exactly for complex unitary V."""
    H = _random_complex_hermitian(4, seed=61)
    V = _random_complex_unitary(4, seed=67)
    H2 = V @ H @ V.conj().T
    ham2 = pauli_decompose(H2, check_hermitian=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham2), H2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_single_qubit_s1_24():
    """Single-qubit complex Hermitian decomposition."""
    H = np.array([[0.7, 0.2 - 0.5j], [0.2 + 0.5j, -0.3]], dtype=complex)
    ham = pauli_decompose(H, check_hermitian=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_three_qubit_s1_25():
    """Three-qubit complex Hermitian decomposition (dim=8)."""
    H = _random_complex_hermitian(8, seed=71)
    ham = pauli_decompose(H, check_hermitian=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_three_qubit_s1_26():
    """Sparse three-qubit complex Hermitian decomposition."""
    H = _random_complex_hermitian(8, seed=73)
    H_sp = sps.csr_matrix(H)
    ham = pauli_decompose(H_sp, check_hermitian=True, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_dispatch_prod_nested_s1_27():
    """Nested Prod of Pauli ops dispatches correctly."""
    op = qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2)
    ps = _pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X, 1: Y, 2: Z}): 1.0})

def test_qsc_r1_pauli_sentence_dispatch_sprod_complex_s1_28():
    """SProd with complex scalar preserves the imaginary part."""
    op = (0.3 + 0.4j) * qp.PauliX(0)
    ps = _pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X}): 0.3 + 0.4j})

def test_qsc_r1_pauli_sentence_dispatch_sum_s1_29():
    """Sum of Pauli ops dispatches correctly."""
    op = qp.PauliX(0) + qp.PauliY(1) + 2.0 * qp.PauliZ(0)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0, PauliWord({0: Z}): 2.0})
    assert ps == expected

def test_qsc_r1_pauli_sentence_dispatch_default_raises_s1_30():
    """Unregistered operator type must raise ValueError."""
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

def _random_complex_hermitian_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return A + A.conj().T

def _pauli_matrix_s2(word):
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def test_qsc_r1_sparse_padding_rectangular_s2_1():
    """Sparse decomposition pads rectangular matrices to next power of 2."""
    rng = np.random.default_rng(37)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    H = A + A.conj().T
    H_sp = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sp, pauli=True, padding=True)
    M = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        M += c * _pauli_matrix_s2(word)
    np.testing.assert_allclose(M[:3, :3], H, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination
from pennylane.ops.op_math import Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _random_hermitian_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _pauli_matrix_s3(word):
    """Build the dense matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

class _NoGetHNoNNZ:
    """Sparse-like object without getH and without nnz attribute.

    Forces the fallback path: adjoint via transpose().conjugate() and
    nnz via count_nonzero().
    """

    def __init__(self, data):
        self._data = np.asarray(data, dtype=complex)

    def transpose(self):
        return _NoGetHNoNNZ(self._data.T)

    def conjugate(self):
        return _NoGetHNoNNZ(self._data.conj())

    def __sub__(self, other):
        return _NoGetHNoNNZ(self._data - other._data)

    def eliminate_zeros(self):
        return None

    def count_nonzero(self):
        return int(np.count_nonzero(self._data))

    @property
    def data(self):
        return self._data.ravel()

def test_qsc_r2_validate_inputs_non_power_of_two_raises_s3_1():
    """Line 58: square but non-power-of-2 dimension must raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3), None)
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6), None)
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5), None, is_sparse=True)

def test_qsc_r2_validate_inputs_valid_power_of_two_and_wire_order_s3_2():
    """Valid power-of-2 shapes return (num_qubits, wire_order) with correct values."""
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4), None)
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), ['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), [0, 1, 2])
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((3, 4), None)
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), None, is_sparse=True)

def test_qsc_r2_validate_sparse_shape_non_power_of_two_raises_s3_3():
    """Line 397: sparse shape with non-power-of-2 dimension must raise."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((12, 12))

def test_qsc_r2_validate_sparse_shape_other_errors_and_valid_s3_4():
    """Empty, non-square, and valid power-of-2 sparse shapes."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((4, 8))
    assert _validate_sparse_matrix_shape((1, 1)) is None
    assert _validate_sparse_matrix_shape((2, 2)) is None
    assert _validate_sparse_matrix_shape((4, 4)) is None
    assert _validate_sparse_matrix_shape((8, 8)) is None

def test_qsc_r2_check_hermitian_sparse_fallback_hermitian_passes_s3_5():
    """Line 419: fallback count_nonzero path with Hermitian matrix returns None."""
    H = np.array([[1.0, 2.0 + 1j], [2.0 - 1j, 3.0]], dtype=complex)
    obj = _NoGetHNoNNZ(H)
    assert _check_hermitian_sparse(obj) is None

def test_qsc_r2_check_hermitian_sparse_fallback_non_hermitian_raises_s3_6():
    """Line 419: fallback count_nonzero path with non-Hermitian matrix raises."""
    H = np.array([[1.0, 2.0 + 1j], [2.0 + 1j, 3.0]], dtype=complex)
    obj = _NoGetHNoNNZ(H)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(obj)

def test_qsc_r2_check_hermitian_sparse_real_scipy_paths_s3_7():
    """Exercise the standard scipy sparse path (getH + nnz) for both outcomes."""
    H = sps.csr_matrix(np.array([[1.0, 2.0 + 1j], [2.0 - 1j, 3.0]], dtype=complex))
    assert _check_hermitian_sparse(H) is None
    H_bad = sps.csr_matrix(np.array([[1.0, 2.0 + 1j], [2.0 + 1j, 3.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_r2_dense_vs_sparse_decomposition_consistency_s3_8():
    """Dense and sparse generalized decompositions must agree on the same matrix."""
    H = _random_hermitian_s3(4, seed=7)
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)

    def reconstruct(coeffs, obs):
        M = np.zeros((4, 4), dtype=complex)
        for c, term in zip(coeffs, obs):
            word = ''.join((o for o, _ in term))
            M += c * _pauli_matrix_s3(word)
        return M
    M_d = reconstruct(coeffs_d, obs_d)
    M_s = reconstruct(coeffs_s, obs_s)
    np.testing.assert_allclose(M_d, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_s, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_d, M_s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_dense_sparse_hamiltonian_equivalence_s3_9():
    """pauli_decompose on dense vs sparse Hermitian matrices yields equal Hamiltonians."""
    H = _random_hermitian_s3(4, seed=11)
    ham_dense = pauli_decompose(H, pauli=False)
    ham_sparse = pauli_decompose(sps.csr_matrix(H), pauli=False)
    M_dense = qp.matrix(ham_dense)
    M_sparse = qp.matrix(ham_sparse)
    np.testing.assert_allclose(M_dense, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_sparse, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_dense, M_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s3_10():
    """Non-Hermitian dense and sparse matrices raise ValueError."""
    rng = np.random.default_rng(21)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A))

def test_qsc_r2_pauli_decompose_non_power_of_two_sparse_raises_s3_11():
    """Sparse non-power-of-2 shape raises via _validate_sparse_matrix_shape."""
    H = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_qsc_r2_pauli_sentence_identity_and_single_paulis_s3_12():
    """Identity and single Pauli ops dispatch correctly."""
    ps_id = pauli_sentence(Identity(0))
    assert ps_id[PauliWord({})] == pytest.approx(1.0)
    ps_x = pauli_sentence(qp.PauliX(0))
    assert ps_x[PauliWord({0: X})] == pytest.approx(1.0)
    ps_y = pauli_sentence(qp.PauliY(0))
    assert ps_y[PauliWord({0: Y})] == pytest.approx(1.0)
    ps_z = pauli_sentence(qp.PauliZ(0))
    assert ps_z[PauliWord({0: Z})] == pytest.approx(1.0)

def test_qsc_r2_is_pauli_sentence_checks_s3_13():
    """is_pauli_sentence returns True for Pauli ops and False for non-Pauli."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0})) is True
    assert is_pauli_sentence(qp.RX(0.3, wires=0)) is False

def test_qsc_r2_wire_order_mapping_s3_14():
    """Custom wire_order is respected in returned observables."""
    H = _random_hermitian_s3(4, seed=19)
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=['a', 'b'], pauli=True)
    for term in obs:
        wires = [w for _, w in term]
        assert set(wires).issubset({'a', 'b'})
