# === Segment 0 ===
"""Comprehensive tests for pennylane.pauli.conversion."""

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli import conversion as conv
from pennylane.pauli.conversion import (
    _check_hermitian_sparse,
    _generalized_pauli_decompose,
    _generalized_pauli_decompose_sparse,
    _validate_and_normalize_decomposition_inputs,
    _validate_sparse_matrix_shape,
    is_pauli_sentence,
    pauli_decompose,
    pauli_sentence,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dense_reconstruct(coeffs, ops):
    """Reconstruct dense matrix from coeffs and operator list."""
    total = 0
    for c, o in zip(coeffs, ops):
        total = total + c * qp.matrix(o)
    return total


def _ps_to_matrix(ps, n):
    """Dense matrix for a PauliSentence acting on wires 0..n-1."""
    total = np.zeros((2**n, 2**n), dtype=complex)
    for pw, coeff in ps.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(n):
            char = pw.get(wire, conv.I)
            op = conv.op_map[char](wire)
            mat = np.kron(mat, qp.matrix(op))
        total = total + coeff * mat
    return total


# ---------------------------------------------------------------------------
# _validate_and_normalize_decomposition_inputs
# ---------------------------------------------------------------------------

class TestValidateAndNormalize:
    def test_valid_square_no_wire_order(self):
        n, wo = _validate_and_normalize_decomposition_inputs((4, 4))
        assert n == 2
        assert wo == range(2)

    def test_valid_square_with_wire_order(self):
        n, wo = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=["a", "b", "c"])
        assert n == 3
        assert wo == ["a", "b", "c"]

    @pytest.mark.parametrize("shape", [(2, 3), (4, 2), (1, 2)])
    def test_non_square_raises(self, shape):
        with pytest.raises(ValueError, match="should be square"):
            _validate_and_normalize_decomposition_inputs(shape)

    @pytest.mark.parametrize("shape", [(3, 3), (6, 6), (5, 5)])
    def test_non_power_of_two_raises(self, shape):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_and_normalize_decomposition_inputs(shape)

    def test_sparse_empty_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=["a"])

    def test_single_qubit(self):
        n, wo = _validate_and_normalize_decomposition_inputs((2, 2))
        assert n == 1
        assert wo == range(1)


# ---------------------------------------------------------------------------
# _validate_sparse_matrix_shape
# ---------------------------------------------------------------------------

class TestValidateSparseShape:
    def test_valid(self):
        assert _validate_sparse_matrix_shape((4, 4)) is None

    def test_empty(self):
        with pytest.raises(ValueError, match="empty matrix"):
            _validate_sparse_matrix_shape((0, 0))

    def test_non_square(self):
        with pytest.raises(ValueError, match="should be square"):
            _validate_sparse_matrix_shape((2, 4))

    def test_non_power_of_two(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_sparse_matrix_shape((3, 3))


# ---------------------------------------------------------------------------
# _check_hermitian_sparse
# ---------------------------------------------------------------------------

class TestCheckHermitianSparse:
    def test_hermitian_ok(self):
        H = sps.csr_matrix([[1, 1j], [-1j, 2]])
        _check_hermitian_sparse(H)  # no exception

    def test_non_hermitian_raises(self):
        H = sps.csr_matrix([[1, 2], [0, 1]])
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(H)

    def test_negative_imag_ok(self):
        H = sps.coo_matrix([[0, -1j], [1j, 0]])
        _check_hermitian_sparse(H)

    def test_sparse_array(self):
        H = sps.csr_array([[1, 2], [2, 3]])
        _check_hermitian_sparse(H)

    def test_tolerance_small_diff_ok(self):
        H = sps.csr_matrix(np.array([[1, 2], [2 + 1e-10, 3]], dtype=complex))
        _check_hermitian_sparse(H)  # within 1e-8 tolerance

    def test_diff_above_tolerance_raises(self):
        H = sps.csr_matrix(np.array([[1, 2], [2 + 1e-6, 3]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(H)


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose (dense)
# ---------------------------------------------------------------------------

class TestGeneralizedDense:
    def test_example_matrix(self):
        A = np.array(
            [[-2, -2 + 1j, -2, -2], [-2 - 1j, 0, 0, -1], [-2, 0, -2, -1], [-2, -1, -1, 1j]]
        )
        coeffs, obs = _generalized_pauli_decompose(A)
        expected_coeffs = np.array(
            [
                -1.0 + 0.25j,
                -1.5,
                -0.5,
                -1.0 - 0.25j,
                -1.5,
                -1.0,
                -0.5,
                1.0,
                -0.25j,
                -0.5,
                -0.5,
                0.25j,
            ]
        )
        assert np.allclose(coeffs, expected_coeffs)
        expected_words = [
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
        assert [repr(o) for o in obs] == expected_words
        # Reconstruct matrix
        assert np.allclose(_dense_reconstruct(coeffs, obs), A)

    def test_reconstruction_random_complex(self):
        rng = np.random.default_rng(0)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        coeffs, obs = _generalized_pauli_decompose(A)
        assert np.allclose(_dense_reconstruct(coeffs, obs), A)
        assert np.all(np.iscomplexobj(coeffs))

    def test_pauli_true_returns_tuples(self):
        A = np.array([[-2, -2 + 1j], [-2 - 1j, 0]])
        coeffs, terms = _generalized_pauli_decompose(A, pauli=True)
        for term in terms:
            assert isinstance(term, list)
            for char, wire in term:
                assert char in "IXYZ"
                assert wire in (0, 1)
        assert len(coeffs) == len(terms)

    def test_wire_order_custom(self):
        A = np.eye(4)
        coeffs, obs = _generalized_pauli_decompose(A, wire_order=["a", "b"], pauli=True)
        assert obs == [[("I", "a"), ("I", "b")]]
        assert np.allclose(coeffs, [1.0])

    def test_hide_identity(self):
        X0 = np.kron(qp.matrix(qp.PauliX(0)), np.eye(2))
        coeffs, obs = _generalized_pauli_decompose(X0, hide_identity=True, pauli=True)
        assert obs == [[("X", 0)]]
        assert np.allclose(coeffs, [1.0])

    def test_hide_identity_keeps_identity_when_only_identity(self):
        A = np.eye(4)
        coeffs, obs = _generalized_pauli_decompose(A, hide_identity=True, pauli=True)
        assert obs == [[("I", 0), ("I", 1)]]
        assert np.allclose(coeffs, [1.0])

    def test_no_hide_identity_includes_identity(self):
        X0 = np.kron(qp.matrix(qp.PauliX(0)), np.eye(2))
        coeffs, obs = _generalized_pauli_decompose(X0, hide_identity=False, pauli=True)
        assert obs == [[("X", 0), ("I", 1)]]

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _generalized_pauli_decompose(np.zeros((2, 4)))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose(np.eye(3))

    def test_incompatible_wire_order_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _generalized_pauli_decompose(np.eye(4), wire_order=[0])

    def test_padding_rectangular(self):
        A = np.array([[-2, -2 + 1j]])
        coeffs, obs = _generalized_pauli_decompose(A, padding=True, pauli=True)
        assert np.allclose(coeffs, [-1.0, -1.0 + 0.5j, -0.5 - 1j, -1.0])
        assert obs == [[("I", 0)], [("X", 0)], [("Y", 0)], [("Z", 0)]]

    def test_padding_non_power_square(self):
        coeffs, obs = _generalized_pauli_decompose(np.eye(3), padding=True, pauli=True)
        assert obs == [[("I", 0), ("I", 1)], [("I", 0), ("Z", 1)], [("Z", 0), ("I", 1)], [("Z", 0), ("Z", 1)]]
        assert np.allclose(coeffs, [0.75, 0.25, 0.25, -0.25])

    def test_padding_already_power_square_noop(self):
        coeffs, obs = _generalized_pauli_decompose(np.eye(4), padding=True)
        assert len(coeffs) == 1

    def test_zero_matrix_padding_raises(self):
        with pytest.raises(ValueError, match="at least one array"):
            _generalized_pauli_decompose(np.zeros((3, 3)), padding=True, pauli=True)

    def test_zero_matrix_raises_stack_error(self):
        with pytest.raises(ValueError, match="at least one array"):
            _generalized_pauli_decompose(np.zeros((2, 2)))

    def test_pauli_false_returns_operators(self):
        coeffs, obs = _generalized_pauli_decompose(qp.matrix(qp.PauliX(0)) + qp.matrix(qp.PauliZ(0)))
        assert all(isinstance(o, qp.operation.Operator) for o in obs)
        assert np.allclose(coeffs, [1.0, 1.0])

    def test_single_qubit_identity_with_custom_wire(self):
        coeffs, obs = _generalized_pauli_decompose(np.eye(2), wire_order=["a"], pauli=True)
        assert obs == [[("I", "a")]]
        assert np.allclose(coeffs, [1.0])

    def test_coefficients_complex_dtype(self):
        coeffs, _ = _generalized_pauli_decompose(np.eye(2))
        assert np.iscomplexobj(coeffs)

    @pytest.mark.parametrize("op", [PauliX(0), PauliY(0), PauliZ(0), Identity(0)])
    def test_single_pauli_operators(self, op):
        coeffs, obs = _generalized_pauli_decompose(qp.matrix(op))
        assert len(coeffs) == 1
        assert np.allclose(coeffs, [1.0])
        assert obs == [op]

    def test_list_input(self):
        coeffs, obs = _generalized_pauli_decompose([[1, 0], [0, -1]])
        assert np.allclose(coeffs, [1.0])
        assert obs == [PauliZ(0)]

    def test_three_qubit_reconstruction(self):
        rng = np.random.default_rng(7)
        A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        coeffs, obs = _generalized_pauli_decompose(A)
        assert len(coeffs) == 64
        assert np.allclose(_dense_reconstruct(coeffs, obs), A)

    def test_wire_order_reconstruction(self):
        rng = np.random.default_rng(8)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        coeffs, obs = _generalized_pauli_decompose(A, wire_order=["b", "a"])
        rebuilt = sum(c * qp.matrix(o, wire_order=["b", "a"]) for c, o in zip(coeffs, obs))
        assert np.allclose(rebuilt, A)

    def test_float32_input_still_complex_coeffs(self):
        A = np.array([[1, 0], [0, -1]], dtype=np.float32)
        coeffs, obs = _generalized_pauli_decompose(A, pauli=True)
        assert obs == [[("Z", 0)]]
        assert np.allclose(coeffs, [1.0])


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose_sparse
# ---------------------------------------------------------------------------

class TestGeneralizedSparse:
    def test_example(self):
        M = np.array(
            [[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]], dtype=complex
        )
        coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), wire_order=[0, 1])
        assert np.allclose(coeffs, [1.0, 0.5])
        assert obs == [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ Identity(1)]

    def test_reconstruction_random_hermitian(self):
        rng = np.random.default_rng(1)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H = (A + A.conj().T) / 2
        coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(H))
        assert np.allclose(_dense_reconstruct(coeffs, obs), H)

    def test_reconstruction_non_hermitian(self):
        rng = np.random.default_rng(2)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(A))
        assert np.allclose(_dense_reconstruct(coeffs, obs), A)

    def test_pauli_true(self):
        M = sps.csr_matrix([[1, 0], [0, -1]])
        coeffs, terms = _generalized_pauli_decompose_sparse(M, pauli=True)
        assert terms == [[("Z", 0)]]
        assert np.allclose(coeffs, [1.0])

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0)))

    def test_zero_shape(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((2, 2)), pauli=True)
        assert len(coeffs) == 0
        assert terms == []

    def test_zero_shape_non_pauli(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((2, 2)))
        assert len(coeffs) == 0
        assert terms == []
        assert np.iscomplexobj(coeffs)

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.zeros((2, 3))))

    def test_non_power_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.zeros((3, 3))))

    def test_padding_rectangular(self):
        M = np.array([[-2, -2 + 1j]])
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), padding=True, pauli=True)
        assert len(coeffs) == 4
        # terms ordering may differ from dense; check set
        assert {tuple(t) for t in terms} == {
            (("I", 0),),
            (("Z", 0),),
            (("X", 0),),
            (("Y", 0),),
        }

    def test_padding_zero_matrix(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(np.zeros((3, 3))), padding=True, pauli=True
        )
        assert len(coeffs) == 0
        assert terms == []

    def test_padding_empty_0x0(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(np.zeros((0, 0))), padding=True, pauli=True
        )
        assert len(coeffs) == 0
        assert terms == []

    def test_custom_wire_order(self):
        M = sps.csr_matrix(np.eye(2))
        coeffs, terms = _generalized_pauli_decompose_sparse(M, wire_order=["q"], pauli=True)
        assert terms == [[("I", "q")]]

    def test_hide_identity(self):
        M = sps.csr_matrix(np.kron(qp.matrix(qp.PauliX(0)), np.eye(2)))
        coeffs, terms = _generalized_pauli_decompose_sparse(M, hide_identity=True, pauli=True)
        assert terms == [[("X", 0)]]

    def test_hide_identity_only_identity(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(np.eye(2)), hide_identity=True, pauli=True
        )
        assert terms == [[("I", 0)]]
        assert np.allclose(coeffs, [1.0])

    def test_duplicate_entries_summed(self):
        r = sps.coo_matrix(([1.0, 2.0], ([0, 0], [0, 0])), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(r, pauli=True)
        assert np.allclose(coeffs, [1.5, 1.5])
        assert {tuple(t) for t in terms} == {(("I", 0),), (("Z", 0),)}

    def test_eliminate_zeros(self):
        r = sps.coo_matrix(([0.0, 0.0], ([0, 1], [0, 1])), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(r, pauli=True)
        assert len(coeffs) == 0

    def test_non_pauli_operators_created(self):
        coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(2)))
        assert obs == [Identity(0)]
        assert np.allclose(coeffs, [1.0])

    def test_matches_dense_on_hermitian(self):
        rng = np.random.default_rng(3)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H = (A + A.conj().T) / 2
        d_coeffs, d_obs = _generalized_pauli_decompose(H, pauli=True)
        s_coeffs, s_terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
        d_map = {tuple(t): c for c, t in zip(d_coeffs, d_obs)}
        s_map = {tuple(t): c for c, t in zip(s_coeffs, s_terms)}
        assert set(d_map) == set(s_map)
        for k in d_map:
            assert np.allclose(d_map[k], s_map[k])

    @pytest.mark.parametrize("op", [PauliX(0), PauliY(0), PauliZ(0), Identity(0)])
    def test_single_pauli_operators(self, op):
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(qp.matrix(op)), pauli=True)
        assert np.allclose(coeffs, [1.0])
        assert len(terms) == 1

    def test_three_qubit_matches_dense(self):
        rng = np.random.default_rng(12)
        A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        H = (A + A.conj().T) / 2
        d_coeffs, d_obs = _generalized_pauli_decompose(H, pauli=True)
        s_coeffs, s_terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
        d_map = {tuple(t): c for c, t in zip(d_coeffs, d_obs)}
        s_map = {tuple(t): c for c, t in zip(s_coeffs, s_terms)}
        assert len(d_map) == 64
        assert set(d_map) == set(s_map)
        for k in d_map:
            assert np.allclose(d_map[k], s_map[k])

    def test_wire_order_reconstruction(self):
        rng = np.random.default_rng(13)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        coeffs, obs = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(A), wire_order=["b", "a"]
        )
        rebuilt = sum(c * qp.matrix(o, wire_order=["b", "a"]) for c, o in zip(coeffs, obs))
        assert np.allclose(rebuilt, A)

    def test_non_power_square_raises_without_padding(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(3)))

    def test_hide_identity_with_mixed_terms(self):
        H = np.kron(qp.matrix(PauliX(0)), np.eye(2)) + np.kron(np.eye(2), qp.matrix(PauliZ(1)))
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix(H), hide_identity=True, wire_order=["a", "b"], pauli=True
        )
        assert {tuple(t) for t in terms} == {(("X", "a"),), (("Z", "b"),)}
        assert np.allclose(coeffs, [1.0, 1.0])


# ---------------------------------------------------------------------------
# pauli_decompose (public)
# ---------------------------------------------------------------------------

class TestPauliDecompose:
    def test_dense_hamiltonian_reconstruction(self):
        rng = np.random.default_rng(4)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H = (A + A.conj().T) / 2
        res = pauli_decompose(H)
        assert isinstance(res, LinearCombination)
        assert np.allclose(_dense_reconstruct(res.coeffs, res.ops), H)

    def test_pauli_true_returns_sentence(self):
        rng = np.random.default_rng(5)
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        H = (A + A.conj().T) / 2
        ps = pauli_decompose(H, pauli=True)
        assert isinstance(ps, PauliSentence)
        assert np.allclose(_ps_to_matrix(ps, 1), H)

    def test_coeffs_real_when_hermitian_checked(self):
        H = np.array([[1, 1j], [-1j, 2]], dtype=complex)
        res = pauli_decompose(H)
        assert not np.iscomplexobj(res.coeffs)

    def test_check_hermitian_false_allows_complex_coeffs(self):
        A = np.array([[0, 1], [0, 0]], dtype=complex)
        res = pauli_decompose(A, check_hermitian=False)
        assert np.iscomplexobj(res.coeffs)
        assert np.allclose(_dense_reconstruct(res.coeffs, res.ops), A)

    def test_non_hermitian_raises(self):
        A = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(A)

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="shape"):
            pauli_decompose(np.zeros((2, 4)))

    def test_shape_not_2n_n_hermitian_check_raises(self):
        with pytest.raises(ValueError, match="shape"):
            pauli_decompose(np.eye(3))

    def test_non_power_two_without_hermitian_check_pads(self):
        res = pauli_decompose(np.eye(3), check_hermitian=False)
        padded = np.eye(4)
        padded[3, 3] = 0.0
        assert np.allclose(_dense_reconstruct(res.coeffs, res.ops), padded)

    def test_wire_order(self):
        H = np.array([[1, 0], [0, -1]])
        res = pauli_decompose(H, wire_order=["a"], pauli=True)
        assert list(res.keys()) == [PauliWord({"a": "Z"})]

    def test_hide_identity(self):
        H = np.eye(4)
        res = pauli_decompose(H, hide_identity=True, pauli=True)
        # Identity-only term should still be retained as I
        assert list(res.keys()) == [PauliWord({})]

    def test_sparse_hamiltonian_reconstruction(self):
        rng = np.random.default_rng(6)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H = (A + A.conj().T) / 2
        res = pauli_decompose(sps.csr_matrix(H))
        assert isinstance(res, LinearCombination)
        assert np.allclose(_dense_reconstruct(res.coeffs, res.ops), H)

    def test_sparse_pauli_true(self):
        H = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
        ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
        assert ps == PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0})

    def test_sparse_non_hermitian_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(sps.csr_matrix([[1, 2], [3, 4]]))

    def test_sparse_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            pauli_decompose(sps.csr_matrix(np.zeros((2, 3))))

    def test_sparse_empty_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            pauli_decompose(sps.csr_matrix(np.zeros((0, 0))))

    def test_sparse_check_hermitian_false(self):
        A = np.array([[0, 1], [0, 0]], dtype=complex)
        res = pauli_decompose(sps.csr_matrix(A), check_hermitian=False)
        assert np.allclose(_dense_reconstruct(res.coeffs, res.ops), A)

    def test_sparse_zero_matrix_hermitian(self):
        res = pauli_decompose(sps.csr_matrix(np.zeros((2, 2))))
        assert isinstance(res, LinearCombination)
        assert len(res.coeffs) == 0

    def test_sparse_zero_matrix_pauli_true(self):
        ps = pauli_decompose(sps.csr_matrix(np.zeros((2, 2))), pauli=True)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 0

    @pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
    def test_sparse_formats(self, fmt):
        H = np.array([[1, 1j], [-1j, -1]])
        sparse = getattr(sps, f"{fmt}_matrix")(H)
        ps = pauli_decompose(sparse, pauli=True)
        assert np.allclose(_ps_to_matrix(ps, 1), H)

    def test_dense_and_sparse_agree(self):
        rng = np.random.default_rng(14)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H = (A + A.conj().T) / 2
        dense = pauli_decompose(H, pauli=True)
        sparse = pauli_decompose(sps.csr_matrix(H), pauli=True)
        assert dense.keys() == sparse.keys()
        for pw in dense:
            assert np.allclose(dense[pw], sparse[pw])

    def test_sparse_wire_order(self):
        H = np.array([[1, 0], [0, -1]])
        ps = pauli_decompose(sps.csr_matrix(H), wire_order=['q'], pauli=True)
        assert list(ps.keys()) == [PauliWord({'q': 'Z'})]

    def test_sparse_csr_array_supported(self):
        H = np.array([[1, 0], [0, -1]])
        res = pauli_decompose(sps.csr_array(H), pauli=True)
        assert np.allclose(_ps_to_matrix(res, 1), H)

    def test_sparse_rectangular_raises_even_without_hermitian_check(self):
        # _validate_sparse_matrix_shape always runs for sparse inputs
        M = sps.csr_matrix([[1, 2, 3], [4, 5, 6]])
        with pytest.raises(ValueError, match="should be square"):
            pauli_decompose(M, check_hermitian=False)

    def test_dense_identity_hamiltonian_pauli_true(self):
        ps = pauli_decompose(np.eye(4), pauli=True)
        assert ps == PauliSentence({PauliWord({}): 1.0})

    def test_no_queueing_during_decompose(self):
        H = np.array([[1, 0], [0, -1]])
        res = pauli_decompose(H)
        assert isinstance(res, LinearCombination)
        assert len(res.ops) == 1


# ---------------------------------------------------------------------------
# pauli_sentence
# ---------------------------------------------------------------------------

class TestPauliSentence:
    def test_pauli_word(self):
        pw = PauliWord({0: "X"})
        ps = pauli_sentence(pw)
        assert ps == PauliSentence({pw: 1.0})

    def test_pauli_sentence_identity(self):
        ps = PauliSentence({PauliWord({0: "Y"}): 2.0})
        assert pauli_sentence(ps) is ps

    def test_pauli_x(self):
        assert pauli_sentence(PauliX(0)) == PauliSentence({PauliWord({0: "X"}): 1.0})

    def test_pauli_y(self):
        assert pauli_sentence(PauliY(1)) == PauliSentence({PauliWord({1: "Y"}): 1.0})

    def test_pauli_z(self):
        assert pauli_sentence(PauliZ(2)) == PauliSentence({PauliWord({2: "Z"}): 1.0})

    def test_identity_op(self):
        assert pauli_sentence(Identity(0)) == PauliSentence({PauliWord({}): 1.0})

    def test_prod(self):
        op = Prod(PauliX(0), PauliZ(1))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: "X", 1: "Z"}): 1.0})

    def test_sprod(self):
        op = SProd(2j, PauliX(0))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: "X"}): 2j})

    def test_linear_combination(self):
        op = LinearCombination([2.0, 3.0], [PauliX(0), PauliZ(1)])
        ps = pauli_sentence(op)
        assert ps == PauliSentence(
            {PauliWord({0: "X"}): 2.0, PauliWord({1: "Z"}): 3.0}
        )

    def test_sum(self):
        op = Sum(PauliX(0), PauliY(1))
        ps = pauli_sentence(op)
        assert ps == PauliSentence({PauliWord({0: "X"}): 1.0, PauliWord({1: "Y"}): 1.0})

    def test_sum_nested(self):
        op = PauliX(0) + PauliZ(1) + PauliY(0)
        ps = pauli_sentence(op)
        assert ps == PauliSentence(
            {PauliWord({0: "X"}): 1.0, PauliWord({1: "Z"}): 1.0, PauliWord({0: "Y"}): 1.0}
        )

    def test_hamiltonian_with_pauli_terms(self):
        H = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliZ(1)])
        ps = pauli_sentence(H)
        assert ps == PauliSentence({PauliWord({0: "X"}): 1.0, PauliWord({1: "Z"}): 2.0})

    def test_pauli_rep_fast_path(self):
        # Operators like PauliX have a pauli_rep and should be returned directly
        op = PauliX(0)
        assert op.pauli_rep is not None
        assert pauli_sentence(op) == op.pauli_rep

    def test_unsupported_op_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.RX(0.1, 0))

    def test_unsupported_sum_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.RX(0.1, 0) + qp.PauliX(0))

    def test_unsupported_linear_combination_raises(self):
        op = LinearCombination([1.0, 2.0], [PauliX(0), qp.RX(0.1, 1)])
        assert op.pauli_rep is None
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(op)

    def test_unsupported_sprod_raises(self):
        op = SProd(2.0, qp.RX(0.1, 0))
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(op)

    def test_prod_with_identity_factor(self):
        op = Prod(PauliX(0), Identity(1))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: "X"}): 1.0})

    def test_all_identities_prod(self):
        op = Prod(Identity(0), Identity(1))
        assert pauli_sentence(op) == PauliSentence({PauliWord({}): 1.0})

    def test_sum_with_identity(self):
        op = Sum(Identity(0), PauliX(1))
        assert pauli_sentence(op) == PauliSentence(
            {PauliWord({}): 1.0, PauliWord({1: "X"}): 1.0}
        )

    def test_sprod_of_prod(self):
        op = SProd(2.0, Prod(PauliX(0), PauliZ(1)))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: "X", 1: "Z"}): 2.0})

    def test_nested_sprod(self):
        op = SProd(2.0, SProd(3.0, PauliZ(0)))
        assert pauli_sentence(op) == PauliSentence({PauliWord({0: "Z"}): 6.0})

    def test_sprod_of_sum(self):
        op = SProd(3.0, Sum(PauliX(0), PauliY(1)))
        assert pauli_sentence(op) == PauliSentence(
            {PauliWord({0: "X"}): 3.0, PauliWord({1: "Y"}): 3.0}
        )

    def test_prod_with_non_pauli_raises(self):
        op = Prod(PauliX(0), qp.RX(0.1, 1))
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(op)

    def test_sum_with_non_pauli_raises(self):
        op = Sum(PauliX(0), qp.RX(0.1, 1))
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(op)

    def test_sprod_does_not_mutate_base_pauli_rep(self):
        base = PauliX(0)
        op = SProd(2.0, base)
        ps = pauli_sentence(op)
        assert ps == PauliSentence({PauliWord({0: "X"}): 2.0})
        # Base operator's pauli_rep remains unscaled
        assert base.pauli_rep == PauliSentence({PauliWord({0: "X"}): 1.0})


# ---------------------------------------------------------------------------
# is_pauli_sentence
# ---------------------------------------------------------------------------

class TestIsPauliSentence:
    def test_pauli_op(self):
        assert is_pauli_sentence(PauliX(0)) is True

    def test_pauli_arithmetic(self):
        assert is_pauli_sentence(PauliX(0) + PauliY(1)) is True

    def test_non_pauli_op(self):
        assert is_pauli_sentence(qp.RX(0.1, 0)) is False

    def test_pauli_sentence_object(self):
        assert is_pauli_sentence(PauliSentence({PauliWord({0: "X"}): 1.0})) is True


# ---------------------------------------------------------------------------
# _pauli_sentence dispatch internals
# ---------------------------------------------------------------------------

class TestPauliSentenceDispatch:
    def test_default_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            conv._pauli_sentence(qp.RX(0.1, 0))

    def test_pauli_x_dispatch(self):
        assert conv._pauli_sentence(PauliX(3)) == PauliSentence({PauliWord({3: "X"}): 1.0})

    def test_pauli_y_dispatch(self):
        assert conv._pauli_sentence(PauliY(3)) == PauliSentence({PauliWord({3: "Y"}): 1.0})

    def test_pauli_z_dispatch(self):
        assert conv._pauli_sentence(PauliZ(3)) == PauliSentence({PauliWord({3: "Z"}): 1.0})

    def test_identity_dispatch(self):
        assert conv._pauli_sentence(Identity(3)) == PauliSentence({PauliWord({}): 1.0})

    def test_prod_dispatch(self):
        op = Prod(PauliX(0), PauliY(1))
        assert conv._pauli_sentence(op) == PauliSentence({PauliWord({0: "X", 1: "Y"}): 1.0})

    def test_sprod_dispatch(self):
        op = SProd(-3.5, PauliZ(0))
        assert conv._pauli_sentence(op) == PauliSentence({PauliWord({0: "Z"}): -3.5})

    def test_sum_dispatch(self):
        op = Sum(PauliX(0), PauliY(1))
        assert conv._pauli_sentence(op) == PauliSentence(
            {PauliWord({0: "X"}): 1.0, PauliWord({1: "Y"}): 1.0}
        )

    def test_linear_combination_dispatch(self):
        op = LinearCombination([1.0, 2.0], [PauliX(0), PauliZ(1)])
        assert conv._pauli_sentence(op) == op._build_pauli_rep()

    def test_linear_combination_bad_ops(self):
        op = LinearCombination([1.0], [qp.RX(0.1, 0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            conv._pauli_sentence(op)

    def test_sum_dispatch_with_identity(self):
        op = Sum(Identity(0), PauliZ(1))
        assert conv._pauli_sentence(op) == PauliSentence(
            {PauliWord({}): 1.0, PauliWord({1: "Z"}): 1.0}
        )

    def test_sprod_dispatch_complex_scalar(self):
        op = SProd(1j, PauliY(2))
        assert conv._pauli_sentence(op) == PauliSentence({PauliWord({2: "Y"}): 1j})

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli import conversion as conv
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _pauli_matrix(word):
    """Explicit 2**n x 2**n matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_ps(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence over n_qubits wires."""
    total = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
    for pw, coeff in ps.items():
        word = ''.join((pw[pw.wires[i]] if i in pw else 'I' for i in range(n_qubits)))
        total += complex(coeff) * _pauli_matrix(word)
    return total

def _reconstruct_from_ham(ham, n_qubits):
    """Reconstruct dense matrix from a qp.Hamiltonian."""
    total = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
    for coeff, op in zip(ham.coeffs, ham.ops):
        total += complex(coeff) * qp.matrix(op, wire_order=range(n_qubits))
    return total

def test_qsc_r1_check_hermitian_sparse_nonhermitian_complex_offdiag_s1_1():
    """AIC-COLLAPSED: H.transpose().conjugate() must NOT collapse to identity.

    Use a sparse matrix whose transpose-conjugate is genuinely different from
    itself (complex, non-symmetric off-diagonals) so the adjoint branch is
    exercised with a distinguishing input and the ValueError contract fires.
    """
    data = np.array([1.0 + 0j, 1.0 + 2j, 1.0 + 2j, -1.0 + 0j], dtype=complex)
    H = sps.csr_matrix((data, ([0, 0, 1, 1], [0, 1, 0, 1])), shape=(2, 2))
    adjoint = H.getH() if hasattr(H, 'getH') else H.transpose().conjugate()
    assert not np.allclose(H.toarray(), adjoint.toarray())
    assert np.abs((H - adjoint).toarray()).max() > 1e-08
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r1_check_hermitian_sparse_adjoint_branch_distinguishing_s1_2():
    """AIC-COLLAPSED: exercise the explicit `H.transpose().conjugate()` fallback
    with a distinguishing complex non-symmetric sparse matrix.

    We wrap a sparse matrix in a tiny shim that hides `getH` so the fallback
    branch is taken, and verify the adjoint is non-trivial and the check raises.
    """

    class _NoGetH:

        def __init__(self, mat):
            self._m = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH hidden')
            return getattr(self._m, name)

        def __sub__(self, other):
            return self._m - other
    data = np.array([0.5 + 0.3j, 2.0 - 1j, -1.0 + 0.7j, 0.2 - 0.4j], dtype=complex)
    H = sps.csr_matrix((data, ([0, 0, 1, 1], [0, 1, 0, 1])), shape=(2, 2))
    fallback_adj = H.transpose().conjugate()
    assert not np.allclose(H.toarray(), fallback_adj.toarray())
    assert np.abs((H - fallback_adj).toarray()).max() > 1e-08
    shim = _NoGetH(H)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(shim)

def test_qsc_r1_validate_and_normalize_inputs_contracts_s1_3():
    """_validate_and_normalize_decomposition_inputs: exact return values and
    documented exception contracts."""
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_matrix_shape_contracts_s1_4():
    """_validate_sparse_matrix_shape: exact exception contracts."""
    _validate_sparse_matrix_shape((2, 2))
    _validate_sparse_matrix_shape((8, 8))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_pauli_decompose_nonhermitian_raises_s1_5():
    """pauli_decompose: non-Hermitian dense and sparse inputs raise ValueError."""
    H = np.array([[0, 1 + 2j], [1 + 2j, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)
    H_sparse = sps.csr_matrix(H)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H_sparse, check_hermitian=True)

def test_qsc_r1_pauli_decompose_wire_order_s1_6():
    """pauli_decompose respects a custom wire_order."""
    H = _pauli_matrix('XZ')
    ps = pauli_decompose(H, pauli=True, wire_order=['a', 'b'])
    pw = PauliWord({'a': 'X', 'b': 'Z'})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_invalid_raises_s1_7():
    """pauli_sentence: non-Pauli operator raises ValueError."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.RX(0.3, wires=0))

def test_qsc_r1_is_pauli_sentence_s1_8():
    """is_pauli_sentence: True for Pauli-based ops, False for non-Pauli ops."""
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(PauliWord({0: 'X'})) is True
    assert is_pauli_sentence(PauliSentence({PauliWord({0: 'X'}): 1.0})) is True
    assert is_pauli_sentence(Prod(PauliX(0), PauliZ(1))) is True
    assert is_pauli_sentence(qp.RX(0.3, wires=0)) is False

def test_qsc_r1_pauli_decompose_complex_phase_operator_s1_9():
    """Complex-phase operator (non-Hermitian, check_hermitian=False) preserves
    exact imaginary coefficients."""
    S = np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex)
    ps = pauli_decompose(S, pauli=True, check_hermitian=False)
    recon = _reconstruct_from_ps(ps, 1)
    np.testing.assert_allclose(recon, S, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps.get(PauliWord({}), 0.0), (1 + 1j) / 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps.get(PauliWord({0: 'Z'}), 0.0), (1 - 1j) / 2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_empty_sparse_raises_s1_10():
    """Empty sparse matrix raises ValueError."""
    empty = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(empty, check_hermitian=False)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli import conversion as conv
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _pauli_matrix_s2(word):
    """Explicit 2**n x 2**n matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_ps_s2(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence over n_qubits wires.

    Handles PauliWords whose wires are a subset of range(n_qubits) by
    filling missing positions with identity.
    """
    total = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
    for pw, coeff in ps.items():
        labels = ['I'] * n_qubits
        for w, o in pw.items():
            labels[int(w)] = o
        word = ''.join(labels)
        total += complex(coeff) * _pauli_matrix_s2(word)
    return total

def _reconstruct_from_ham_s2(ham, n_qubits):
    """Reconstruct dense matrix from a qp.Hamiltonian."""
    total = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
    for coeff, op in zip(ham.coeffs, ham.ops):
        total += complex(coeff) * qp.matrix(op, wire_order=range(n_qubits))
    return total

def test_qsc_r1_generalized_pauli_decompose_complex_hermitian_s2_1():
    """_generalized_pauli_decompose: exact reconstruction of a complex Hermitian
    matrix with nonzero imaginary off-diagonals (non-degenerate input)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    recon = _reconstruct_from_ps_s2(ps, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_matches_dense_s2_2():
    """Differential cross-path: sparse and dense decompositions agree on the
    same complex Hermitian input (O4)."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    c_dense, o_dense = _generalized_pauli_decompose(H, pauli=True)
    c_sparse, o_sparse = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    ps_dense = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(c_dense, o_dense)})
    ps_sparse = PauliSentence({PauliWord({w: o for o, w in t}): c for c, t in zip(c_sparse, o_sparse)})
    np.testing.assert_allclose(_reconstruct_from_ps_s2(ps_dense, 2), _reconstruct_from_ps_s2(ps_sparse, 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_reconstruct_from_ps_s2(ps_sparse, 2), H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_dense_complex_hermitian_s2_3():
    """pauli_decompose: exact reconstruction of a complex Hermitian matrix."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    ham = pauli_decompose(H, check_hermitian=True)
    recon = _reconstruct_from_ham_s2(ham, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)
    ps = pauli_decompose(H, pauli=True, check_hermitian=True)
    recon_ps = _reconstruct_from_ps_s2(ps, 2)
    np.testing.assert_allclose(recon_ps, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_complex_hermitian_s2_4():
    """pauli_decompose on a sparse complex Hermitian matrix."""
    rng = np.random.default_rng(13)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    ps = pauli_decompose(H_sparse, pauli=True, check_hermitian=True)
    recon = _reconstruct_from_ps_s2(ps, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli import conversion as conv
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _random_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return (A + A.conj().T) / 2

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

def test_qsc_r2_validate_inputs_non_power_of_two_raises_s3_1():
    """Line 58: non-power-of-two square shape must raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5), is_sparse=True)

def test_qsc_r2_validate_inputs_valid_power_of_two_returns_qubits_and_wires_s3_2():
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

def test_qsc_r2_validate_inputs_wire_order_mismatch_raises_s3_3():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r2_validate_sparse_shape_non_power_of_two_raises_s3_4():
    """Line 397: sparse shape validation must reject non-power-of-two dims."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))
    assert _validate_sparse_matrix_shape((2, 2)) is None
    assert _validate_sparse_matrix_shape((4, 4)) is None
    assert _validate_sparse_matrix_shape((8, 8)) is None

def test_qsc_r2_validate_sparse_shape_empty_and_rectangular_raise_s3_5():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r2_check_hermitian_sparse_hermitian_and_nonhermitian_s3_6():
    H = sps.csr_matrix(_random_hermitian(4, seed=7))
    assert _check_hermitian_sparse(H) is None
    H_bad = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)

def test_qsc_r2_dense_vs_sparse_decomposition_agreement_s3_7():
    """[O4] Dense and sparse generalized decompositions must agree exactly."""
    H = _random_hermitian(4, seed=11)
    H_sparse = sps.csr_matrix(H)
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)

    def _reconstruct(coeffs, obs):
        out = np.zeros((4, 4), dtype=complex)
        for c, term in zip(coeffs, obs):
            word = ''.join((o for o, _ in term))
            out += c * _pauli_matrix_s3(word)
        return out
    rec_d = _reconstruct(coeffs_d, obs_d)
    rec_s = _reconstruct(coeffs_s, obs_s)
    np.testing.assert_allclose(rec_d, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_s, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_d, rec_s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_roundtrip_hermitian_s3_8():
    """[O1] pauli_decompose reconstructs the original Hermitian matrix."""
    H = _random_hermitian(4, seed=13)
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat_ps = qp.matrix(ps, wire_order=[0, 1])
    np.testing.assert_allclose(mat_ps, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_matches_dense_s3_9():
    """[O4] Sparse pauli_decompose matches dense pauli_decompose."""
    H = _random_hermitian(4, seed=17)
    lc_dense = pauli_decompose(H, pauli=False)
    lc_sparse = pauli_decompose(sps.csr_matrix(H), pauli=False)
    m_dense = qp.matrix(lc_dense, wire_order=[0, 1])
    m_sparse = qp.matrix(lc_sparse, wire_order=[0, 1])
    np.testing.assert_allclose(m_dense, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(m_sparse, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(m_dense, m_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s3_10():
    H = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)
    lc = pauli_decompose(H, check_hermitian=False)
    np.testing.assert_allclose(qp.matrix(lc, wire_order=[0]), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_hermitian_raises_s3_11():
    H = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_hide_identity_s3_12():
    """hide_identity drops the identity term but preserves the rest."""
    H = _random_hermitian(4, seed=19)
    lc_full = pauli_decompose(H, hide_identity=False)
    lc_hidden = pauli_decompose(H, hide_identity=True)
    for op in lc_hidden.ops:
        assert not isinstance(op, Identity)
    m_full = qp.matrix(lc_full, wire_order=[0, 1])
    m_hidden = qp.matrix(lc_hidden, wire_order=[0, 1])
    diff = m_full - m_hidden
    np.testing.assert_allclose(diff, np.trace(diff) / 4 * np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_wire_order_s3_13():
    H = _random_hermitian(4, seed=23)
    lc = pauli_decompose(H, wire_order=['a', 'b'])
    assert set(lc.wires) == {'a', 'b'}
    mat = qp.matrix(lc, wire_order=['a', 'b'])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_padding_rectangular_s3_14():
    """Rectangular matrix with padding=True is padded to a power of two."""
    H = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    lc = pauli_decompose(H, check_hermitian=False)
    mat = qp.matrix(lc, wire_order=[0, 1])
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat[:2, :3], H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[2:, :], 0, atol=1e-07)
    np.testing.assert_allclose(mat[:, 3:], 0, atol=1e-07)

def test_qsc_r2_pauli_sentence_invalid_op_raises_s3_15():
    """Non-Pauli operator must raise ValueError."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.RX(0.3, wires=0))

def test_qsc_r2_pauli_sentence_linear_combination_non_pauli_raises_s3_16():
    """LinearCombination containing non-Pauli ops must raise."""
    lc = LinearCombination([1.0], [qp.RX(0.3, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(lc)

def test_qsc_r2_generalized_decompose_pauli_flag_returns_obs_lists_s3_17():
    """pauli=True returns list-of-(char, wire) tuples, not operators."""
    H = _random_hermitian(4, seed=29)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    assert len(coeffs) == len(obs)
    for term in obs:
        for ch, w in term:
            assert ch in 'IXYZ'
            assert w in (0, 1)

def test_qsc_r2_generalized_decompose_sparse_pauli_flag_s3_18():
    H = _random_hermitian(4, seed=31)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    assert len(coeffs) == len(obs)
    for term in obs:
        for ch, w in term:
            assert ch in 'IXYZ'
            assert w in (0, 1)

def test_qsc_r2_generalized_decompose_sparse_empty_after_elimination_s3_19():
    """Sparse matrix whose entries all cancel to zero yields empty coeffs."""
    H = sps.csr_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_r2_generalized_decompose_sparse_padding_s3_20():
    """Sparse padding pads rectangular matrix to power-of-two square."""
    H = sps.csr_matrix(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True, padding=True)
    out = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        out += c * _pauli_matrix_s3(word)
    np.testing.assert_allclose(out[:2, :3], H.toarray(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[2:, :], 0, atol=1e-07)
    np.testing.assert_allclose(out[:, 3:], 0, atol=1e-07)

def test_qsc_r2_pauli_decompose_identity_only_s3_21():
    """Identity matrix decomposes to a single identity term with coefficient 1."""
    H = np.eye(2, dtype=complex)
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_known_pauli_word_s3_22():
    """A known Pauli word decomposes to itself with coefficient 1."""
    H = _pauli_matrix_s3('XY')
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)
    assert len(lc.ops) == 1
    np.testing.assert_allclose(lc.coeffs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_complex_phase_hermitian_s3_23():
    """[I1] Hermitian matrix built from complex-phase statevector."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    H = np.outer(psi, psi.conj())
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_unitary_covariance_s3_24():
    """[O2] Decomposition is covariant under unitary conjugation."""
    H = _random_hermitian(4, seed=37)
    V = _random_unitary(4, seed=41)
    H2 = V @ H @ V.conj().T
    lc1 = pauli_decompose(H, pauli=False)
    lc2 = pauli_decompose(H2, pauli=False)
    m1 = qp.matrix(lc1, wire_order=[0, 1])
    m2 = qp.matrix(lc2, wire_order=[0, 1])
    np.testing.assert_allclose(m2, V @ m1 @ V.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_adjoint_equivariance_s3_25():
    """[O3] For Hermitian H, decomposition of H equals decomposition of H†."""
    H = _random_hermitian(4, seed=43)
    lc1 = pauli_decompose(H, pauli=False)
    lc2 = pauli_decompose(H.conj().T, pauli=False)
    m1 = qp.matrix(lc1, wire_order=[0, 1])
    m2 = qp.matrix(lc2, wire_order=[0, 1])
    np.testing.assert_allclose(m1, m2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_three_qubits_s3_26():
    """3-qubit Hermitian matrix decomposition round-trip."""
    H = _random_hermitian(8, seed=47)
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_three_qubits_s3_27():
    H = _random_hermitian(8, seed=53)
    lc = pauli_decompose(sps.csr_matrix(H), pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_odd_y_pauli_string_s3_28():
    """[I6] Pauli string with odd number of Y factors round-trips."""
    H = _pauli_matrix_s3('IY')
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)
    H2 = _pauli_matrix_s3('XYX')
    lc2 = pauli_decompose(H2, pauli=False)
    mat2 = qp.matrix(lc2, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat2, H2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_commuting_sum_s3_29():
    """[I5] Decomposition of a sum of non-commuting Pauli terms."""
    H = _pauli_matrix_s3('X') + 0.5 * _pauli_matrix_s3('Y') + 0.25 * _pauli_matrix_s3('Z')
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_returns_hamiltonian_s3_30():
    """pauli_decompose with pauli=False returns a Hamiltonian."""
    H = _random_hermitian(2, seed=59)
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)

def test_qsc_r2_pauli_decompose_pauli_true_returns_pauli_sentence_s3_31():
    H = _random_hermitian(2, seed=61)
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)

def test_qsc_r2_pauli_decompose_sparse_pauli_true_returns_pauli_sentence_s3_32():
    H = sps.csr_matrix(_random_hermitian(2, seed=67))
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    mat = qp.matrix(res, wire_order=[0])
    np.testing.assert_allclose(mat, H.toarray(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_empty_raises_s3_33():
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H)

def test_qsc_r2_pauli_decompose_sparse_non_power_of_two_raises_s3_34():
    H = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_qsc_r2_pauli_decompose_sparse_rectangular_raises_s3_35():
    H = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H)

def test_qsc_r2_pauli_decompose_wire_order_mismatch_raises_s3_36():
    H = _random_hermitian(4, seed=71)
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(H, wire_order=[0, 1, 2])

def test_qsc_r2_pauli_decompose_sparse_wire_order_mismatch_raises_s3_37():
    H = sps.csr_matrix(_random_hermitian(4, seed=73))
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(H, wire_order=[0, 1, 2])

def test_qsc_r2_pauli_decompose_sparse_wire_order_s3_38():
    H = _random_hermitian(4, seed=79)
    lc = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b'])
    assert set(lc.wires) == {'a', 'b'}
    mat = qp.matrix(lc, wire_order=['a', 'b'])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_hide_identity_s3_39():
    H = _random_hermitian(4, seed=83)
    lc_full = pauli_decompose(sps.csr_matrix(H), hide_identity=False)
    lc_hidden = pauli_decompose(sps.csr_matrix(H), hide_identity=True)
    for op in lc_hidden.ops:
        assert not isinstance(op, Identity)
    m_full = qp.matrix(lc_full, wire_order=[0, 1])
    m_hidden = qp.matrix(lc_hidden, wire_order=[0, 1])
    diff = m_full - m_hidden
    np.testing.assert_allclose(diff, np.trace(diff) / 4 * np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_identity_only_s3_40():
    H = sps.csr_matrix(np.eye(2, dtype=complex))
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_known_pauli_word_s3_41():
    H = sps.csr_matrix(_pauli_matrix_s3('XY'))
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, _pauli_matrix_s3('XY'), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_complex_phase_hermitian_s3_42():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    H = np.outer(psi, psi.conj())
    lc = pauli_decompose(sps.csr_matrix(H), pauli=False)
    mat = qp.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_unitary_covariance_s3_43():
    H = _random_hermitian(4, seed=89)
    V = _random_unitary(4, seed=97)
    H2 = V @ H @ V.conj().T
    lc1 = pauli_decompose(sps.csr_matrix(H), pauli=False)
    lc2 = pauli_decompose(sps.csr_matrix(H2), pauli=False)
    m1 = qp.matrix(lc1, wire_order=[0, 1])
    m2 = qp.matrix(lc2, wire_order=[0, 1])
    np.testing.assert_allclose(m2, V @ m1 @ V.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_odd_y_pauli_string_s3_44():
    H = sps.csr_matrix(_pauli_matrix_s3('IY'))
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, _pauli_matrix_s3('IY'), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_commuting_sum_s3_45():
    H = _pauli_matrix_s3('X') + 0.5 * _pauli_matrix_s3('Y') + 0.25 * _pauli_matrix_s3('Z')
    lc = pauli_decompose(sps.csr_matrix(H), pauli=False)
    mat = qp.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_returns_hamiltonian_s3_46():
    H = sps.csr_matrix(_random_hermitian(2, seed=101))
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)

def test_qsc_r2_pauli_decompose_sparse_pauli_true_roundtrip_s3_47():
    H = _random_hermitian(4, seed=103)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat = qp.matrix(ps, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_adjoint_equivariance_s3_48():
    H = _random_hermitian(4, seed=107)
    lc1 = pauli_decompose(sps.csr_matrix(H), pauli=False)
    lc2 = pauli_decompose(sps.csr_matrix(H.conj().T), pauli=False)
    m1 = qp.matrix(lc1, wire_order=[0, 1])
    m2 = qp.matrix(lc2, wire_order=[0, 1])
    np.testing.assert_allclose(m1, m2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_three_qubits_roundtrip_s3_49():
    H = _random_hermitian(8, seed=109)
    lc = pauli_decompose(sps.csr_matrix(H), pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_odd_y_three_qubits_s3_50():
    H = sps.csr_matrix(_pauli_matrix_s3('XYX'))
    lc = pauli_decompose(H, pauli=False)
    mat = qp.matrix(lc, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, _pauli_matrix_s3('XYX'), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_hermitian_check_false_s3_51():
    H = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    lc = pauli_decompose(H, check_hermitian=False)
    mat = qp.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H.toarray(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_identity_only_pauli_true_s3_52():
    H = sps.csr_matrix(np.eye(2, dtype=complex))
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat = qp.matrix(ps, wire_order=[0])
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_known_pauli_word_pauli_true_s3_53():
    H = sps.csr_matrix(_pauli_matrix_s3('XY'))
    ps = pauli_decompose(H, pauli=True)
    mat = qp.matrix(ps, wire_order=[0, 1])
    np.testing.assert_allclose(mat, _pauli_matrix_s3('XY'), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_complex_phase_hermitian_pauli_true_s3_54():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    H = np.outer(psi, psi.conj())
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat = qp.matrix(ps, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_unitary_covariance_pauli_true_s3_55():
    H = _random_hermitian(4, seed=113)
    V = _random_unitary(4, seed=127)
    H2 = V @ H @ V.conj().T
    ps1 = pauli_decompose(sps.csr_matrix(H), pauli=True)
    ps2 = pauli_decompose(sps.csr_matrix(H2), pauli=True)
    m1 = qp.matrix(ps1, wire_order=[0, 1])
    m2 = qp.matrix(ps2, wire_order=[0, 1])
    np.testing.assert_allclose(m2, V @ m1 @ V.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_odd_y_pauli_string_pauli_true_s3_56():
    H = sps.csr_matrix(_pauli_matrix_s3('IY'))
    ps = pauli_decompose(H, pauli=True)
    mat = qp.matrix(ps, wire_order=[0, 1])
    np.testing.assert_allclose(mat, _pauli_matrix_s3('IY'), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_commuting_sum_pauli_true_s3_57():
    H = _pauli_matrix_s3('X') + 0.5 * _pauli_matrix_s3('Y') + 0.25 * _pauli_matrix_s3('Z')
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat = qp.matrix(ps, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_returns_hamiltonian_pauli_false_s3_58():
    H = sps.csr_matrix(_random_hermitian(2, seed=131))
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)

def test_qsc_r2_pauli_decompose_sparse_pauli_true_roundtrip_three_qubits_s3_59():
    H = _random_hermitian(8, seed=137)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat = qp.matrix(ps, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_adjoint_equivariance_pauli_true_s3_60():
    H = _random_hermitian(4, seed=139)
    ps1 = pauli_decompose(sps.csr_matrix(H), pauli=True)
    ps2 = pauli_decompose(sps.csr_matrix(H.conj().T), pauli=True)
    m1 = qp.matrix(ps1, wire_order=[0, 1])
    m2 = qp.matrix(ps2, wire_order=[0, 1])
    np.testing.assert_allclose(m1, m2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_three_qubits_roundtrip_pauli_true_s3_61():
    H = _random_hermitian(8, seed=149)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat = qp.matrix(ps, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_odd_y_three_qubits_pauli_true_s3_62():
    H = sps.csr_matrix(_pauli_matrix_s3('XYX'))
    ps = pauli_decompose(H, pauli=True)
    mat = qp.matrix(ps, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, _pauli_matrix_s3('XYX'), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_hermitian_check_false_pauli_true_s3_63():
    H = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    ps = pauli_decompose(H, check_hermitian=False, pauli=True)
    mat = qp.matrix(ps, wire_order=[0])
    np.testing.assert_allclose(mat, H.toarray(), rtol=1e-06, atol=1e-07)
