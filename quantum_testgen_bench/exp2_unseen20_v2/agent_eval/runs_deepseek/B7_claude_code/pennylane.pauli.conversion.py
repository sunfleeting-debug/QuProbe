# Copyright 2025
"""Comprehensive pytest suite for pennylane.pauli.conversion."""

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp
from pennylane.ops import Identity, PauliX, PauliY, PauliZ, Prod, SProd, Sum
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
from pennylane.pauli.pauli_arithmetic import I, PauliSentence, PauliWord, X, Y, Z

# A fixed 2-qubit non-Hermitian matrix used by the docstring examples.
A_MATRIX = np.array(
    [
        [-2, -2 + 1j, -2, -2],
        [-2 - 1j, 0, 0, -1],
        [-2, 0, -2, -1],
        [-2, -1, -1, 1j],
    ]
)

# A fixed 2-qubit Hermitian matrix.
H_MATRIX = np.array(
    [
        [1, 0, 0.5, 0],
        [0, -1, 0, 0.5],
        [0.5, 0, -1, 0],
        [0, 0.5, 0, 1],
    ]
)


def _reconstruct(coeffs, obs):
    """Sum coeff_i * op_i back into a dense matrix."""
    total = np.zeros((2 ** len(obs[0].wires) if obs else 1,) * 2, dtype=complex)
    return _reconstruct_with_size(coeffs, obs)


def _reconstruct_with_size(coeffs, obs):
    coeffs = np.asarray(coeffs)
    if not obs:
        return np.zeros((0, 0), dtype=complex)
    dim = 2 ** len(qp.wires.Wires.all_wires([o.wires for o in obs]))
    total = np.zeros((dim, dim), dtype=complex)
    for c, o in zip(coeffs, obs):
        total = total + c * qp.matrix(o, wire_order=sorted(set(qp.wires.Wires.all_wires([x.wires for x in obs]))))
    return total


class TestValidateAndNormalize:
    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            _validate_and_normalize_decomposition_inputs((1, 3))

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_empty_dense_falls_through_to_log2(self):
        # is_sparse=False skips the empty check; 0 & -1 == 0 passes the power-of-2
        # check and log2(0) then overflows when cast to int.
        with pytest.raises(OverflowError):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=False)

    @pytest.mark.parametrize("dim", [3, 5, 6, 7, 12])
    def test_non_power_of_two_raises(self, dim):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_and_normalize_decomposition_inputs((dim, dim))

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
    def test_valid_power_of_two(self, n):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2**n, 2**n))
        assert num_qubits == n
        assert list(wire_order) == list(range(n))

    def test_wire_order_length_mismatch(self):
        with pytest.raises(ValueError, match="not compatible"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

    def test_wire_order_preserved(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(
            (4, 4), wire_order=["a", "b"]
        )
        assert num_qubits == 2
        assert wire_order == ["a", "b"]


class TestGeneralizedPauliDecomposeDense:
    def test_docstring_example(self):
        coeffs, obs = _generalized_pauli_decompose(A_MATRIX)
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
        assert len(obs) == 12

    def test_reconstruction_matches_original(self):
        coeffs, obs = _generalized_pauli_decompose(A_MATRIX)
        wires = sorted(qp.wires.Wires.all_wires([o.wires for o in obs]))
        total = sum(c * qp.matrix(o, wire_order=wires) for c, o in zip(coeffs, obs))
        assert np.allclose(total, A_MATRIX)

    def test_custom_wire_order(self):
        coeffs, obs = _generalized_pauli_decompose(A_MATRIX, wire_order=["a", "b"])
        assert obs[0].wires == qp.wires.Wires(["a", "b"])
        assert all("a" in o.wires or "b" in o.wires for o in obs)

    def test_hide_identity(self):
        coeffs, obs = _generalized_pauli_decompose(A_MATRIX, hide_identity=True)
        # The pure-identity word keeps its factors, but mixed words like I(0) @ X(1)
        # are reduced to just X(1) once identities are hidden.
        assert qp.X(1) in obs
        assert not any(o == qp.I(0) @ qp.X(1) for o in obs)
        # Any non-pure-identity product must contain no identity factor.
        for o in obs:
            if isinstance(o, Prod) and not all(isinstance(f, Identity) for f in o.operands):
                for f in o.operands:
                    assert not isinstance(f, Identity)

    def test_pauli_true_returns_pairs(self):
        coeffs, obs = _generalized_pauli_decompose(A_MATRIX, pauli=True)
        assert all(isinstance(term, list) for term in obs)
        assert all(isinstance(pair, tuple) for term in obs for pair in term)
        assert all(pair[0] in "IXYZ" for term in obs for pair in term)

    def test_rectangular_padding(self):
        coeffs, obs = _generalized_pauli_decompose(np.array([[-2, -2 + 1j]]), padding=True)
        assert np.allclose(coeffs, np.array([-1.0, -1.0 + 0.5j, -0.5 - 1j, -1.0]))
        assert len(obs) == 4

    def test_update_rule_padding_preserves_matrix(self):
        coeffs, obs = _generalized_pauli_decompose(H_MATRIX, padding=True)
        wires = sorted(qp.wires.Wires.all_wires([o.wires for o in obs]))
        total = sum(c * qp.matrix(o, wire_order=wires) for c, o in zip(coeffs, obs))
        assert np.allclose(total, H_MATRIX)

    def test_zero_matrix_raises_on_empty_stack(self):
        # Every coefficient is zero, so the term list is empty and stacking fails.
        with pytest.raises(ValueError):
            _generalized_pauli_decompose(np.zeros((2, 2)))

    def test_single_qubit_identity(self):
        coeffs, obs = _generalized_pauli_decompose(np.eye(2))
        assert np.allclose(coeffs, [1.0])
        assert obs[0] == Identity(0)

    def test_non_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="square"):
            _generalized_pauli_decompose(np.array([[1, 2, 3]]))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _generalized_pauli_decompose(np.eye(3))

    def test_list_input_supported(self):
        coeffs, obs = _generalized_pauli_decompose([[1, 0], [0, -1]])
        assert np.allclose(coeffs, [1.0])
        assert obs[0] == qp.Z(0)

    def test_non_square_padding_reconstructs_upper_block(self):
        M = np.array([[1, 2, 0], [3, 4, 5], [0, 6, 7]], dtype=float)
        coeffs, obs = _generalized_pauli_decompose(M, padding=True)
        wires = sorted(qp.wires.Wires.all_wires([o.wires for o in obs]))
        total = sum(c * qp.matrix(o, wire_order=wires) for c, o in zip(coeffs, obs))
        assert total.shape == (4, 4)
        assert np.allclose(total[:3, :3], M)
        assert np.allclose(total[3, :], 0.0)
        assert np.allclose(total[:, 3], 0.0)

    def test_hermitian_matrix_pauli_reconstruction(self):
        H = np.array([[0, 1j], [-1j, 0]])
        coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
        ps = PauliSentence(
            {PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)}
        )
        m = qp.matrix(qp.pauli.PauliSentence(ps).operation(), wire_order=[0])
        assert np.allclose(m, H)


class TestGeneralizedPauliDecomposeSparse:
    def test_docstring_example(self):
        m = sps.csr_matrix(H_MATRIX)
        coeffs, terms = _generalized_pauli_decompose_sparse(m, wire_order=[0, 1])
        assert np.allclose(coeffs, [1.0, 0.5])
        assert terms[0] == qp.Z(0) @ qp.Z(1)
        assert terms[1] == qp.X(0) @ qp.I(1)

    def test_reconstruction(self):
        m = sps.csr_matrix(H_MATRIX)
        coeffs, terms = _generalized_pauli_decompose_sparse(m)
        total = sum(c * qp.matrix(t, wire_order=[0, 1]) for c, t in zip(coeffs, terms))
        assert np.allclose(total, H_MATRIX)

    def test_pauli_true_returns_pairs(self):
        m = sps.csr_matrix(H_MATRIX)
        coeffs, terms = _generalized_pauli_decompose_sparse(m, pauli=True)
        assert all(isinstance(t, list) for t in terms)
        assert all(pair[0] in "IXYZ" for t in terms for pair in t)

    def test_hide_identity(self):
        m = sps.csr_matrix(np.eye(4))
        coeffs, terms = _generalized_pauli_decompose_sparse(m, hide_identity=True)
        assert len(coeffs) == 1
        assert all(not isinstance(t, Identity) for t in terms)

    def test_duplicate_entries_summed(self):
        # Build a COO matrix with duplicate entries that should sum to a single value.
        row = np.array([0, 0, 1, 1])
        col = np.array([0, 0, 1, 1])
        data = np.array([1.0, 1.0, -1.0, -1.0])
        m = sps.coo_matrix((data, (row, col)), shape=(2, 2))
        coeffs, terms = _generalized_pauli_decompose_sparse(m)
        total = sum(c * qp.matrix(t, wire_order=[0]) for c, t in zip(coeffs, terms))
        assert np.allclose(total, np.array([[2.0, 0.0], [0.0, -2.0]]))

    def test_rectangular_padding(self):
        m = sps.csr_matrix([[2.0, 0.0]])
        coeffs, terms = _generalized_pauli_decompose_sparse(m, padding=True)
        total = sum(c * qp.matrix(t, wire_order=[0]) for c, t in zip(coeffs, terms))
        assert np.allclose(total, np.array([[2.0, 0.0], [0.0, 0.0]]))

    def test_empty_matrix_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0)))

    def test_empty_with_padding(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(
            sps.csr_matrix((2, 0)), padding=True
        )
        assert len(terms) == 0

    def test_zero_matrix(self):
        coeffs, terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((2, 2)))
        assert len(terms) == 0

    def test_wire_order_labels(self):
        m = sps.csr_matrix(np.eye(2))
        coeffs, terms = _generalized_pauli_decompose_sparse(m, wire_order=["w"])
        assert terms[0].wires == qp.wires.Wires(["w"])

    def test_non_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="square"):
            _generalized_pauli_decompose_sparse(sps.csr_matrix((2, 4)))


class TestSparseShapeValidation:
    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            _validate_sparse_matrix_shape((0, 0))

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            _validate_sparse_matrix_shape((2, 4))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_sparse_matrix_shape((3, 3))

    def test_valid(self):
        _validate_sparse_matrix_shape((4, 4))


class TestCheckHermitianSparse:
    def test_hermitian_passes(self):
        _check_hermitian_sparse(sps.csr_matrix(np.array([[1, 1j], [-1j, 2]])))

    def test_non_hermitian_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(sps.csr_matrix(np.array([[0, 1], [0, 0]])))

    def test_close_to_hermitian_within_tol(self):
        m = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
        m[0, 1] += 1e-10
        _check_hermitian_sparse(m)

    def test_real_hermitian(self):
        _check_hermitian_sparse(sps.csr_matrix(np.array([[1.0, 2.0], [2.0, 3.0]])))

    def test_error_reports_max_diff(self):
        with pytest.raises(ValueError, match=r"max diff"):
            _check_hermitian_sparse(sps.csr_matrix(np.array([[0, 1.0], [0, 0]])))


class TestPauliDecomposeDense:
    def test_returns_linear_combination(self):
        res = pauli_decompose(H_MATRIX)
        assert isinstance(res, qp.ops.LinearCombination)
        assert np.allclose(qp.matrix(res), H_MATRIX)

    def test_pauli_true_returns_pauli_sentence(self):
        res = pauli_decompose(H_MATRIX, pauli=True)
        assert isinstance(res, PauliSentence)
        assert np.allclose(qp.matrix(res.operation()), H_MATRIX)

    def test_coefficients_are_real(self):
        res = pauli_decompose(H_MATRIX)
        assert np.allclose(np.imag(res.data), 0.0)

    def test_hide_identity(self):
        res = pauli_decompose(H_MATRIX, pauli=True, hide_identity=True)
        for pw in res:
            if len(pw) > 0:
                assert all(v is not I for v in pw.values())

    def test_wire_order(self):
        res = pauli_decompose(H_MATRIX, pauli=True, wire_order=["a", "b"])
        wires_used = set()
        for pw in res:
            wires_used |= set(pw.keys())
        assert wires_used <= {"a", "b"}

    def test_non_hermitian_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(np.array([[0, 1], [0, 0]]))

    def test_check_hermitian_false(self):
        res = pauli_decompose(np.array([[0, 1], [0, 0]]), check_hermitian=False)
        assert isinstance(res, qp.ops.LinearCombination)

    def test_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            pauli_decompose(np.eye(3))

    def test_single_qubit(self):
        res = pauli_decompose(np.array([[0, 1j], [-1j, 0]]), pauli=True)
        assert np.allclose(res[PauliWord({0: Y})], -1.0)


class TestPauliDecomposeSparse:
    def test_returns_linear_combination(self):
        res = pauli_decompose(sps.csr_matrix(H_MATRIX))
        assert isinstance(res, qp.ops.LinearCombination)
        assert np.allclose(qp.matrix(res), H_MATRIX)

    def test_pauli_true(self):
        res = pauli_decompose(sps.csr_matrix(H_MATRIX), pauli=True)
        assert isinstance(res, PauliSentence)

    def test_non_hermitian_sparse_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(sps.csr_matrix(np.array([[0, 1], [0, 0]])))

    def test_diagonal_sparse(self):
        m = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        res = pauli_decompose(m, pauli=True)
        assert np.allclose(res[PauliWord({0: Z, 1: Z})], 1.0)

    def test_wire_order(self):
        res = pauli_decompose(sps.csr_matrix(np.array([[1, 0], [0, -1]])), pauli=True, wire_order=["q"])
        assert PauliWord({"q": Z}) in res


class TestPauliSentence:
    def test_pauli_word(self):
        pw = PauliWord({0: X, 1: Y})
        res = pauli_sentence(pw)
        assert res == PauliSentence({pw: 1.0})

    def test_pauli_sentence_identity(self):
        ps = PauliSentence({PauliWord({0: X}): 1.0})
        assert pauli_sentence(ps) is ps

    def test_pauli_x(self):
        assert pauli_sentence(qp.X(0)) == PauliSentence({PauliWord({0: X}): 1.0})

    def test_pauli_y(self):
        assert pauli_sentence(qp.Y(0)) == PauliSentence({PauliWord({0: Y}): 1.0})

    def test_pauli_z(self):
        assert pauli_sentence(qp.Z(0)) == PauliSentence({PauliWord({0: Z}): 1.0})

    def test_identity(self):
        assert pauli_sentence(qp.I(0)) == PauliSentence({PauliWord({}): 1.0})

    def test_prod(self):
        res = pauli_sentence(qp.X(0) @ qp.Y(1))
        assert res == PauliSentence({PauliWord({0: X, 1: Y}): 1.0})

    def test_sprod(self):
        res = pauli_sentence(2.0 * qp.X(0))
        assert res == PauliSentence({PauliWord({0: X}): 2.0})

    def test_sprod_of_prod(self):
        res = pauli_sentence(-1.5 * (qp.X(0) @ qp.Z(1)))
        assert res == PauliSentence({PauliWord({0: X, 1: Z}): -1.5})

    def test_sum(self):
        res = pauli_sentence(qp.X(0) + qp.Y(1))
        assert res == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0})

    def test_linear_combination(self):
        H = qp.Hamiltonian([1.0, 2.0], [qp.X(0), qp.Y(1)])
        res = pauli_sentence(H)
        assert res == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 2.0})

    def test_non_pauli_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            pauli_sentence(qp.RX(0.5, 0))

    def test_pauli_rep_attribute_used(self):
        op = qp.X(0) @ qp.Y(1)
        assert pauli_sentence(op) == op.pauli_rep


class TestIsPauliSentence:
    def test_pauli_op_true(self):
        assert is_pauli_sentence(qp.X(0)) is True
        assert is_pauli_sentence(qp.X(0) @ qp.Y(1)) is True

    def test_pauli_sentence_true(self):
        assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0})) is True

    def test_non_pauli_false(self):
        assert is_pauli_sentence(qp.RX(0.5, 0)) is False


class TestPrivatePauliSentenceDispatch:
    def test_default_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators only"):
            _pauli_sentence(qp.RX(0.5, 0))

    def test_pauli_x_dispatch(self):
        assert _pauli_sentence(qp.X(2)) == PauliSentence({PauliWord({2: X}): 1.0})

    def test_pauli_y_dispatch(self):
        assert _pauli_sentence(qp.Y(2)) == PauliSentence({PauliWord({2: Y}): 1.0})

    def test_pauli_z_dispatch(self):
        assert _pauli_sentence(qp.Z(2)) == PauliSentence({PauliWord({2: Z}): 1.0})

    def test_identity_dispatch(self):
        assert _pauli_sentence(qp.I(2)) == PauliSentence({PauliWord({}): 1.0})

    def test_prod_dispatch(self):
        res = _pauli_sentence(qp.X(0) @ qp.Z(1))
        assert res == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})

    def test_sprod_dispatch(self):
        res = _pauli_sentence(3.0 * qp.Y(0))
        assert res == PauliSentence({PauliWord({0: Y}): 3.0})

    def test_sum_dispatch(self):
        res = _pauli_sentence(qp.X(0) + qp.Z(1))
        assert res == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})

    def test_linear_combination_valid(self):
        H = qp.Hamiltonian([1.0], [qp.X(0)])
        res = _pauli_sentence(H)
        assert res == PauliSentence({PauliWord({0: X}): 1.0})

    def test_linear_combination_invalid(self):
        lc = qp.ops.LinearCombination([1.0], [qp.RX(0.5, 0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators only"):
            _pauli_sentence(lc)
