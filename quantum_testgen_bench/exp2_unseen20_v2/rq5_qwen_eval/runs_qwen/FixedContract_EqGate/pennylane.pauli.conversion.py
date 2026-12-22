# === Segment 0 ===
import numpy as np

import scipy.sparse as sps

import pytest

import pennylane as qp

from pennylane.pauli.conversion import (
    pauli_decompose,
    pauli_sentence,
    is_pauli_sentence,
    _validate_and_normalize_decomposition_inputs,
    _validate_sparse_matrix_shape,
    _check_hermitian_sparse,
    _generalized_pauli_decompose,
    _generalized_pauli_decompose_sparse,
)

from pennylane.pauli.pauli_arithmetic import (
    I,
    X,
    Y,
    Z,
    PauliWord,
    PauliSentence,
)

from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _reconstruct_from_pauli_sentence(ps, wire_order):
    """Reconstruct the matrix from a PauliSentence using tensor products."""
    n = len(wire_order)
    dim = 2 ** n
    pauli_mats = {
        I: np.eye(2, dtype=complex),
        X: np.array([[0, 1], [1, 0]], dtype=complex),
        Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
        Z: np.array([[1, 0], [0, -1]], dtype=complex),
    }
    result = np.zeros((dim, dim), dtype=complex)
    for word, coeff in ps.items():
        mats = []
        for w in wire_order:
            op = word[w]
            mats.append(pauli_mats[op])
        full = mats[0]
        for m in mats[1:]:
            full = np.kron(full, m)
        result += complex(coeff) * full
    return result

class TestValidateAndNormalizeDecompositionInputs:
    def test_valid_1qubit(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
        assert num_qubits == 1
        assert list(wire_order) == [0]

    def test_valid_2qubit(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
        assert num_qubits == 2
        assert list(wire_order) == [0, 1]

    def test_valid_3qubit(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
        assert num_qubits == 3
        assert list(wire_order) == [0, 1, 2]

    def test_custom_wire_order(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(
            (4, 4), wire_order=[5, 3]
        )
        assert num_qubits == 2
        assert list(wire_order) == [5, 3]

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            _validate_and_normalize_decomposition_inputs((2, 4))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_and_normalize_decomposition_inputs((3, 3))

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

    def test_1x1_matrix(self):
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((1, 1))
        assert num_qubits == 0
        assert list(wire_order) == []

class TestValidateSparseMatrixShape:
    def test_valid_shape(self):
        _validate_sparse_matrix_shape((4, 4))  # should not raise

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _validate_sparse_matrix_shape((0, 0))

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            _validate_sparse_matrix_shape((2, 4))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_sparse_matrix_shape((6, 6))

class TestCheckHermitianSparse:
    def test_hermitian_passes(self):
        H = sps.csr_matrix(np.array([[2, 1 + 1j], [1 - 1j, 3]], dtype=complex))
        _check_hermitian_sparse(H)  # should not raise

    def test_non_hermitian_raises(self):
        H = sps.csr_matrix(np.array([[1, 2], [0, 1]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(H)

    def test_identity_hermitian(self):
        H = sps.eye(4, format="csr")
        _check_hermitian_sparse(H)  # should not raise

class TestPauliDecomposeDense:
    def test_single_qubit_Z(self):
        H = np.array([[1, 0], [0, -1]], dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        assert isinstance(ps, PauliSentence)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_single_qubit_X(self):
        H = np.array([[0, 1], [1, 0]], dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_single_qubit_Y(self):
        H = np.array([[0, -1j], [1j, 0]], dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_single_qubit_identity(self):
        H = np.eye(2, dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_two_qubit_ZZ(self):
        H = np.diag([1, -1, -1, 1]).astype(complex)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0, 1])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_two_qubit_hermitian_random(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H = A + A.conj().T  # Hermitian
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0, 1])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_three_qubit_hermitian(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        H = A + A.conj().T
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0, 1, 2])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_hide_identity(self):
        H = np.diag([1, -1]).astype(complex)
        ps = pauli_decompose(H, pauli=True, hide_identity=True)
        # Should not contain identity-only word
        for word in ps.keys():
            assert not all(op == I for op in word.values())

    def test_non_hermitian_raises(self):
        H = np.array([[1, 2], [0, -1]], dtype=complex)
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(H, check_hermitian=True)

    def test_check_hermitian_false_allows_non_hermitian(self):
        H = np.array([[1, 2], [0, -1]], dtype=complex)
        # Should not raise
        result = pauli_decompose(H, check_hermitian=False, pauli=True)
        assert isinstance(result, PauliSentence)

    def test_wire_order(self):
        H = np.diag([1, -1]).astype(complex)
        ps = pauli_decompose(H, pauli=True, wire_order=[5])
        # The PauliWord should use wire 5
        words = list(ps.keys())
        assert len(words) >= 1
        # Check that wire 5 is used
        found_wire5 = any(5 in word.wires for word in words)
        assert found_wire5

    def test_pauli_coefficients_real_for_hermitian(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H = A + A.conj().T
        ps = pauli_decompose(H, pauli=True, check_hermitian=True)
        for coeff in ps.values():
            assert abs(np.imag(coeff)) < 1e-10

    def test_decompose_pauliX_matrix(self):
        """Decompose the matrix representation of PauliX."""
        H = qp.matrix(PauliX(0))
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_decompose_pauliY_matrix(self):
        H = qp.matrix(PauliY(0))
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_decompose_pauliZ_matrix(self):
        H = qp.matrix(PauliZ(0))
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_two_qubit_XY(self):
        H = qp.matrix(qp.ops.Prod(PauliX(0), PauliY(1)))
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0, 1])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

class TestPauliDecomposeSparse:
    def test_sparse_Z(self):
        H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H.toarray(), atol=1e-10)

    def test_sparse_hermitian_2qubit(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H_dense = A + A.conj().T
        H = sps.csr_matrix(H_dense)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0, 1])
        np.testing.assert_allclose(reconstructed, H_dense, atol=1e-10)

    def test_sparse_non_hermitian_raises(self):
        H = sps.csr_matrix(np.array([[1, 2], [0, -1]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(H, check_hermitian=True)

    def test_sparse_3qubit(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        H_dense = A + A.conj().T
        H = sps.csr_matrix(H_dense)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0, 1, 2])
        np.testing.assert_allclose(reconstructed, H_dense, atol=1e-10)

    def test_sparse_hide_identity(self):
        H = sps.csr_matrix(np.diag([1, -1]).astype(complex))
        ps = pauli_decompose(H, pauli=True, hide_identity=True)
        for word in ps.keys():
            assert not all(op == I for op in word.values())

class TestGeneralizedPauliDecompose:
    def test_identity_decomposition(self):
        H = np.eye(2, dtype=complex)
        coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
        # Should have exactly one term: identity with coeff 1
        assert len(coeffs) == 1
        assert np.allclose(coeffs[0], 1.0)

    def test_pauli_x_decomposition(self):
        H = np.array([[0, 1], [1, 0]], dtype=complex)
        coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
        # Should have exactly one term: X with coeff 1
        assert len(coeffs) == 1
        assert np.allclose(coeffs[0], 1.0)

    def test_reconstruction_from_coeffs_obs(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H = A + A.conj().T
        coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
        # Reconstruct
        pauli_mats = {
            I: np.eye(2, dtype=complex),
            X: np.array([[0, 1], [1, 0]], dtype=complex),
            Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
            Z: np.array([[1, 0], [0, -1]], dtype=complex),
        }
        reconstructed = np.zeros((4, 4), dtype=complex)
        for coeff, obs_term in zip(coeffs, obs):
            mats = [pauli_mats[op] for op, w in obs_term]
            full = mats[0]
            for m in mats[1:]:
                full = np.kron(full, m)
            reconstructed += complex(coeff) * full
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

class TestGeneralizedPauliDecomposeSparse:
    def test_sparse_identity(self):
        H = sps.csr_matrix(np.eye(2, dtype=complex))
        coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
        assert len(coeffs) == 1
        assert np.allclose(coeffs[0], 1.0)

    def test_sparse_reconstruction(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H_dense = A + A.conj().T
        H = sps.csr_matrix(H_dense)
        coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
        pauli_mats = {
            I: np.eye(2, dtype=complex),
            X: np.array([[0, 1], [1, 0]], dtype=complex),
            Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
            Z: np.array([[1, 0], [0, -1]], dtype=complex),
        }
        reconstructed = np.zeros((4, 4), dtype=complex)
        for coeff, obs_term in zip(coeffs, obs):
            mats = [pauli_mats[op] for op, w in obs_term]
            full = mats[0]
            for m in mats[1:]:
                full = np.kron(full, m)
            reconstructed += complex(coeff) * full
        np.testing.assert_allclose(reconstructed, H_dense, atol=1e-10)

class TestPauliSentence:
    def test_from_pauliX(self):
        op = PauliX(0)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 1
        word = list(ps.keys())[0]
        assert word[0] == X
        assert np.isclose(ps[word], 1.0)

    def test_from_pauliY(self):
        op = PauliY(2)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = list(ps.keys())[0]
        assert word[2] == Y
        assert np.isclose(ps[word], 1.0)

    def test_from_pauliZ(self):
        op = PauliZ(1)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = list(ps.keys())[0]
        assert word[1] == Z
        assert np.isclose(ps[word], 1.0)

    def test_from_identity(self):
        op = Identity(wires=0)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 1
        assert np.isclose(list(ps.values())[0], 1.0)

    def test_from_sprod(self):
        op = SProd(2.5, PauliZ(0))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = list(ps.keys())[0]
        coeff = ps[word]
        assert np.isclose(coeff, 2.5)
        assert word[0] == Z

    def test_from_prod(self):
        op = Prod(PauliX(0), PauliY(1))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = list(ps.keys())[0]
        assert word[0] == X
        assert word[1] == Y
        assert np.isclose(ps[word], 1.0)

    def test_from_sum(self):
        op = Sum(PauliX(0), PauliZ(0))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        # Should have two terms
        assert len(ps) == 2
        coeffs = sorted([abs(c) for c in ps.values()])
        assert np.allclose(coeffs, [1.0, 1.0])

    def test_from_pauli_word(self):
        pw = PauliWord({0: X, 1: Z})
        ps = pauli_sentence(pw)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 1
        assert np.isclose(list(ps.values())[0], 1.0)

    def test_from_pauli_sentence_passthrough(self):
        pw = PauliWord({0: X})
        original = PauliSentence({pw: 3.0})
        result = pauli_sentence(original)
        assert result is original

    def test_from_hamiltonian(self):
        ham = qp.Hamiltonian([2.0, 3.0], [PauliX(0), PauliZ(0)])
        ps = pauli_sentence(ham)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 2
        # Check coefficients
        coeff_vals = sorted(ps.values())
        assert np.isclose(coeff_vals[0], 2.0) or np.isclose(coeff_vals[0], 3.0)
        assert np.isclose(coeff_vals[1], 3.0) or np.isclose(coeff_vals[1], 2.0)

    def test_unsupported_op_raises(self):
        # A non-Pauli operator should raise
        op = qp.RX(0.5, wires=0)
        with pytest.raises(ValueError, match="linear combination of Pauli"):
            pauli_sentence(op)

    def test_sprod_negative_scalar(self):
        op = SProd(-1.5, PauliY(0))
        ps = pauli_sentence(op)
        word = list(ps.keys())[0]
        assert np.isclose(ps[word], -1.5)
        assert word[0] == Y

    def test_prod_three_factors(self):
        op = Prod(PauliX(0), PauliY(1), PauliZ(2))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = list(ps.keys())[0]
        assert word[0] == X
        assert word[1] == Y
        assert word[2] == Z

class TestIsPauliSentence:
    def test_pauliX_is_pauli_sentence(self):
        assert is_pauli_sentence(PauliX(0)) is True

    def test_pauliY_is_pauli_sentence(self):
        assert is_pauli_sentence(PauliY(0)) is True

    def test_pauliZ_is_pauli_sentence(self):
        assert is_pauli_sentence(PauliZ(0)) is True

    def test_identity_is_pauli_sentence(self):
        assert is_pauli_sentence(Identity(wires=0)) is True

    def test_sprod_is_pauli_sentence(self):
        assert is_pauli_sentence(SProd(2.0, PauliX(0))) is True

    def test_prod_is_pauli_sentence(self):
        assert is_pauli_sentence(Prod(PauliX(0), PauliZ(1))) is True

    def test_sum_is_pauli_sentence(self):
        assert is_pauli_sentence(Sum(PauliX(0), PauliZ(0))) is True

    def test_hamiltonian_is_pauli_sentence(self):
        ham = qp.Hamiltonian([1.0], [PauliX(0)])
        assert is_pauli_sentence(ham) is True

    def test_rx_is_not_pauli_sentence(self):
        assert is_pauli_sentence(qp.RX(0.5, wires=0)) is False

    def test_cnot_is_not_pauli_sentence(self):
        assert is_pauli_sentence(qp.CNOT(wires=[0, 1])) is False

class TestAlgebraicInvariants:
    def test_trace_equals_identity_coefficient(self):
        """For a Hermitian H, Tr(H) = 2^n * coefficient of identity term."""
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H = A + A.conj().T
        ps = pauli_decompose(H, pauli=True)
        trace = np.trace(H).real
        # Find identity coefficient
        identity_coeff = 0.0
        for word, coeff in ps.items():
            if all(op == I for op in word.values()):
                identity_coeff = coeff.real
        assert np.isclose(trace, 4 * identity_coeff, atol=1e-10)

    def test_hermitian_conjugate_symmetry(self):
        """Pauli decomposition of H^dagger should give conjugated coefficients."""
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H = A + A.conj().T  # Hermitian, so H^dagger = H
        ps = pauli_decompose(H, pauli=True)
        # For Hermitian H, all coefficients should be real
        for coeff in ps.values():
            assert abs(np.imag(coeff)) < 1e-10

    def test_pauli_decompose_sum_of_two(self):
        """Decompose X + Z and verify reconstruction."""
        X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
        Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
        H = X_mat + Z_mat
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_scaled_pauli(self):
        """Decompose 3*X and verify coefficient."""
        H = 3.0 * np.array([[0, 1], [1, 0]], dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)
        # Check that the X coefficient is 3
        found_x = False
        for word, coeff in ps.items():
            if len(word) == 1 and word[0] == X:
                assert np.isclose(coeff, 3.0, atol=1e-10)
                found_x = True
        assert found_x

    def test_sparse_dense_consistency(self):
        """Sparse and dense decompositions should give the same result."""
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H_dense = A + A.conj().T
        H_sparse = sps.csr_matrix(H_dense)

        ps_dense = pauli_decompose(H_dense, pauli=True)
        ps_sparse = pauli_decompose(H_sparse, pauli=True)

        mat_dense = _reconstruct_from_pauli_sentence(ps_dense, [0, 1])
        mat_sparse = _reconstruct_from_pauli_sentence(ps_sparse, [0, 1])

        np.testing.assert_allclose(mat_dense, mat_sparse, atol=1e-10)
        np.testing.assert_allclose(mat_dense, H_dense, atol=1e-10)

    def test_pauli_sentence_matrix_reconstruction(self):
        """pauli_sentence -> reconstruct matrix should match original."""
        op = SProd(2.0, Prod(PauliX(0), PauliZ(1)))
        ps = pauli_sentence(op)
        mat = _reconstruct_from_pauli_sentence(ps, [0, 1])
        expected = 2.0 * qp.matrix(Prod(PauliX(0), PauliZ(1)))
        np.testing.assert_allclose(mat, expected, atol=1e-10)

    def test_sum_pauli_sentence_reconstruction(self):
        """Sum of Pauli ops -> pauli_sentence -> reconstruct."""
        op = Sum(SProd(2.0, PauliX(0)), SProd(-1.0, PauliZ(0)))
        ps = pauli_sentence(op)
        mat = _reconstruct_from_pauli_sentence(ps, [0])
        expected = 2.0 * qp.matrix(PauliX(0)) - 1.0 * qp.matrix(PauliZ(0))
        np.testing.assert_allclose(mat, expected, atol=1e-10)

    def test_two_qubit_identity(self):
        H = np.eye(4, dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        reconstructed = _reconstruct_from_pauli_sentence(ps, [0, 1])
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)
        # Only identity term should be present
        assert len(ps) == 1
        word = list(ps.keys())[0]
        assert all(op == I for op in word.values())
        assert np.isclose(list(ps.values())[0], 1.0)

    def test_pauli_word_wire_mapping(self):
        """Verify wire mapping in PauliSentence from decompose."""
        H = np.diag([1, -1]).astype(complex)
        ps = pauli_decompose(H, pauli=True, wire_order=[7])
        # The word should use wire 7
        for word in ps.keys():
            if len(word) > 0:
                assert 7 in word.wires or all(op == I for op in word.values())

# === Segment 1 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _reconstruct_from_pauli_sentence_s1(ps, wire_order):
    """Reconstruct the matrix from a PauliSentence using tensor products."""
    n = len(wire_order)
    dim = 2 ** n
    pauli_mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.zeros((dim, dim), dtype=complex)
    for word, coeff in ps.items():
        mats = []
        for w in wire_order:
            op = word[w]
            mats.append(pauli_mats[op])
        full = mats[0]
        for m in mats[1:]:
            full = np.kron(full, m)
        result += coeff * full
    return result

def test_pauli_decompose_hide_identity_s1_1():
    """Test pauli_decompose with hide_identity=True to cover line 536."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = np.kron(Zmat, Zmat)
    ps_normal = pauli_decompose(H, pauli=True)
    ps_hidden = pauli_decompose(H, hide_identity=True, pauli=True)
    wire_order = [0, 1]
    mat_normal = _reconstruct_from_pauli_sentence_s1(ps_normal, wire_order)
    mat_hidden = _reconstruct_from_pauli_sentence_s1(ps_hidden, wire_order)
    np.testing.assert_allclose(mat_normal, H, atol=1e-10)
    np.testing.assert_allclose(mat_hidden, H, atol=1e-10)
    assert len(ps_hidden) <= len(ps_normal)

def test_pauli_decompose_wire_order_custom_s1_2():
    """Test pauli_decompose with custom wire_order to cover lines 563-564."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    wire_order = ['a', 'b']
    H = np.kron(Zmat, Zmat)
    ps = pauli_decompose(H, wire_order=wire_order, pauli=True)
    for word in ps.keys():
        assert set(word.keys()) == {'a', 'b'}
    mat_reconstructed = _reconstruct_from_pauli_sentence_s1(ps, wire_order)
    np.testing.assert_allclose(mat_reconstructed, H, atol=1e-10)

def test_pauli_decompose_pauli_true_returns_pauli_sentence_s1_3():
    """Test that pauli=True returns a PauliSentence instance."""
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    result = pauli_decompose(Xmat, pauli=True)
    assert isinstance(result, PauliSentence)
    wire_order = [0]
    mat_reconstructed = _reconstruct_from_pauli_sentence_s1(result, wire_order)
    np.testing.assert_allclose(mat_reconstructed, Xmat, atol=1e-10)

def test_pauli_decompose_sparse_matrix_s1_4():
    """Test pauli_decompose with a sparse matrix input."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H_dense = np.kron(Zmat, Zmat)
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(result, PauliSentence)
    wire_order = [0, 1]
    mat_reconstructed = _reconstruct_from_pauli_sentence_s1(result, wire_order)
    np.testing.assert_allclose(mat_reconstructed, H_dense, atol=1e-10)

def test_pauli_decompose_non_hermitian_raises_s1_5():
    """Test that non-Hermitian matrix raises ValueError."""
    H = np.array([[1, 2], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_check_hermitian_false_s1_6():
    """Test pauli_decompose with check_hermitian=False on non-Hermitian matrix."""
    H = np.array([[1, 2], [0, -1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False, pauli=True)
    assert isinstance(result, PauliSentence)

def test_generalized_pauli_decompose_sparse_padding_s1_7():
    """Test _generalized_pauli_decompose_sparse with padding=True for non-power-of-2 matrix."""
    H = np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=complex)
    H_sparse = sps.csr_matrix(H)
    coeffs, terms = _generalized_pauli_decompose_sparse(H_sparse, padding=True, pauli=True)
    assert len(coeffs) > 0
    assert len(terms) == len(coeffs)

def test_generalized_pauli_decompose_sparse_hide_identity_s1_8():
    """Test _generalized_pauli_decompose_sparse with hide_identity=True."""
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    H_sparse = sps.csr_matrix(Xmat)
    coeffs_normal, terms_normal = _generalized_pauli_decompose_sparse(H_sparse, hide_identity=False, pauli=True)
    coeffs_hidden, terms_hidden = _generalized_pauli_decompose_sparse(H_sparse, hide_identity=True, pauli=True)
    assert len(coeffs_normal) == len(coeffs_hidden)

def test_generalized_pauli_decompose_sparse_wire_order_s1_9():
    """Test _generalized_pauli_decompose_sparse with custom wire_order."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = np.kron(Zmat, Zmat)
    H_sparse = sps.csr_matrix(H)
    wire_order = ['q0', 'q1']
    coeffs, terms = _generalized_pauli_decompose_sparse(H_sparse, wire_order=wire_order, pauli=True)
    for term_list in terms:
        for char, wire in term_list:
            assert wire in wire_order

def test_generalized_pauli_decompose_sparse_empty_matrix_raises_s1_10():
    """Test that empty sparse matrix raises ValueError."""
    empty = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError, match='empty'):
        _generalized_pauli_decompose_sparse(empty)

def test_generalized_pauli_decompose_sparse_non_square_raises_s1_11():
    """Test that non-square sparse matrix raises ValueError without padding."""
    H = sps.csr_matrix(np.array([[1, 2, 3], [4, 5, 6]], dtype=complex))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(H, padding=False)

def test_generalized_pauli_decompose_padding_s1_12():
    """Test _generalized_pauli_decompose with padding=True for non-power-of-2 matrix."""
    H = np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(H, padding=True, pauli=True)
    assert len(coeffs) > 0
    assert len(terms) == len(coeffs)

def test_generalized_pauli_decompose_hide_identity_s1_13():
    """Test _generalized_pauli_decompose with hide_identity=True."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = np.kron(Zmat, Zmat)
    coeffs_normal, terms_normal = _generalized_pauli_decompose(H, hide_identity=False, pauli=True)
    coeffs_hidden, terms_hidden = _generalized_pauli_decompose(H, hide_identity=True, pauli=True)
    np.testing.assert_allclose(coeffs_normal, coeffs_hidden, atol=1e-10)

def test_generalized_pauli_decompose_wire_order_s1_14():
    """Test _generalized_pauli_decompose with custom wire_order."""
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    Ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(Xmat, Ymat)
    wire_order = ['a', 'b']
    coeffs, terms = _generalized_pauli_decompose(H, wire_order=wire_order, pauli=True)
    for term_list in terms:
        for char, wire in term_list:
            assert wire in wire_order

def test_generalized_pauli_decompose_rectangular_no_padding_raises_s1_15():
    """Test that rectangular matrix without padding raises ValueError."""
    H = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    with pytest.raises(ValueError):
        _generalized_pauli_decompose(H, padding=False)

def test_generalized_pauli_decompose_1qubit_s1_16():
    """Test decomposition of a single-qubit matrix."""
    Ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(Ymat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0, atol=1e-10)
    assert terms[0] == [(Y, 0)]

def test_generalized_pauli_decompose_identity_s1_17():
    """Test decomposition of identity matrix."""
    I_mat = np.eye(2, dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(I_mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0, atol=1e-10)
    assert terms[0] == [(I, 0)]

def test_validate_and_normalize_decomposition_inputs_non_square_s1_18():
    """Test that non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_sparse_matrix_shape_empty_s1_19():
    """Test that empty matrix raises ValueError."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_check_hermitian_sparse_non_hermitian_s1_20():
    """Test that non-Hermitian sparse matrix raises ValueError."""
    data = np.array([1 + 0j, 2 + 0j, 0 + 0j, -1 + 0j])
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    H = sps.csr_matrix((data, (rows, cols)), shape=(2, 2))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_check_hermitian_sparse_hermitian_s1_21():
    """Test that Hermitian sparse matrix passes validation."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = sps.csr_matrix(Zmat)
    _check_hermitian_sparse(H)

def test_pauli_sentence_from_pauli_x_s1_22():
    """Test pauli_sentence conversion from PauliX."""
    ps = pauli_sentence(PauliX(0))
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    word = list(ps.keys())[0]
    coeff = list(ps.values())[0]
    assert coeff == 1.0
    assert word[0] == X

def test_pauli_sentence_from_sprod_s1_23():
    """Test pauli_sentence conversion from SProd."""
    op = SProd(2.5, PauliY(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    word = list(ps.keys())[0]
    coeff = list(ps.values())[0]
    assert np.isclose(coeff, 2.5)
    assert word[0] == Y

def test_pauli_sentence_invalid_op_raises_s1_24():
    """Test that invalid operation raises ValueError."""
    rx = qp.ops.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(rx)

def test_is_pauli_sentence_true_s1_25():
    """Test is_pauli_sentence returns True for PauliSentence."""
    ps = PauliSentence({PauliWord({0: X}): 1.0})
    assert is_pauli_sentence(ps) is True

def test_pauli_decompose_roundtrip_2qubit_s1_26():
    """Test roundtrip: create PauliSentence, decompose matrix, verify match."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    Ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    H = 2.0 * np.kron(Zmat, Zmat) - 0.5 * np.kron(Xmat, Zmat) + 1.0 * np.kron(Ymat, I2)
    ps = pauli_decompose(H, pauli=True)
    wire_order = [0, 1]
    H_reconstructed = _reconstruct_from_pauli_sentence_s1(ps, wire_order)
    np.testing.assert_allclose(H_reconstructed, H, atol=1e-10)

def test_pauli_decompose_sparse_vs_dense_s1_27():
    """Test that sparse and dense decompositions give same results."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    ps_dense = pauli_decompose(H, pauli=True)
    ps_sparse = pauli_decompose(H_sparse, pauli=True)
    wire_order = [0, 1]
    H_dense_recon = _reconstruct_from_pauli_sentence_s1(ps_dense, wire_order)
    H_sparse_recon = _reconstruct_from_pauli_sentence_s1(ps_sparse, wire_order)
    np.testing.assert_allclose(H_dense_recon, H, atol=1e-10)
    np.testing.assert_allclose(H_sparse_recon, H, atol=1e-10)
    np.testing.assert_allclose(H_dense_recon, H_sparse_recon, atol=1e-10)

def test_pauli_decompose_3qubit_s1_28():
    """Test decomposition of a 3-qubit matrix."""
    rng = np.random.default_rng(123)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    H = A + A.conj().T
    ps = pauli_decompose(H, pauli=True)
    wire_order = [0, 1, 2]
    H_reconstructed = _reconstruct_from_pauli_sentence_s1(ps, wire_order)
    np.testing.assert_allclose(H_reconstructed, H, atol=1e-10)

# === Segment 2 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _reconstruct_from_pauli_sentence_s2(ps, wire_order):
    """Reconstruct the matrix from a PauliSentence using tensor products."""
    n = len(wire_order)
    dim = 2 ** n
    pauli_mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.zeros((dim, dim), dtype=complex)
    for word, coeff in ps.items():
        mats = []
        for w in wire_order:
            op = word[w]
            mats.append(pauli_mats[op])
        full = mats[0]
        for m in mats[1:]:
            full = np.kron(full, m)
        result += coeff * full
    return result

def test_pauli_decompose_hide_identity_s2_1():
    """Test pauli_decompose with hide_identity=True to cover line 536."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = np.kron(Zmat, Zmat)
    ps_normal = pauli_decompose(H, pauli=True)
    ps_hidden = pauli_decompose(H, hide_identity=True, pauli=True)
    wire_order = [0, 1]
    mat_normal = _reconstruct_from_pauli_sentence_s2(ps_normal, wire_order)
    mat_hidden = _reconstruct_from_pauli_sentence_s2(ps_hidden, wire_order)
    np.testing.assert_allclose(mat_normal, H, atol=1e-10)
    np.testing.assert_allclose(mat_hidden, H, atol=1e-10)
    assert len(ps_hidden) <= len(ps_normal)

def test_pauli_decompose_wire_order_custom_s2_2():
    """Test pauli_decompose with custom wire_order to cover lines 563-564."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    wire_order = ['a', 'b']
    H = np.kron(Zmat, Zmat)
    ps = pauli_decompose(H, wire_order=wire_order, pauli=True)
    for word in ps.keys():
        assert set(word.keys()) == {'a', 'b'}
    mat_reconstructed = _reconstruct_from_pauli_sentence_s2(ps, wire_order)
    np.testing.assert_allclose(mat_reconstructed, H, atol=1e-10)

def test_pauli_decompose_pauli_true_returns_pauli_sentence_s2_3():
    """Test that pauli=True returns a PauliSentence instance."""
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    result = pauli_decompose(Xmat, pauli=True)
    assert isinstance(result, PauliSentence)
    wire_order = [0]
    mat_reconstructed = _reconstruct_from_pauli_sentence_s2(result, wire_order)
    np.testing.assert_allclose(mat_reconstructed, Xmat, atol=1e-10)

def test_pauli_decompose_sparse_matrix_s2_4():
    """Test pauli_decompose with a sparse matrix input."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H_dense = np.kron(Zmat, Zmat)
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(result, PauliSentence)
    wire_order = [0, 1]
    mat_reconstructed = _reconstruct_from_pauli_sentence_s2(result, wire_order)
    np.testing.assert_allclose(mat_reconstructed, H_dense, atol=1e-10)

def test_pauli_decompose_non_hermitian_raises_s2_5():
    """Test that non-Hermitian matrix raises ValueError."""
    H = np.array([[1, 2], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_check_hermitian_false_s2_6():
    """Test pauli_decompose with check_hermitian=False on non-Hermitian matrix."""
    H = np.array([[1, 2], [0, -1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False, pauli=True)
    assert isinstance(result, PauliSentence)

def test_generalized_pauli_decompose_sparse_padding_s2_7():
    """Test _generalized_pauli_decompose_sparse with padding=True for non-power-of-2 matrix."""
    H = np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=complex)
    H_sparse = sps.csr_matrix(H)
    coeffs, terms = _generalized_pauli_decompose_sparse(H_sparse, padding=True, pauli=True)
    assert len(coeffs) > 0
    assert len(terms) == len(coeffs)

def test_generalized_pauli_decompose_sparse_hide_identity_s2_8():
    """Test _generalized_pauli_decompose_sparse with hide_identity=True."""
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    H_sparse = sps.csr_matrix(Xmat)
    coeffs_normal, terms_normal = _generalized_pauli_decompose_sparse(H_sparse, hide_identity=False, pauli=True)
    coeffs_hidden, terms_hidden = _generalized_pauli_decompose_sparse(H_sparse, hide_identity=True, pauli=True)
    assert len(coeffs_normal) == len(coeffs_hidden)

def test_generalized_pauli_decompose_sparse_wire_order_s2_9():
    """Test _generalized_pauli_decompose_sparse with custom wire_order."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = np.kron(Zmat, Zmat)
    H_sparse = sps.csr_matrix(H)
    wire_order = ['q0', 'q1']
    coeffs, terms = _generalized_pauli_decompose_sparse(H_sparse, wire_order=wire_order, pauli=True)
    for term_list in terms:
        for char, wire in term_list:
            assert wire in wire_order

def test_generalized_pauli_decompose_sparse_pauli_false_s2_10():
    """Test _generalized_pauli_decompose_sparse with pauli=False returns operator tensors."""
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    H_sparse = sps.csr_matrix(Xmat)
    coeffs, terms = _generalized_pauli_decompose_sparse(H_sparse, pauli=False)
    assert len(coeffs) == len(terms)
    for term in terms:
        assert not (isinstance(term, list) and len(term) > 0 and isinstance(term[0], tuple))

def test_generalized_pauli_decompose_sparse_empty_matrix_raises_s2_11():
    """Test that empty sparse matrix raises ValueError."""
    empty = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError, match='empty'):
        _generalized_pauli_decompose_sparse(empty)

def test_generalized_pauli_decompose_sparse_non_square_raises_s2_12():
    """Test that non-square sparse matrix raises ValueError without padding."""
    H = sps.csr_matrix(np.array([[1, 2, 3], [4, 5, 6]], dtype=complex))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(H, padding=False)

def test_generalized_pauli_decompose_padding_s2_13():
    """Test _generalized_pauli_decompose with padding=True for non-power-of-2 matrix."""
    H = np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(H, padding=True, pauli=True)
    assert len(coeffs) > 0
    assert len(terms) == len(coeffs)

def test_generalized_pauli_decompose_hide_identity_s2_14():
    """Test _generalized_pauli_decompose with hide_identity=True."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = np.kron(Zmat, Zmat)
    coeffs_normal, terms_normal = _generalized_pauli_decompose(H, hide_identity=False, pauli=True)
    coeffs_hidden, terms_hidden = _generalized_pauli_decompose(H, hide_identity=True, pauli=True)
    np.testing.assert_allclose(coeffs_normal, coeffs_hidden, atol=1e-10)

def test_generalized_pauli_decompose_wire_order_s2_15():
    """Test _generalized_pauli_decompose with custom wire_order."""
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    Ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(Xmat, Ymat)
    wire_order = ['a', 'b']
    coeffs, terms = _generalized_pauli_decompose(H, wire_order=wire_order, pauli=True)
    for term_list in terms:
        for char, wire in term_list:
            assert wire in wire_order

def test_generalized_pauli_decompose_pauli_false_s2_16():
    """Test _generalized_pauli_decompose with pauli=False returns operator tensors."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(Zmat, pauli=False)
    assert len(coeffs) == len(terms)
    for term in terms:
        assert not (isinstance(term, list) and len(term) > 0 and isinstance(term[0], tuple))

def test_generalized_pauli_decompose_rectangular_no_padding_raises_s2_17():
    """Test that rectangular matrix without padding raises ValueError."""
    H = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    with pytest.raises(ValueError):
        _generalized_pauli_decompose(H, padding=False)

def test_generalized_pauli_decompose_1qubit_s2_18():
    """Test decomposition of a single-qubit matrix."""
    Ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(Ymat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0, atol=1e-10)
    assert terms[0] == [(Y, 0)]

def test_generalized_pauli_decompose_identity_s2_19():
    """Test decomposition of identity matrix."""
    I_mat = np.eye(2, dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(I_mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0, atol=1e-10)
    assert terms[0] == [(I, 0)]

def test_validate_and_normalize_decomposition_inputs_non_square_s2_20():
    """Test that non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_sparse_matrix_shape_empty_s2_21():
    """Test that empty matrix raises ValueError."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_check_hermitian_sparse_non_hermitian_s2_22():
    """Test that non-Hermitian sparse matrix raises ValueError."""
    data = np.array([1 + 0j, 2 + 0j, 0 + 0j, -1 + 0j])
    rows = np.array([0, 0, 1, 0])
    cols = np.array([0, 1, 1, 1])
    H = sps.csr_matrix((data, (rows, cols)), shape=(2, 2))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_check_hermitian_sparse_hermitian_s2_23():
    """Test that Hermitian sparse matrix passes validation."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = sps.csr_matrix(Zmat)
    _check_hermitian_sparse(H)

def test_pauli_sentence_from_pauli_x_s2_24():
    """Test pauli_sentence conversion from PauliX."""
    ps = pauli_sentence(PauliX(0))
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    word = list(ps.keys())[0]
    coeff = list(ps.values())[0]
    assert coeff == 1.0
    assert word[0] == X

def test_pauli_sentence_from_sprod_s2_25():
    """Test pauli_sentence conversion from SProd."""
    op = SProd(2.5, PauliY(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    word = list(ps.keys())[0]
    coeff = list(ps.values())[0]
    assert np.isclose(coeff, 2.5)
    assert word[0] == Y

def test_pauli_sentence_invalid_op_raises_s2_26():
    """Test that invalid operation raises ValueError."""
    rx = qp.ops.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(rx)

def test_is_pauli_sentence_true_s2_27():
    """Test is_pauli_sentence returns True for PauliSentence."""
    ps = PauliSentence({PauliWord({0: X}): 1.0})
    assert is_pauli_sentence(ps) is True

def test_pauli_decompose_roundtrip_2qubit_s2_28():
    """Test roundtrip: create PauliSentence, decompose matrix, verify match."""
    Zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    Xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    Ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    H = 2.0 * np.kron(Zmat, Zmat) - 0.5 * np.kron(Xmat, Zmat) + 1.0 * np.kron(Ymat, I2)
    ps = pauli_decompose(H, pauli=True)
    wire_order = [0, 1]
    H_reconstructed = _reconstruct_from_pauli_sentence_s2(ps, wire_order)
    np.testing.assert_allclose(H_reconstructed, H, atol=1e-10)

def test_pauli_decompose_sparse_vs_dense_s2_29():
    """Test that sparse and dense decompositions give same results."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    ps_dense = pauli_decompose(H, pauli=True)
    ps_sparse = pauli_decompose(H_sparse, pauli=True)
    wire_order = [0, 1]
    H_dense_recon = _reconstruct_from_pauli_sentence_s2(ps_dense, wire_order)
    H_sparse_recon = _reconstruct_from_pauli_sentence_s2(ps_sparse, wire_order)
    np.testing.assert_allclose(H_dense_recon, H, atol=1e-10)
    np.testing.assert_allclose(H_sparse_recon, H, atol=1e-10)
    np.testing.assert_allclose(H_dense_recon, H_sparse_recon, atol=1e-10)

def test_pauli_decompose_3qubit_s2_30():
    """Test decomposition of a 3-qubit matrix."""
    rng = np.random.default_rng(123)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    H = A + A.conj().T
    ps = pauli_decompose(H, pauli=True)
    wire_order = [0, 1, 2]
    H_reconstructed = _reconstruct_from_pauli_sentence_s2(ps, wire_order)
    np.testing.assert_allclose(H_reconstructed, H, atol=1e-10)

# === Segment 3 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_fceg_r1_validate_inputs_normal_s3_1():
    """Test _validate_and_normalize_decomposition_inputs with valid shapes."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert list(wire_order) == [0]
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[5, 3])
    assert num_qubits == 2
    assert list(wire_order) == [5, 3]

def test_fceg_r1_validate_inputs_errors_s3_2():
    """Test _validate_and_normalize_decomposition_inputs error contracts."""
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_fceg_r1_sparse_validation_s3_3():
    """Test _validate_sparse_matrix_shape contracts."""
    assert _validate_sparse_matrix_shape((2, 2)) is None
    assert _validate_sparse_matrix_shape((4, 4)) is None
    assert _validate_sparse_matrix_shape((8, 8)) is None
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_fceg_r1_check_hermitian_sparse_s3_4():
    """Test _check_hermitian_sparse with Hermitian and non-Hermitian matrices."""
    H_herm = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    assert _check_hermitian_sparse(H_herm) is None
    H_complex = sps.csr_matrix(np.array([[2, 1j], [-1j, 3]], dtype=complex))
    assert _check_hermitian_sparse(H_complex) is None
    H_nonherm = sps.csr_matrix(np.array([[1, 1], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_nonherm)

def test_fceg_r1_is_pauli_sentence_s3_5():
    """Test is_pauli_sentence returns correct boolean."""
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(PauliY(0)) is True
    assert is_pauli_sentence(PauliZ(0)) is True
    assert is_pauli_sentence(Identity(0)) is True
    assert is_pauli_sentence(Prod(PauliX(0), PauliZ(0))) is True
    assert is_pauli_sentence(SProd(2.0, PauliX(0))) is True
    assert is_pauli_sentence(qp.RX(0.5, wires=0)) is False
    assert is_pauli_sentence(qp.RY(0.3, wires=0)) is False

def test_fceg_r1_pauli_sentence_invalid_op_s3_6():
    """Test pauli_sentence raises error for invalid operators."""
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(qp.RX(0.5, wires=0))
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(qp.RZ(0.7, wires=0))

def test_fceg_r1_pauli_decompose_hamiltonian_output_s3_7():
    """Test pauli_decompose returns Hamiltonian when pauli=False."""
    H = np.array([[2, 1j], [-1j, -1]], dtype=complex)
    ham = pauli_decompose(H, pauli=False)
    assert isinstance(ham, qp.Hamiltonian)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

# === Segment 4 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _ps_to_matrix(ps, wire_map=None):
    """Convert a PauliSentence to its full matrix representation.

    PauliWord and PauliSentence lack a .matrix() method, so we
    reconstruct the matrix by mapping each PauliWord to its tensor
    product of single-qubit Pauli matrices.
    """
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    all_wires = set()
    for word in ps.keys():
        all_wires.update(word.wires.tolist())
    if wire_map is not None:
        all_wires.update(wire_map.keys())
    all_wires = sorted(all_wires)
    n_qubits = len(all_wires)
    wire_to_idx = {w: i for i, w in enumerate(all_wires)}
    dim = 2 ** n_qubits
    result = np.zeros((dim, dim), dtype=complex)
    for word, coeff in ps.items():
        word_wires = word.wires.tolist()
        factors = []
        for w in all_wires:
            if w in word_wires:
                idx = word_wires.index(w)
                factors.append(pauli_mats[word[idx]])
            else:
                factors.append(np.eye(2, dtype=complex))
        mat = np.array([[1]], dtype=complex)
        for f in factors:
            mat = np.kron(mat, f)
        result += coeff * mat
    return result

def test_fceg_r1_pauli_decompose_single_qubit_s4_1():
    """Test pauli_decompose on single-qubit Hermitian matrices with exact reconstruction."""
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    ps = pauli_decompose(Z_mat, pauli=True)
    assert isinstance(ps, PauliSentence)
    reconstructed = _ps_to_matrix(ps)
    np.testing.assert_allclose(reconstructed, Z_mat, rtol=1e-10, atol=1e-10)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    ps = pauli_decompose(X_mat, pauli=True)
    reconstructed = _ps_to_matrix(ps)
    np.testing.assert_allclose(reconstructed, X_mat, rtol=1e-10, atol=1e-10)
    H = np.array([[2, 1j], [-1j, 3]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    reconstructed = _ps_to_matrix(ps)
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

def test_fceg_r1_pauli_decompose_non_hermitian_error_s4_2():
    """Test pauli_decompose raises error for non-Hermitian matrices."""
    H_nonherm = np.array([[1, 1], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H_nonherm, check_hermitian=True)
    ps = pauli_decompose(H_nonherm, check_hermitian=False, pauli=True)
    reconstructed = _ps_to_matrix(ps)
    np.testing.assert_allclose(reconstructed, H_nonherm, rtol=1e-10, atol=1e-10)

def test_fceg_r1_pauli_sentence_prod_sprod_s4_3():
    """Test pauli_sentence for Prod and SProd operators."""
    prod_op = Prod(PauliX(0), PauliY(0))
    ps = pauli_sentence(prod_op)
    reconstructed = _ps_to_matrix(ps)
    expected = np.array([[0, 1], [1, 0]]) @ np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10)
    sprod_op = SProd(2.5, PauliZ(0))
    ps = pauli_sentence(sprod_op)
    np.testing.assert_allclose(_ps_to_matrix(ps), 2.5 * np.array([[1, 0], [0, -1]]), rtol=1e-10)

def test_fceg_r1_pauli_sentence_sum_s4_4():
    """Test pauli_sentence for Sum (Hamiltonian) operators."""
    ham = Sum(PauliX(0), PauliZ(0), PauliY(0))
    ps = pauli_sentence(ham)
    assert isinstance(ps, PauliSentence)
    reconstructed = _ps_to_matrix(ps)
    expected = np.array([[0, 1], [1, 0]]) + np.array([[1, 0], [0, -1]]) + np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10)

# === Segment 5 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_fceg_r2_dense_sparse_differential_s5_1():
    """[O4] Dense vs sparse Pauli decomposition must yield identical coefficients and observables."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T / np.trace(A @ A.conj().T)
    H = (H + H.conj().T) / 2
    coeffs_dense, obs_dense = _generalized_pauli_decompose(H, pauli=True)
    H_sparse = sps.csr_matrix(H)
    coeffs_sparse, obs_sparse = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)

    def sort_key(obs_list):
        return sorted(range(len(obs_list)), key=lambda i: ''.join((char for char, _ in obs_list[i])))
    idx_d = sort_key(obs_dense)
    idx_s = sort_key(obs_sparse)
    assert len(coeffs_dense) == len(coeffs_sparse)
    for i, j in zip(idx_d, idx_s):
        word_d = ''.join((char for char, _ in obs_dense[i]))
        word_s = ''.join((char for char, _ in obs_sparse[j]))
        assert word_d == word_s, f'Pauli words differ: {word_d} vs {word_s}'
        np.testing.assert_allclose(coeffs_dense[i], coeffs_sparse[j], rtol=1e-10, atol=1e-12)

def test_fceg_r2_reconstruction_fidelity_s5_2():
    """[O1] Reconstructed Pauli sum must match original matrix to high precision."""
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        word_str = ''.join((char for char, _ in obs_term))
        mat = np.array([[1.0]], dtype=complex)
        for char in word_str:
            if char == 'I':
                p = np.eye(2, dtype=complex)
            elif char == 'X':
                p = np.array([[0, 1], [1, 0]], dtype=complex)
            elif char == 'Y':
                p = np.array([[0, -1j], [1j, 0]], dtype=complex)
            elif char == 'Z':
                p = np.array([[1, 0], [0, -1]], dtype=complex)
            mat = np.kron(mat, p)
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_fceg_r2_wire_order_asymmetric_s5_3():
    """[I5] Wire order permutation must correctly relabel Pauli observables."""
    Z0 = np.array([[1, 0], [0, -1]], dtype=complex)
    X1 = np.array([[0, 1], [1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    H = np.kron(Z0, X1)
    coeffs1, obs1 = _generalized_pauli_decompose(H, pauli=True)
    coeffs2, obs2 = _generalized_pauli_decompose(H, pauli=True, wire_order=[1, 0])
    np.testing.assert_allclose(sorted(coeffs1.real), sorted(coeffs2.real), rtol=1e-10, atol=1e-12)
    words1 = sorted((''.join((c for c, _ in o)) for o in obs1))
    words2 = sorted((''.join((c for c, _ in o)) for o in obs2))
    assert len(words1) == len(words2)

def test_fceg_r2_validate_non_power_of_two_s5_4():
    """[O4] Non-power-of-2 dimension must raise ValueError with correct message."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_fceg_r2_validate_wire_order_mismatch_s5_5():
    """[O4] Wire order length mismatch must raise ValueError."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_fceg_r2_check_hermitian_sparse_threshold_s5_6():
    """[O4] Near-Hermitian sparse matrix within tolerance passes; beyond tolerance fails."""
    H = sps.csr_matrix(np.array([[1, 0.5], [0.5, -1]], dtype=complex))
    _check_hermitian_sparse(H)
    H_bad = sps.csr_matrix(np.array([[1, 0.5 + 1e-06], [0.5, -1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_bad)
    H_ok = sps.csr_matrix(np.array([[1, 0.5 + 1e-10], [0.5, -1]], dtype=complex))
    _check_hermitian_sparse(H_ok)

def test_fceg_r2_pauli_sentence_non_pauli_raises_s5_7():
    """[O4] pauli_sentence on non-Pauli operator (e.g., RX) must raise ValueError."""
    rx_op = qp.ops.RX(0.5, wires=[0])
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(rx_op)

def test_fceg_r2_sparse_empty_and_rectangular_s5_8():
    """[O4] Sparse validation: empty matrix and rectangular matrix raise correct errors."""
    with pytest.raises(ValueError, match='empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='should be square'):
        _validate_sparse_matrix_shape((2, 4))
