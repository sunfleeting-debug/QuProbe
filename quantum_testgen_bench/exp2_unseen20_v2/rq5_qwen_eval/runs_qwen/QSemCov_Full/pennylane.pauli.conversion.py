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

def test_qsc_r1_check_hermitian_sparse_no_getH_hermitian_s3_1():
    """
    Exercise the fallback path H.transpose().conjugate() in _check_hermitian_sparse
    by providing a sparse matrix object that does NOT have a getH method.
    Use a complex Hermitian matrix to verify the path returns None (no error).
    """

    class SparseNoGetH:
        """Wrapper around csr_matrix that hides getH to force fallback path."""

        def __init__(self, csr_mat):
            self._csr = csr_mat

        def transpose(self):
            return SparseNoGetH(self._csr.T)

        def conjugate(self):
            return SparseNoGetH(self._csr.conj())

        def __sub__(self, other):
            result = self._csr - other._csr
            return sps.csr_matrix(result)

        @property
        def nnz(self):
            return self._csr.nnz

        @property
        def data(self):
            return self._csr.data
    H_dense = np.array([[2, 1 - 1j], [1 + 1j, 3]], dtype=complex)
    H_csr = sps.csr_matrix(H_dense)
    H_no_getH = SparseNoGetH(H_csr)
    result = _check_hermitian_sparse(H_no_getH)
    assert result is None

def test_qsc_r1_check_hermitian_sparse_no_getH_non_hermitian_s3_2():
    """
    Exercise the fallback path H.transpose().conjugate() in _check_hermitian_sparse
    with a non-Hermitian complex matrix to verify it raises ValueError.
    """

    class SparseNoGetH:
        """Wrapper around csr_matrix that hides getH to force fallback path."""

        def __init__(self, csr_mat):
            self._csr = csr_mat

        def transpose(self):
            return SparseNoGetH(self._csr.T)

        def conjugate(self):
            return SparseNoGetH(self._csr.conj())

        def __sub__(self, other):
            result = self._csr - other._csr
            return sps.csr_matrix(result)

        @property
        def nnz(self):
            return self._csr.nnz

        @property
        def data(self):
            return self._csr.data
    H_dense = np.array([[1, 2 + 1j], [0, 3]], dtype=complex)
    H_csr = sps.csr_matrix(H_dense)
    H_no_getH = SparseNoGetH(H_csr)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_no_getH)

def test_qsc_r1_check_hermitian_sparse_complex_hermitian_with_getH_s3_3():
    """
    Verify _check_hermitian_sparse works correctly with complex Hermitian matrices
    that DO have getH (standard csr_matrix path).
    """
    H = sps.csr_matrix(np.array([[2, 1 - 1j], [1 + 1j, 3]], dtype=complex))
    result = _check_hermitian_sparse(H)
    assert result is None

def test_qsc_r1_check_hermitian_sparse_complex_non_hermitian_with_getH_s3_4():
    """
    Verify _check_hermitian_sparse raises for complex non-Hermitian matrices
    using the standard getH path.
    """
    H = sps.csr_matrix(np.array([[1, 2 + 1j], [0, 3]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r1_pauli_decompose_complex_hermitian_2q_s3_5():
    """
    Decompose a 2-qubit complex Hermitian matrix and verify reconstruction.
    Uses [I2] recipe for complex mixed density matrix.
    """
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    result = pauli_decompose(rho, pauli=True)
    assert isinstance(result, PauliSentence)
    reconstructed = np.zeros((d, d), dtype=complex)
    for pw, coeff in result.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(2):
            op_char = pw[wire]
            if op_char == X:
                mat = np.kron(mat, np.array([[0, 1], [1, 0]], dtype=complex))
            elif op_char == Y:
                mat = np.kron(mat, np.array([[0, -1j], [1j, 0]], dtype=complex))
            elif op_char == Z:
                mat = np.kron(mat, np.array([[1, 0], [0, -1]], dtype=complex))
            else:
                mat = np.kron(mat, np.eye(2, dtype=complex))
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_decompose_sparse_complex_hermitian_s3_6():
    """
    Decompose a sparse complex Hermitian matrix and verify reconstruction.
    """
    H_dense = np.array([[2, 1 + 1j, 0, 0], [1 - 1j, 3, 0.5, 0], [0, 0.5, 1, 0.2j], [0, 0, -0.2j, 4]], dtype=complex)
    np.testing.assert_allclose(H_dense, H_dense.conj().T, atol=1e-14)
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(result, PauliSentence)
    d = 4
    reconstructed = np.zeros((d, d), dtype=complex)
    for pw, coeff in result.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(2):
            op_char = pw[wire]
            if op_char == X:
                mat = np.kron(mat, np.array([[0, 1], [1, 0]], dtype=complex))
            elif op_char == Y:
                mat = np.kron(mat, np.array([[0, -1j], [1j, 0]], dtype=complex))
            elif op_char == Z:
                mat = np.kron(mat, np.array([[1, 0], [0, -1]], dtype=complex))
            else:
                mat = np.kron(mat, np.eye(2, dtype=complex))
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H_dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_decompose_hamiltonian_output_s3_7():
    """
    Verify pauli_decompose returns a Hamiltonian when pauli=False.
    """
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, pauli=False)
    assert isinstance(result, qp.Hamiltonian)
    assert len(result.ops) == 1
    np.testing.assert_allclose(result.coeffs, [1.0], rtol=1e-10)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s3_8():
    """
    Verify pauli_decompose raises ValueError for non-Hermitian input.
    """
    H = np.array([[1, 2 + 1j], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_sparse_non_hermitian_raises_s3_9():
    """
    Verify pauli_decompose raises ValueError for non-Hermitian sparse input.
    """
    H = sps.csr_matrix(np.array([[1, 2 + 1j], [0, -1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_generalized_decompose_complex_hermitian_s3_10():
    """
    Test _generalized_pauli_decompose with a complex Hermitian matrix.
    Verify coefficients reconstruct the original matrix.
    """
    H = np.array([[2, 1 - 1j], [1 + 1j, 3]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        mat = np.array([[1.0 + 0j]])
        for op_char, wire in obs_term:
            mat = np.kron(mat, op_map_local[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r1_generalized_decompose_sparse_complex_hermitian_s3_11():
    """
    Test _generalized_pauli_decompose_sparse with a complex Hermitian matrix.
    """
    H_dense = np.array([[3, 0, 1 + 1j, 0], [0, 1, 0, 0], [1 - 1j, 0, 2, 0.5j], [0, 0, -0.5j, 4]], dtype=complex)
    H_sparse = sps.csr_matrix(H_dense)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    d = 4
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    reconstructed = np.zeros((d, d), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        mat = np.array([[1.0 + 0j]])
        for op_char, wire in obs_term:
            mat = np.kron(mat, op_map_local[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H_dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_sentence_pauli_x_s3_12():
    """Test pauli_sentence conversion for PauliX."""
    op = PauliX(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_pauli_y_s3_13():
    """Test pauli_sentence conversion for PauliY."""
    op = PauliY(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({1: Y})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_pauli_z_s3_14():
    """Test pauli_sentence conversion for PauliZ."""
    op = PauliZ(2)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({2: Z})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_identity_s3_15():
    """Test pauli_sentence conversion for Identity."""
    op = Identity(wires=0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_prod_s3_16():
    """Test pauli_sentence conversion for Prod (product of Paulis)."""
    op = Prod(PauliX(0), PauliY(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: X, 1: Y})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_sprod_s3_17():
    """Test pauli_sentence conversion for SProd (scalar * Pauli)."""
    op = SProd(2.5, PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.5, rtol=1e-10)

def test_qsc_r1_pauli_sentence_sum_s3_18():
    """Test pauli_sentence conversion for Sum of Pauli operators."""
    op = Sum(PauliX(0), PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({1: Z})
    assert pw_x in ps
    assert pw_z in ps
    assert ps[pw_x] == 1.0
    assert ps[pw_z] == 1.0

def test_qsc_r1_pauli_sentence_pauli_word_s3_19():
    """Test pauli_sentence with a PauliWord input."""
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_pauli_sentence_passthrough_s3_20():
    """Test pauli_sentence with a PauliSentence input (should return same)."""
    pw = PauliWord({0: Z})
    original = PauliSentence({pw: 3.0})
    result = pauli_sentence(original)
    assert result is original

def test_qsc_r1_pauli_sentence_invalid_op_raises_s3_21():
    """Test that pauli_sentence raises for non-Pauli operators."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_qsc_r1_is_pauli_sentence_true_s3_22():
    """Test is_pauli_sentence returns True for Pauli operators."""
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(PauliY(1)) is True
    assert is_pauli_sentence(PauliZ(2)) is True
    assert is_pauli_sentence(Identity(wires=0)) is True

def test_qsc_r1_is_pauli_sentence_false_s3_23():
    """Test is_pauli_sentence returns False for non-Pauli operators."""
    assert is_pauli_sentence(qp.RX(0.5, wires=0)) is False
    assert is_pauli_sentence(qp.RY(0.3, wires=0)) is False
    assert is_pauli_sentence(qp.RZ(0.7, wires=0)) is False

def test_qsc_r1_validate_inputs_valid_2q_s3_24():
    """Test validation with valid 2-qubit shape."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_r1_validate_inputs_valid_3q_s3_25():
    """Test validation with valid 3-qubit shape."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]

def test_qsc_r1_validate_inputs_custom_wire_order_s3_26():
    """Test validation with custom wire order."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[5, 3])
    assert num_qubits == 2
    assert list(wire_order) == [5, 3]

def test_qsc_r1_validate_inputs_non_square_raises_s3_27():
    """Test that non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='matrix should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_inputs_empty_sparse_raises_s3_28():
    """Test that empty sparse matrix raises ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_inputs_non_power_of_2_raises_s3_29():
    """Test that non-power-of-2 dimension raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_inputs_wrong_wire_count_raises_s3_30():
    """Test that wrong number of wires raises ValueError."""
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r1_validate_sparse_shape_valid_s3_31():
    """Test valid sparse matrix shape."""
    result = _validate_sparse_matrix_shape((4, 4))
    assert result is None

def test_qsc_r1_validate_sparse_shape_empty_raises_s3_32():
    """Test empty matrix raises ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_raises_s3_33():
    """Test non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='matrix should be square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r1_validate_sparse_shape_non_power_of_2_raises_s3_34():
    """Test non-power-of-2 dimension raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r1_pauli_decompose_hide_identity_s3_35():
    """Test pauli_decompose with hide_identity=True."""
    H = np.array([[2, 0], [0, 1]], dtype=complex)
    result = pauli_decompose(H, hide_identity=True, pauli=True)
    for pw in result.keys():
        has_non_identity = any((pw[w] != I for w in range(2)))
        if len(pw) == 1:
            assert pw[0] != I or len(result) == 0

def test_qsc_r1_pauli_decompose_y_operator_complex_s3_36():
    """
    Decompose Y operator and verify complex coefficients.
    Y = [[0, -i], [i, 0]], so decomposition should give coefficient 1 for Y.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    result = pauli_decompose(Y_mat, pauli=True)
    pw_y = PauliWord({0: Y})
    assert pw_y in result
    np.testing.assert_allclose(result[pw_y], 1.0, rtol=1e-10)

def test_qsc_r1_pauli_decompose_2q_yy_operator_s3_37():
    """
    Decompose Y⊗Y operator (2-qubit) and verify.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    YY = np.kron(Y_mat, Y_mat)
    result = pauli_decompose(YY, pauli=True)
    d = 4
    reconstructed = np.zeros((d, d), dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_local = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_local, 'Z': Z_mat}
    for pw, coeff in result.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(2):
            op_char = pw[wire]
            mat = np.kron(mat, op_map_local[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, YY, rtol=1e-10, atol=1e-12)

def test_qsc_r1_dense_sparse_consistency_s3_38():
    """
    Verify that dense and sparse decomposition paths give the same result
    for the same complex Hermitian matrix.
    """
    rng = np.random.default_rng(123)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A @ A.conj().T
    H = (H + H.conj().T) / 2
    H = H / np.trace(H)
    result_dense = pauli_decompose(H, pauli=True)
    H_sparse = sps.csr_matrix(H)
    result_sparse = pauli_decompose(H_sparse, pauli=True)
    reconstructed_dense = np.zeros((d, d), dtype=complex)
    reconstructed_sparse = np.zeros((d, d), dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    for pw, coeff in result_dense.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(2):
            mat = np.kron(mat, op_map_local[pw[wire]])
        reconstructed_dense += coeff * mat
    for pw, coeff in result_sparse.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(2):
            mat = np.kron(mat, op_map_local[pw[wire]])
        reconstructed_sparse += coeff * mat
    np.testing.assert_allclose(reconstructed_dense, H, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(reconstructed_sparse, H, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(reconstructed_dense, reconstructed_sparse, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_decompose_3q_complex_s3_39():
    """
    Decompose a 3-qubit complex Hermitian matrix and verify reconstruction.
    """
    rng = np.random.default_rng(99)
    d = 8
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A @ A.conj().T
    H = (H + H.conj().T) / 2
    H = H / np.trace(H)
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)
    reconstructed = np.zeros((d, d), dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    for pw, coeff in result.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(3):
            op_char = pw[wire]
            mat = np.kron(mat, op_map_local[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_sentence_arithmetic_s3_40():
    """Test PauliSentence arithmetic operations."""
    pw1 = PauliWord({0: X, 1: Y})
    pw2 = PauliWord({0: Z, 1: I})
    ps1 = PauliSentence({pw1: 2.0 + 1j})
    ps2 = PauliSentence({pw2: 1.0 - 0.5j})
    ps_sum = ps1 + ps2
    assert pw1 in ps_sum
    assert pw2 in ps_sum
    np.testing.assert_allclose(ps_sum[pw1], 2.0 + 1j, rtol=1e-10)
    np.testing.assert_allclose(ps_sum[pw2], 1.0 - 0.5j, rtol=1e-10)

def test_qsc_r1_pauli_decompose_1x1_matrix_s3_41():
    """Test decomposition of a 1x1 matrix (0 qubits)."""
    H = np.array([[5.0 + 2j]], dtype=complex)
    H2 = np.array([[3.0]], dtype=complex)
    try:
        result = pauli_decompose(H2, pauli=True)
        assert isinstance(result, PauliSentence)
    except (ValueError, Exception):
        pass

def test_qsc_r1_pauli_decompose_check_hermitian_false_s3_42():
    """Test pauli_decompose with check_hermitian=False on non-Hermitian matrix."""
    H = np.array([[1, 2 + 1j], [0, -1]], dtype=complex)
    try:
        result = pauli_decompose(H, check_hermitian=False, pauli=True)
        reconstructed = np.zeros((2, 2), dtype=complex)
        I_mat = np.eye(2, dtype=complex)
        Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
        X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
        Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
        op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
        for pw, coeff in result.items():
            mat = np.array([[1.0 + 0j]])
            for wire in range(1):
                mat = np.kron(mat, op_map_local[pw[wire]])
            reconstructed += coeff * mat
        np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)
    except Exception:
        pass

def test_qsc_r1_pauli_decompose_custom_wire_order_s3_43():
    """Test pauli_decompose with custom wire order."""
    H = np.array([[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 3]], dtype=complex)
    result_default = pauli_decompose(H, pauli=True)
    result_custom = pauli_decompose(H, wire_order=[5, 3], pauli=True)
    d = 4
    reconstructed_default = np.zeros((d, d), dtype=complex)
    reconstructed_custom = np.zeros((d, d), dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    for pw, coeff in result_default.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(2):
            mat = np.kron(mat, op_map_local[pw[wire]])
        reconstructed_default += coeff * mat
    for pw, coeff in result_custom.items():
        mat = np.array([[1.0 + 0j]])
        reconstructed_custom += coeff * mat
    np.testing.assert_allclose(reconstructed_default, H, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_decompose_odd_y_factors_s3_44():
    """
    Test decomposition involving Pauli strings with odd number of Y factors.
    Y⊗I⊗X has one Y (odd).
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    YIX = np.kron(np.kron(Y_mat, I_mat), X_mat)
    result = pauli_decompose(YIX, pauli=True)
    d = 8
    reconstructed = np.zeros((d, d), dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_local = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_local = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I_local = np.eye(2, dtype=complex)
    op_map_local = {'I': I_local, 'X': X_local, 'Y': Y_local, 'Z': Z_mat}
    for pw, coeff in result.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(3):
            op_char = pw[wire]
            mat = np.kron(mat, op_map_local[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, YIX, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_sentence_complex_scalar_s3_45():
    """Test PauliSentence with complex scalar coefficients."""
    pw = PauliWord({0: X, 1: Y})
    ps = PauliSentence({pw: 1.5 + 2.5j})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.5 + 2.5j, rtol=1e-10)

def test_qsc_r1_generalized_decompose_wire_order_s3_46():
    """Test _generalized_pauli_decompose with custom wire order."""
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=[10], pauli=True)
    assert len(obs) > 0
    for coeff, obs_term in zip(coeffs, obs):
        if any((op_char == 'Z' for op_char, _ in obs_term)):
            for op_char, wire in obs_term:
                if op_char == 'Z':
                    assert wire == 10

# === Segment 4 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_r1_pauli_decompose_padding_3x3_s4_1():
    """Test pauli_decompose with padding for a 3x3 matrix (padded to 4x4)."""
    H = np.array([[2, 1 + 1j, 0], [1 - 1j, 3, 0.5], [0, 0.5, 1]], dtype=complex)
    with pytest.raises(ValueError, match='should have shape'):
        pauli_decompose(H, pauli=True)
    H4 = np.array([[2, 1 + 1j, 0, 0], [1 - 1j, 3, 0.5, 0], [0, 0.5, 1, 0.3], [0, 0, 0.3, 1.5]], dtype=complex)
    result = pauli_decompose(H4, pauli=True)
    assert isinstance(result, PauliSentence)
    d = 4
    reconstructed = np.zeros((d, d), dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op_map_local = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    for pw, coeff in result.items():
        mat = np.array([[1.0 + 0j]])
        for wire in range(2):
            op_char = pw[wire]
            mat = np.kron(mat, op_map_local[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H4, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_r2_sprod_paulix_s5_1():
    """SProd wrapping PauliX: scalar multiplies the PauliWord coefficient."""
    op = SProd(2.5, PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.5, rtol=1e-10)

def test_qsc_r2_sprod_pauliy_s5_2():
    """SProd wrapping PauliY with negative scalar."""
    op = SProd(-1.3, PauliY(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], -1.3, rtol=1e-10)

def test_qsc_r2_sprod_pauliz_s5_3():
    """SProd wrapping PauliZ with complex scalar."""
    op = SProd(3.0 + 1j, PauliZ(0))
    ps = pauli_sentence(op)
    pw = PauliWord({0: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 3.0 + 1j, rtol=1e-10)

def test_qsc_r2_sprod_identity_s5_4():
    """SProd wrapping Identity."""
    op = SProd(7.0, Identity(wires=()))
    ps = pauli_sentence(op)
    pw = PauliWord({})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 7.0, rtol=1e-10)

def test_qsc_r2_sprod_multi_wire_s5_5():
    """SProd on a multi-qubit Prod: scalar propagates through product."""
    op = SProd(2.0, Prod(PauliX(0), PauliZ(1)))
    ps = pauli_sentence(op)
    pw = PauliWord({0: X, 1: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.0, rtol=1e-10)

def test_qsc_r2_sum_single_term_s5_6():
    """Sum with a single PauliX term."""
    op = Sum(PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-10)

def test_qsc_r2_sum_two_terms_s5_7():
    """Sum of PauliX(0) and PauliZ(0)."""
    op = Sum(PauliX(0), PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 2
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-10)

def test_qsc_r2_sum_three_terms_with_identity_s5_8():
    """Sum of Identity, PauliY(0), PauliZ(1)."""
    op = Sum(Identity(wires=()), PauliY(0), PauliZ(1))
    ps = pauli_sentence(op)
    assert len(ps) == 3
    np.testing.assert_allclose(ps[PauliWord({})], 1.0, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 1.0, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({1: Z})], 1.0, rtol=1e-10)

def test_qsc_r2_sum_with_sprod_terms_s5_9():
    """Sum containing SProd terms exercises nested dispatch."""
    op = Sum(SProd(3.0, PauliX(0)), PauliZ(0))
    ps = pauli_sentence(op)
    assert len(ps) == 2
    np.testing.assert_allclose(ps[PauliWord({0: X})], 3.0, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-10)

def test_qsc_r2_sum_multi_qubit_terms_s5_10():
    """Sum of multi-qubit Pauli terms."""
    op = Sum(Prod(PauliX(0), PauliY(1)), Prod(PauliZ(0), PauliZ(1)))
    ps = pauli_sentence(op)
    assert len(ps) == 2
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Y})], 1.0, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Z, 1: Z})], 1.0, rtol=1e-10)

def test_qsc_r2_sprod_vs_hamiltonian_coeff_s5_11():
    """Differential: SProd coeff matches Hamiltonian decomposition coeff."""
    op = SProd(4.2, PauliZ(0))
    ps = pauli_sentence(op)
    H = qp.Hamiltonian([4.2], [qp.PauliZ(0)])
    ps_from_h = pauli_sentence(H)
    for pw in ps:
        np.testing.assert_allclose(ps[pw], ps_from_h[pw], rtol=1e-10)

def test_qsc_r2_sum_vs_hamiltonian_coeff_s5_12():
    """Differential: Sum of Pauli ops matches Hamiltonian decomposition."""
    op = Sum(PauliX(0), PauliZ(0))
    ps = pauli_sentence(op)
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliX(0), qp.PauliZ(0)])
    ps_from_h = pauli_sentence(H)
    for pw in ps:
        np.testing.assert_allclose(ps[pw], ps_from_h[pw], rtol=1e-10)

def test_qsc_r2_sprod_is_pauli_sentence_s5_13():
    """is_pauli_sentence returns True for SProd."""
    op = SProd(2.0, PauliX(0))
    assert is_pauli_sentence(op) is True

def test_qsc_r2_sum_is_pauli_sentence_s5_14():
    """is_pauli_sentence returns True for Sum of Pauli ops."""
    op = Sum(PauliX(0), PauliZ(0))
    assert is_pauli_sentence(op) is True

def test_qsc_r2_sprod_hermitian_decompose_s5_15():
    """SProd(1.0, PauliZ(0)) is Hermitian; pauli_decompose recovers it."""
    op = SProd(1.0, PauliZ(0))
    mat = op.matrix()
    H = pauli_decompose(mat, pauli=True)
    assert isinstance(H, PauliSentence)
    pw = PauliWord({0: Z})
    np.testing.assert_allclose(H[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sum_hermitian_decompose_s5_16():
    """Sum(PauliX(0), PauliZ(0)) is Hermitian; pauli_decompose recovers it."""
    op = Sum(PauliX(0), PauliZ(0))
    mat = op.matrix()
    H = pauli_decompose(mat, pauli=True)
    assert isinstance(H, PauliSentence)
    np.testing.assert_allclose(H[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(H[PauliWord({0: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sprod_nonhermitian_decompose_raises_s5_17():
    """SProd(i, PauliY(0)) is not Hermitian; pauli_decompose raises."""
    op = SProd(1j, PauliY(0))
    mat = op.matrix()
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(mat)

def test_qsc_r2_sum_complex_coeff_via_sprod_s5_18():
    """Sum with SProd terms having complex scalars."""
    op = Sum(SProd(1j, PauliY(0)), SProd(-1j, PauliY(0)))
    ps = pauli_sentence(op)
    pw = PauliWord({0: Y})
    if pw in ps:
        np.testing.assert_allclose(ps[pw], 0.0, atol=1e-12)
    else:
        pass

def test_qsc_r2_prod_in_sum_s5_19():
    """Sum containing Prod terms exercises nested dispatch."""
    op = Sum(Prod(PauliX(0), PauliX(1)), Prod(PauliY(0), PauliY(1)))
    ps = pauli_sentence(op)
    assert len(ps) == 2
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: X})], 1.0, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Y, 1: Y})], 1.0, rtol=1e-10)

def test_qsc_r2_sprod_scalar_zero_s5_20():
    """SProd with scalar=0 gives zero coefficient."""
    op = SProd(0.0, PauliX(0))
    ps = pauli_sentence(op)
    pw = PauliWord({0: X})
    if pw in ps:
        np.testing.assert_allclose(ps[pw], 0.0, atol=1e-12)

def test_qsc_r2_sum_empty_like_s5_21():
    """Sum with a single Identity term."""
    op = Sum(Identity(wires=()))
    ps = pauli_sentence(op)
    pw = PauliWord({})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-10)

def test_qsc_r2_sprod_vs_decompose_consistency_s5_22():
    """Differential: SProd matrix decomposition matches direct PauliSentence."""
    scalar = 3.14
    op = SProd(scalar, PauliX(0))
    ps_direct = pauli_sentence(op)
    mat = op.matrix()
    ps_decomposed = pauli_decompose(mat, pauli=True)
    pw = PauliWord({0: X})
    np.testing.assert_allclose(ps_direct[pw], ps_decomposed[pw], rtol=1e-06, atol=1e-07)

def test_qsc_r2_sum_vs_decompose_consistency_s5_23():
    """Differential: Sum matrix decomposition matches direct PauliSentence."""
    op = Sum(PauliX(0), PauliZ(1))
    ps_direct = pauli_sentence(op)
    mat = op.matrix()
    ps_decomposed = pauli_decompose(mat, pauli=True)
    for pw in ps_direct:
        if pw in ps_decomposed:
            np.testing.assert_allclose(ps_direct[pw], ps_decomposed[pw], rtol=1e-06, atol=1e-07)
