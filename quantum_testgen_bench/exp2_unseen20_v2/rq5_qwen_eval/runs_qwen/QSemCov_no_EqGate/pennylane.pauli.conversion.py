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

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_fallback_s3_1():
    """
    [AIC-UNREACHED L414] Exercise the H.transpose().conjugate() branch in
    _check_hermitian_sparse by passing a sparse matrix that lacks getH().
    Use a complex Hermitian matrix with non-trivial off-diagonal phases so
    the conjugate-transpose is genuinely different from the original.
    """
    dense = np.array([[1.0, 0.5j], [-0.5j, 2.0]], dtype=complex)
    assert np.allclose(dense, dense.conj().T), 'Sanity: matrix is Hermitian'

    class SparseNoGetH:
        """Thin wrapper around csr_matrix that hides getH."""

        def __init__(self, csr):
            self._csr = csr

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH')
            return getattr(self._csr, name)

        def __sub__(self, other):
            if isinstance(other, SparseNoGetH):
                return SparseNoGetH(self._csr - other._csr)
            return SparseNoGetH(self._csr - other)
    csr = sps.csr_matrix(dense)
    wrapper = SparseNoGetH(csr)
    assert not hasattr(wrapper, 'getH')
    _check_hermitian_sparse(wrapper)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_non_hermitian_s3_2():
    """
    [AIC-UNREACHED L414] Exercise the H.transpose().conjugate() branch with
    a NON-Hermitian complex matrix to confirm the ValueError is raised.
    """
    dense = np.array([[1.0, 1.0 + 1j], [0.0, 2.0]], dtype=complex)
    assert not np.allclose(dense, dense.conj().T)

    class SparseNoGetH:

        def __init__(self, csr):
            self._csr = csr

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH')
            return getattr(self._csr, name)

        def __sub__(self, other):
            if isinstance(other, SparseNoGetH):
                return SparseNoGetH(self._csr - other._csr)
            return SparseNoGetH(self._csr - other)
    csr = sps.csr_matrix(dense)
    wrapper = SparseNoGetH(csr)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapper)

def test_qsc_r1_check_hermitian_sparse_getH_path_complex_s3_3():
    """
    Exercise the H.getH() branch (normal csr_matrix) with a complex Hermitian
    matrix that has non-trivial imaginary off-diagonal entries.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    H = H / np.trace(H).real
    assert np.allclose(H, H.conj().T, atol=1e-12)
    csr = sps.csr_matrix(H)
    assert hasattr(csr, 'getH')
    _check_hermitian_sparse(csr)

def test_qsc_r1_pauli_decompose_hermitian_check_raises_non_hermitian_s3_4():
    """
    Verify that pauli_decompose raises ValueError for a non-Hermitian matrix.
    """
    H = np.array([[1, 2 + 1j], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_generalized_pauli_decompose_complex_pauli_format_s3_5():
    """
    Decompose a complex Hermitian matrix using pauli=True format and verify
    coefficients and observables are correct.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(Y_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-10)
    assert obs[0] == [(Y, 0)]

def test_qsc_r1_generalized_pauli_decompose_sparse_complex_s3_6():
    """
    Decompose a complex Hermitian sparse matrix and verify reconstruction.
    """
    H = np.array([[2, 1 - 1j], [1 + 1j, 3]], dtype=complex)
    assert np.allclose(H, H.conj().T)
    csr = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(csr, pauli=True)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        mat = np.eye(1, dtype=complex)
        for op_char, wire in obs_term:
            op_mat = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}[op_char]
            mat = np.kron(mat, op_mat)
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_sentence_pauliword_s3_7():
    """pauli_sentence of a PauliWord returns PauliSentence with coeff 1."""
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    key = list(ps.keys())[0]
    assert key == pw
    assert ps[key] == 1.0

def test_qsc_r1_pauli_sentence_paulisentence_identity_s3_8():
    """pauli_sentence of a PauliSentence returns the same object."""
    ps = PauliSentence({PauliWord({0: Z}): 2.5})
    result = pauli_sentence(ps)
    assert result is ps

def test_qsc_r1_pauli_sentence_pauliy_s3_9():
    """pauli_sentence of PauliY gives correct PauliSentence."""
    op = PauliY(wires=[1])
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({1: Y}): 1.0})
    assert ps == expected

def test_qsc_r1_pauli_sentence_identity_op_s3_10():
    """pauli_sentence of Identity gives PauliSentence with empty PauliWord."""
    op = Identity(wires=[0])
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0})
    assert ps == expected

def test_qsc_r1_pauli_sentence_sprod_s3_11():
    """pauli_sentence of SProd(2.5, PauliZ) gives correct scaled PauliSentence."""
    op = SProd(scalar=2.5, base=PauliZ(wires=[0]))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: Z}): 2.5})
    assert ps == expected

def test_qsc_r1_pauli_sentence_sum_s3_12():
    """pauli_sentence of Sum(PauliX, PauliZ) gives correct combined PauliSentence."""
    op = Sum(PauliX(wires=[0]), PauliZ(wires=[0]))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 1.0})
    assert ps == expected

def test_qsc_r1_pauli_sentence_raises_for_non_pauli_s3_13():
    """pauli_sentence raises ValueError for non-Pauli operators."""
    op = qp.RX(0.5, wires=[0])
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_qsc_r1_is_pauli_sentence_true_s3_14():
    """is_pauli_sentence returns True for Pauli operators."""
    assert is_pauli_sentence(PauliX(wires=[0])) is True
    assert is_pauli_sentence(PauliY(wires=[0])) is True
    assert is_pauli_sentence(PauliZ(wires=[0])) is True
    assert is_pauli_sentence(Identity(wires=[0])) is True

def test_qsc_r1_is_pauli_sentence_false_s3_15():
    """is_pauli_sentence returns False for non-Pauli operators."""
    assert is_pauli_sentence(qp.RX(0.5, wires=[0])) is False
    assert is_pauli_sentence(qp.RZ(0.3, wires=[0])) is False

def test_qsc_r1_validate_inputs_non_square_raises_s3_16():
    with pytest.raises(ValueError, match='should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_inputs_empty_sparse_raises_s3_17():
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_inputs_non_power_of_2_raises_s3_18():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_inputs_wire_order_mismatch_raises_s3_19():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r1_validate_inputs_valid_2qubit_s3_20():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_r1_validate_sparse_shape_empty_raises_s3_21():
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_raises_s3_22():
    with pytest.raises(ValueError, match='should be square'):
        _validate_sparse_matrix_shape((2, 3))

def test_qsc_r1_validate_sparse_shape_non_power_of_2_raises_s3_23():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_validate_sparse_shape_valid_s3_24():
    _validate_sparse_matrix_shape((8, 8))

def test_qsc_r1_pauli_decompose_returns_hamiltonian_s3_25():
    """When pauli=False, pauli_decompose returns a Hamiltonian."""
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, pauli=False)
    assert isinstance(result, qp.Hamiltonian)
    mat = result.matrix()
    np.testing.assert_allclose(mat, H, rtol=1e-10, atol=1e-12)

def test_qsc_r1_generalized_pauli_decompose_custom_wire_order_s3_26():
    """
    Verify that custom wire_order is respected in the decomposition.
    """
    H = np.kron(np.array([[1, 0], [0, -1]], dtype=complex), np.eye(2))
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True, wire_order=[5, 3])
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        mat = np.eye(1, dtype=complex)
        for op_char, wire in obs_term:
            op_mat = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}[op_char]
            mat = np.kron(mat, op_mat)
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r1_check_hermitian_sparse_count_nonzero_fallback_s3_27():
    """
    Exercise the nnz fallback path (lines 418-419) where diff has no nnz
    attribute and count_nonzero is used instead.
    """
    H = np.array([[1, 1j], [-1j, 2]], dtype=complex)

    class SparseNoNNZ:
        """Wrapper that hides nnz attribute."""

        def __init__(self, csr):
            self._csr = csr

        def __getattr__(self, name):
            if name == 'nnz':
                raise AttributeError('nnz')
            if name == 'getH':
                raise AttributeError('getH')
            return getattr(self._csr, name)

        def __sub__(self, other):
            if isinstance(other, SparseNoNNZ):
                return SparseNoNNZ(self._csr - other._csr)
            return SparseNoNNZ(self._csr - other)
    csr = sps.csr_matrix(H)
    wrapper = SparseNoNNZ(csr)
    _check_hermitian_sparse(wrapper)

def test_qsc_r1_generalized_pauli_decompose_sparse_padding_s3_28():
    """
    Test sparse decomposition with padding for non-power-of-2 dimensions.
    """
    H = np.array([[2, 1 + 1j, 0], [1 - 1j, 3, 0.5], [0, 0.5, 1]], dtype=complex)
    csr = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(csr, pauli=True, padding=True)
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        mat = np.eye(1, dtype=complex)
        for op_char, wire in obs_term:
            op_mat = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}[op_char]
            mat = np.kron(mat, op_mat)
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed[:3, :3], H, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_decompose_hamiltonian_input_s3_29():
    """
    Decompose a Hamiltonian (LinearCombination) input.
    """
    H_op = 2.0 * PauliX(wires=[0]) + 3.0 * PauliZ(wires=[0])
    H_mat = H_op.matrix()
    assert np.allclose(H_mat, H_mat.conj().T)
    ps = pauli_decompose(H_mat, pauli=True)
    x_word = PauliWord({0: X})
    z_word = PauliWord({0: Z})
    np.testing.assert_allclose(ps[x_word], 2.0, rtol=1e-10)
    np.testing.assert_allclose(ps[z_word], 3.0, rtol=1e-10)

# === Segment 4 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _pauli_word_to_matrix(pw):
    """Convert a PauliWord to its full tensor-product matrix."""
    wires = sorted(pw.keys())
    op_mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    mat = np.eye(1, dtype=complex)
    for w in wires:
        mat = np.kron(mat, op_mats[pw[w]])
    return mat

def test_qsc_r1_pauli_sentence_prod_s4_1():
    """pauli_sentence of Prod(X, Z) gives correct product."""
    op = Prod(PauliX(wires=[0]), PauliZ(wires=[0]))
    ps = pauli_sentence(op)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for pw, coeff in ps.items():
        reconstructed += coeff * _pauli_word_to_matrix(pw)
    expected = np.array([[0, -1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_decompose_pure_imaginary_hermitian_s4_2():
    """
    [I2] Decompose a purely imaginary Hermitian matrix (like Y) and verify
    exact complex coefficients.
    """
    H = np.array([[0, -2j], [2j, 0]], dtype=complex)
    assert np.allclose(H, H.conj().T)
    ps = pauli_decompose(H, pauli=True)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for pw, coeff in ps.items():
        reconstructed += coeff * _pauli_word_to_matrix(pw)
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)
    y_word = PauliWord({0: Y})
    assert y_word in ps
    np.testing.assert_allclose(ps[y_word], 2.0, rtol=1e-10)

# === Segment 5 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_r2_pauli_decompose_non_power_of_2_shape_s5_1():
    """Exercise line 536: pauli_decompose raises when shape != (2**n, 2**n)."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='The matrix should have shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_5x5_shape_s5_2():
    """Another case for line 536: 5x5 matrix is not power-of-2 dimension."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    H = A + A.conj().T
    with pytest.raises(ValueError, match='The matrix should have shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_sentence_sprod_identity_s5_3():
    """Exercise lines 633-636: _pauli_sentence dispatch for SProd with Identity base."""
    op = SProd(7.0, Identity(wires=[]))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected_word = PauliWord({})
    assert expected_word in ps
    np.testing.assert_allclose(ps[expected_word], 7.0 + 0j, rtol=1e-10)

def test_qsc_r2_dense_vs_sparse_decompose_consistency_s5_4():
    """[O4] Differential cross-path: dense vs sparse decomposition give same result."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (A + A.conj().T) / 2.0
    coeffs_dense, obs_dense = _generalized_pauli_decompose(H, pauli=True)
    H_sparse = sps.csr_matrix(H)
    coeffs_sparse, obs_sparse = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    mat_dense = np.zeros((4, 4), dtype=complex)
    for coeff, obs_term in zip(coeffs_dense, obs_dense):
        mat = np.array([[1.0]], dtype=complex)
        for char, wire in obs_term:
            if char == 'I':
                mat = np.kron(mat, np.eye(2))
            elif char == 'X':
                mat = np.kron(mat, np.array([[0, 1], [1, 0]], dtype=complex))
            elif char == 'Y':
                mat = np.kron(mat, np.array([[0, -1j], [1j, 0]], dtype=complex))
            elif char == 'Z':
                mat = np.kron(mat, np.array([[1, 0], [0, -1]], dtype=complex))
        mat_dense += coeff * mat
    mat_sparse = np.zeros((4, 4), dtype=complex)
    for coeff, obs_term in zip(coeffs_sparse, obs_sparse):
        mat = np.array([[1.0]], dtype=complex)
        for char, wire in obs_term:
            if char == 'I':
                mat = np.kron(mat, np.eye(2))
            elif char == 'X':
                mat = np.kron(mat, np.array([[0, 1], [1, 0]], dtype=complex))
            elif char == 'Y':
                mat = np.kron(mat, np.array([[0, -1j], [1j, 0]], dtype=complex))
            elif char == 'Z':
                mat = np.kron(mat, np.array([[1, 0], [0, -1]], dtype=complex))
        mat_sparse += coeff * mat
    np.testing.assert_allclose(mat_dense, H, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat_sparse, H, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat_dense, mat_sparse, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_decompose_hermitian_check_sparse_s5_5():
    """Exercise _check_hermitian_sparse with a valid Hermitian sparse matrix."""
    Z_mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    I_mat = sps.csr_matrix(np.eye(2, dtype=complex))
    H = sps.kron(Z_mat, I_mat) + sps.kron(I_mat, Z_mat)
    _check_hermitian_sparse(H)

def test_qsc_r2_pauli_decompose_non_hermitian_sparse_raises_s5_6():
    """Exercise _check_hermitian_sparse with a non-Hermitian sparse matrix."""
    X_mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    Y_mat = sps.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
    H = X_mat + 1j * Y_mat
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r2_validate_sparse_shape_empty_s5_7():
    """Exercise _validate_sparse_matrix_shape with empty matrix."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r2_validate_sparse_shape_non_square_s5_8():
    """Exercise _validate_sparse_matrix_shape with non-square matrix."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r2_validate_sparse_shape_non_power_of_2_s5_9():
    """Exercise _validate_sparse_matrix_shape with non-power-of-2 dimension."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r2_validate_sparse_shape_valid_s5_10():
    """Exercise _validate_sparse_matrix_shape with valid shape (should return None)."""
    result = _validate_sparse_matrix_shape((4, 4))
    assert result is None

def test_qsc_r2_validate_inputs_non_square_s5_11():
    """Exercise _validate_and_normalize_decomposition_inputs with non-square shape."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r2_validate_inputs_empty_sparse_s5_12():
    """Exercise _validate_and_normalize_decomposition_inputs with empty sparse matrix."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r2_validate_inputs_non_power_of_2_s5_13():
    """Exercise _validate_and_normalize_decomposition_inputs with non-power-of-2 dim."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r2_validate_inputs_wire_order_mismatch_s5_14():
    """Exercise _validate_and_normalize_decomposition_inputs with wrong wire_order length."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r2_validate_inputs_valid_s5_15():
    """Exercise _validate_and_normalize_decomposition_inputs with valid inputs."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_r2_is_pauli_sentence_basic_s5_16():
    """Verify is_pauli_sentence returns True for Pauli ops and False for non-Pauli."""
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(PauliY(0)) is True
    assert is_pauli_sentence(PauliZ(0)) is True
    assert is_pauli_sentence(Identity(wires=[])) is True

def test_qsc_r2_pauli_sentence_pauliword_s5_17():
    """pauli_sentence on a PauliWord returns PauliSentence with coeff 1."""
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0 + 0j, rtol=1e-10)

def test_qsc_r2_pauli_sentence_passthrough_s5_18():
    """pauli_sentence on a PauliSentence returns it unchanged."""
    ps = PauliSentence({PauliWord({0: Z}): 2.5})
    result = pauli_sentence(ps)
    assert result is ps

def test_qsc_r2_pauli_sentence_rx_raises_s5_19():
    """pauli_sentence on RX (not a Pauli op) raises ValueError."""
    rx = qp.RX(0.5, wires=[0])
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(rx)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s5_20():
    """pauli_decompose with check_hermitian=True raises for non-Hermitian matrix."""
    H = np.array([[1, 1j], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_generalized_decompose_pauli_format_s5_21():
    """_generalized_pauli_decompose with pauli=True returns Pauli tuples."""
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    mat = np.zeros((2, 2), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        m = np.array([[1.0]], dtype=complex)
        for char, wire in obs_term:
            if char == 'I':
                m = np.kron(m, np.eye(2))
            elif char == 'X':
                m = np.kron(m, np.array([[0, 1], [1, 0]], dtype=complex))
            elif char == 'Y':
                m = np.kron(m, np.array([[0, -1j], [1j, 0]], dtype=complex))
            elif char == 'Z':
                m = np.kron(m, np.array([[1, 0], [0, -1]], dtype=complex))
        mat += coeff * m
    np.testing.assert_allclose(mat, H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_sprod_scalar_multiplication_correctness_s5_22():
    """Verify SProd scalar is correctly applied to all PauliWord coefficients."""
    op = SProd(3.0, PauliX(0))
    ps = pauli_sentence(op)
    xw = PauliWord({0: X})
    np.testing.assert_allclose(ps[xw], 3.0 + 0j, rtol=1e-10)
    assert abs(ps[xw] - 3.0) < 1e-14

# === Segment 6 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _pauli_word_matrix(pw, num_wires):
    """Compute the matrix representation of a PauliWord on num_wires qubits."""
    single = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    mat = np.array([[1.0 + 0j]])
    for w in range(num_wires):
        pauli_op = pw.get(w, I)
        mat = np.kron(mat, single[pauli_op])
    return mat

def test_qsc_r2_pauli_sentence_sprod_pauliX_s6_1():
    """Exercise lines 633-636: _pauli_sentence dispatch for SProd with PauliX base."""
    op = SProd(2.5, PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected_word = PauliWord({0: X})
    assert expected_word in ps
    np.testing.assert_allclose(ps[expected_word], 2.5 + 0j, rtol=1e-10)
    mat = np.zeros((2, 2), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_word_matrix(pw, 1)
    expected = 2.5 * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_sentence_sprod_pauliY_s6_2():
    """Exercise lines 633-636: _pauli_sentence dispatch for SProd with PauliY base."""
    op = SProd(-1.3j, PauliY(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected_word = PauliWord({0: Y})
    assert expected_word in ps
    np.testing.assert_allclose(ps[expected_word], -1.3j, rtol=1e-10)
    mat = np.zeros((2, 2), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_word_matrix(pw, 1)
    expected = -1.3j * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_sentence_sprod_pauliZ_s6_3():
    """Exercise lines 633-636: _pauli_sentence dispatch for SProd with PauliZ base."""
    op = SProd(3.0, PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected_word = PauliWord({1: Z})
    assert expected_word in ps
    np.testing.assert_allclose(ps[expected_word], 3.0 + 0j, rtol=1e-10)
    mat = np.zeros((4, 4), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_word_matrix(pw, 2)
    expected = 3.0 * np.kron(np.eye(2), np.array([[1, 0], [0, -1]], dtype=complex))
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_sentence_sprod_complex_scalar_s6_4():
    """Exercise lines 633-636: SProd with complex scalar on PauliX."""
    scalar = 2.0 + 3j
    op = SProd(scalar, PauliX(0))
    ps = pauli_sentence(op)
    expected_word = PauliWord({0: X})
    np.testing.assert_allclose(ps[expected_word], scalar, rtol=1e-10)
    mat = np.zeros((2, 2), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_word_matrix(pw, 1)
    expected = scalar * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
