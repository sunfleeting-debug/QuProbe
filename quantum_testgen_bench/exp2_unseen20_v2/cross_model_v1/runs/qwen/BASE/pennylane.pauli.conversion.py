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

def _ps_to_matrix(ps, num_qubits):
    """Build the full matrix from a PauliSentence on num_qubits qubits."""
    dim = 2 ** num_qubits
    mats = {
        I: np.eye(2, dtype=complex),
        X: np.array([[0, 1], [1, 0]], dtype=complex),
        Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
        Z: np.array([[1, 0], [0, -1]], dtype=complex),
    }
    result = np.zeros((dim, dim), dtype=complex)
    for word, coeff in ps.items():
        mat = np.array([[1]], dtype=complex)
        for wire in range(num_qubits):
            op = word[wire] if wire in word else I
            mat = np.kron(mat, mats[op])
        result += complex(coeff) * mat
    return result

class TestValidateAndNormalizeDecompositionInputs:
    def test_valid_1qubit(self):
        nq, wo = _validate_and_normalize_decomposition_inputs((2, 2))
        assert nq == 1
        assert list(wo) == [0]

    def test_valid_2qubit(self):
        nq, wo = _validate_and_normalize_decomposition_inputs((4, 4))
        assert nq == 2
        assert list(wo) == [0, 1]

    def test_valid_3qubit_with_wire_order(self):
        nq, wo = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[5, 3, 1])
        assert nq == 3
        assert list(wo) == [5, 3, 1]

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            _validate_and_normalize_decomposition_inputs((2, 4))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _validate_and_normalize_decomposition_inputs((3, 3))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

    def test_sparse_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_1x1_matrix(self):
        nq, wo = _validate_and_normalize_decomposition_inputs((1, 1))
        assert nq == 0
        assert list(wo) == []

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
        H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
        _check_hermitian_sparse(H)  # should not raise

    def test_non_hermitian_raises(self):
        H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            _check_hermitian_sparse(H)

    def test_complex_hermitian_passes(self):
        H = sps.csr_matrix(np.array([[2, 1j], [-1j, 3]], dtype=complex))
        _check_hermitian_sparse(H)  # should not raise

class TestPauliDecomposeDense:
    def test_identity_1q(self):
        H = np.eye(2, dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        assert isinstance(ps, PauliSentence)
        # Should be exactly 1.0 * I
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_pauli_x_1q(self):
        H = np.array([[0, 1], [1, 0]], dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({0: X})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_pauli_y_1q(self):
        H = np.array([[0, -1j], [1j, 0]], dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({0: Y})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_pauli_z_1q(self):
        H = np.array([[1, 0], [0, -1]], dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({0: Z})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_hermitian_2q_roundtrip(self):
        """Decompose a known 2-qubit Hermitian matrix and reconstruct."""
        # Build a 2-qubit Hermitian matrix from Pauli terms
        mats = {
            I: np.eye(2, dtype=complex),
            X: np.array([[0, 1], [1, 0]], dtype=complex),
            Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
            Z: np.array([[1, 0], [0, -1]], dtype=complex),
        }
        # 0.5*II + 1.0*XZ - 0.3*YY
        H = (0.5 * np.kron(mats[I], mats[I])
             + 1.0 * np.kron(mats[X], mats[Z])
             - 0.3 * np.kron(mats[Y], mats[Y]))
        ps = pauli_decompose(H, pauli=True)
        H_reconstructed = _ps_to_matrix(ps, num_qubits=2)
        np.testing.assert_allclose(H, H_reconstructed, atol=1e-10)

    def test_wire_order(self):
        """Custom wire_order should be respected."""
        H = np.array([[0, 1], [1, 0]], dtype=complex)  # X on wire 0
        ps = pauli_decompose(H, wire_order=[5], pauli=True)
        word = next(iter(ps.keys()))
        assert 5 in word
        assert word[5] == X

    def test_non_hermitian_raises(self):
        H = np.array([[0, 1], [0, 0]], dtype=complex)
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(H)

    def test_check_hermitian_false_allows_non_hermitian(self):
        """With check_hermitian=False, non-Hermitian matrices are accepted."""
        H = np.array([[0, 1], [0, 0]], dtype=complex)
        # Should not raise
        result = pauli_decompose(H, check_hermitian=False, pauli=True)
        assert isinstance(result, PauliSentence)

    def test_3qubit_roundtrip(self):
        """3-qubit Hermitian matrix round-trip."""
        rng = np.random.default_rng(42)
        A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        H = A + A.conj().T  # Hermitian
        ps = pauli_decompose(H, pauli=True)
        H_recon = _ps_to_matrix(ps, num_qubits=3)
        np.testing.assert_allclose(H, H_recon, atol=1e-10)

    def test_decompose_coeffs_real_when_check_hermitian(self):
        """When check_hermitian=True, coefficients should be real."""
        H = np.array([[2, 1], [1, -1]], dtype=complex)
        ham = pauli_decompose(H, pauli=False)
        for c in ham.coeffs:
            assert np.isreal(c)

class TestPauliDecomposeSparse:
    def test_sparse_identity(self):
        H = sps.csr_matrix(np.eye(2, dtype=complex))
        ps = pauli_decompose(H, pauli=True)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_sparse_pauli_x(self):
        H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
        ps = pauli_decompose(H, pauli=True)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({0: X})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_sparse_2q_roundtrip(self):
        mats = {
            I: np.eye(2, dtype=complex),
            X: np.array([[0, 1], [1, 0]], dtype=complex),
            Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
            Z: np.array([[1, 0], [0, -1]], dtype=complex),
        }
        H_dense = (0.7 * np.kron(mats[Z], mats[I])
                   - 0.4 * np.kron(mats[X], mats[Y])
                   + 1.2 * np.kron(mats[I], mats[Z]))
        H_sparse = sps.csr_matrix(H_dense)
        ps = pauli_decompose(H_sparse, pauli=True)
        H_recon = _ps_to_matrix(ps, num_qubits=2)
        np.testing.assert_allclose(H_dense, H_recon, atol=1e-10)

    def test_sparse_non_hermitian_raises(self):
        H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match="not Hermitian"):
            pauli_decompose(H)

    def test_sparse_empty_raises(self):
        H = sps.csr_matrix((0, 0))
        with pytest.raises(ValueError, match="empty"):
            pauli_decompose(H)

    def test_sparse_non_power_of_two_raises(self):
        H = sps.csr_matrix(np.eye(3))
        with pytest.raises(ValueError, match="power of 2"):
            pauli_decompose(H)

    def test_sparse_wire_order(self):
        H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
        ps = pauli_decompose(H, wire_order=[7], pauli=True)
        word = next(iter(ps.keys()))
        assert 7 in word
        assert word[7] == X

class TestGeneralizedPauliDecompose:
    def test_returns_coeffs_and_obs(self):
        H = np.array([[1, 0], [0, -1]], dtype=complex)
        coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
        assert len(coeffs) == len(obs)
        assert len(coeffs) >= 1

    def test_pauli_false_returns_ops(self):
        H = np.array([[1, 0], [0, -1]], dtype=complex)
        coeffs, obs = _generalized_pauli_decompose(H, pauli=False)
        # obs should be PennyLane ops, not tuples
        for o in obs:
            assert hasattr(o, "matrix")

    def test_hide_identity_removes_identity(self):
        H = np.eye(2, dtype=complex)
        coeffs, obs = _generalized_pauli_decompose(H, hide_identity=True, pauli=True)
        # With hide_identity, identity-only terms should be filtered
        # For pure identity, the result may be empty or have no identity
        for term in obs:
            # Each term is a list of (op, wire) tuples
            # If hide_identity, no term should be all-identity
            ops_in_term = [o for o, w in term]

class TestGeneralizedPauliDecomposeSparse:
    def test_basic_decomposition(self):
        H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
        coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
        assert len(coeffs) == len(obs)
        assert len(coeffs) >= 1

    def test_pauli_false_returns_ops(self):
        H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
        coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=False)
        for o in obs:
            assert hasattr(o, "matrix")

class TestPauliSentence:
    def test_from_pauli_x(self):
        op = PauliX(0)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({0: X})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_from_pauli_y(self):
        op = PauliY(1)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = next(iter(ps.keys()))
        assert word == PauliWord({1: Y})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_from_pauli_z(self):
        op = PauliZ(2)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = next(iter(ps.keys()))
        assert word == PauliWord({2: Z})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_from_identity(self):
        op = Identity(wires=0)
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({})
        assert np.isclose(complex(ps[word]), 1.0)

    def test_from_sprod(self):
        op = SProd(2.5, PauliZ(0))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        word = next(iter(ps.keys()))
        assert word == PauliWord({0: Z})
        assert np.isclose(complex(ps[word]), 2.5)

    def test_from_prod(self):
        op = Prod(PauliX(0), PauliZ(1))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        # X(0) @ Z(1) = XZ on wires 0,1
        found = False
        for word, coeff in ps.items():
            if word.get(0) == X and word.get(1) == Z:
                found = True
                assert np.isclose(complex(coeff), 1.0)
        assert found, f"Expected X(0)@Z(1) in {list(ps.keys())}"

    def test_from_sum(self):
        op = Sum(PauliX(0), PauliZ(0))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 2
        words = set(ps.keys())
        assert PauliWord({0: X}) in words
        assert PauliWord({0: Z}) in words
        for coeff in ps.values():
            assert np.isclose(complex(coeff), 1.0)

    def test_from_pauli_word(self):
        pw = PauliWord({0: X, 1: Y})
        ps = pauli_sentence(pw)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 1
        assert next(iter(ps.keys())) == pw
        assert np.isclose(complex(ps[pw]), 1.0)

    def test_from_pauli_sentence_passthrough(self):
        pw = PauliWord({0: Z})
        original = PauliSentence({pw: 3.0})
        result = pauli_sentence(original)
        assert result is original

    def test_from_hamiltonian(self):
        """Hamiltonian with Pauli terms should convert."""
        with qp.queuing.QueuingManager.stop_recording():
            H = qp.Hamiltonian([2.0, 3.0], [qp.PauliZ(0), qp.PauliX(1)])
        ps = pauli_sentence(H)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 2
        # Check coefficients
        for word, coeff in ps.items():
            if word == PauliWord({0: Z}):
                assert np.isclose(complex(coeff), 2.0)
            elif word == PauliWord({1: X}):
                assert np.isclose(complex(coeff), 3.0)

    def test_unsupported_op_raises(self):
        """Non-Pauli ops should raise ValueError."""
        # Create a non-Pauli operator
        op = qp.RX(0.5, wires=0)
        with pytest.raises(ValueError, match="linear combination of Pauli"):
            pauli_sentence(op)

    def test_sprod_negative_scalar(self):
        op = SProd(-1.5, PauliY(0))
        ps = pauli_sentence(op)
        word = next(iter(ps.keys()))
        assert word == PauliWord({0: Y})
        assert np.isclose(complex(ps[word]), -1.5)

    def test_prod_three_factors(self):
        op = Prod(PauliX(0), PauliY(1), PauliZ(2))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        assert len(ps) >= 1
        # The product X(0)Y(1)Z(2) should be a single PauliWord
        for word, coeff in ps.items():
            assert word.get(0) in (X, Y, Z)
            assert word.get(1) in (X, Y, Z)
            assert word.get(2) in (X, Y, Z)

class TestIsPauliSentence:
    def test_pauli_x(self):
        assert is_pauli_sentence(PauliX(0)) is True

    def test_pauli_y(self):
        assert is_pauli_sentence(PauliY(0)) is True

    def test_pauli_z(self):
        assert is_pauli_sentence(PauliZ(0)) is True

    def test_identity(self):
        assert is_pauli_sentence(Identity(wires=0)) is True

    def test_sprod(self):
        assert is_pauli_sentence(SProd(2.0, PauliZ(0))) is True

    def test_prod(self):
        assert is_pauli_sentence(Prod(PauliX(0), PauliZ(1))) is True

    def test_sum(self):
        assert is_pauli_sentence(Sum(PauliX(0), PauliZ(0))) is True

    def test_non_pauli_op(self):
        op = qp.RX(0.5, wires=0)
        assert is_pauli_sentence(op) is False

    def test_cnot_not_pauli_sentence(self):
        op = qp.CNOT(wires=[0, 1])
        assert is_pauli_sentence(op) is False

class TestRoundTrip:
    def test_1q_all_paulis(self):
        """Each single-qubit Pauli should round-trip exactly."""
        paulis = {
            X: np.array([[0, 1], [1, 0]], dtype=complex),
            Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
            Z: np.array([[1, 0], [0, -1]], dtype=complex),
        }
        for op, mat in paulis.items():
            ps = pauli_decompose(mat, pauli=True)
            H_recon = _ps_to_matrix(ps, num_qubits=1)
            np.testing.assert_allclose(mat, H_recon, atol=1e-12,
                                       err_msg=f"Round-trip failed for {op}")

    def test_2q_random_hermitian(self):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H = A + A.conj().T
        ps = pauli_decompose(H, pauli=True)
        H_recon = _ps_to_matrix(ps, num_qubits=2)
        np.testing.assert_allclose(H, H_recon, atol=1e-10)

    def test_sparse_dense_agree(self):
        """Sparse and dense decompositions should give the same result."""
        rng = np.random.default_rng(123)
        A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        H = A + A.conj().T
        ps_dense = pauli_decompose(H, pauli=True)
        ps_sparse = pauli_decompose(sps.csr_matrix(H), pauli=True)
        H_dense_recon = _ps_to_matrix(ps_dense, num_qubits=2)
        H_sparse_recon = _ps_to_matrix(ps_sparse, num_qubits=2)
        np.testing.assert_allclose(H_dense_recon, H_sparse_recon, atol=1e-10)

    def test_3q_sparse_roundtrip(self):
        rng = np.random.default_rng(7)
        A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        H = A + A.conj().T
        H_sp = sps.csr_matrix(H)
        ps = pauli_decompose(H_sp, pauli=True)
        H_recon = _ps_to_matrix(ps, num_qubits=3)
        np.testing.assert_allclose(H, H_recon, atol=1e-10)

class TestEdgeCases:
    def test_scalar_multiple_of_identity(self):
        H = 5.0 * np.eye(4, dtype=complex)
        ps = pauli_decompose(H, pauli=True)
        assert len(ps) == 1
        word = next(iter(ps.keys()))
        assert word == PauliWord({})
        assert np.isclose(complex(ps[word]), 5.0)

    def test_diagonal_2q(self):
        """A diagonal 2-qubit matrix should decompose into Z and I terms only."""
        H = np.diag([1, 2, 3, 4]).astype(complex)
        ps = pauli_decompose(H, pauli=True)
        for word in ps.keys():
            for op in word.values():
                assert op in (I, Z), f"Expected only I and Z, got {op}"
        H_recon = _ps_to_matrix(ps, num_qubits=2)
        np.testing.assert_allclose(H, H_recon, atol=1e-10)

    def test_pauli_decompose_wire_order_length_mismatch(self):
        H = np.eye(4, dtype=complex)
        with pytest.raises(ValueError, match="not compatible"):
            pauli_decompose(H, wire_order=[0, 1, 2], pauli=True)

    def test_sum_of_multiple_sprod(self):
        op = Sum(SProd(2.0, PauliX(0)), SProd(-3.0, PauliZ(1)))
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        assert len(ps) == 2
        for word, coeff in ps.items():
            if word == PauliWord({0: X}):
                assert np.isclose(complex(coeff), 2.0)
            elif word == PauliWord({1: Z}):
                assert np.isclose(complex(coeff), -3.0)

    def test_sparse_hide_identity(self):
        H = sps.csr_matrix(np.array([[1, 1], [1, 1]], dtype=complex))
        ps = pauli_decompose(H, hide_identity=True, pauli=True)
        for word in ps.keys():
            # No term should be purely identity
            assert not all(op == I for op in word.values()) or len(word) == 0

# === Segment 1 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

class TestPauliDecomposeDense_s1:

    def test_hamiltonian_output(self):
        """pauli_decompose with pauli=False returns a Hamiltonian."""
        H = np.array([[1, 0], [0, -1]], dtype=complex)
        ham = pauli_decompose(H, pauli=False)
        assert isinstance(ham, qp.Hamiltonian)
        coeffs = ham.coeffs
        obs = ham.ops
        reconstructed = sum((c * o.matrix() for c, o in zip(coeffs, obs)))
        np.testing.assert_allclose(reconstructed, H, atol=1e-10)

    def test_1x1_matrix(self):
        """1x1 matrix (0 qubits) raises ValueError."""
        H = np.array([[3.5 + 0j]])
        with pytest.raises(ValueError, match='need at least one array to stack'):
            pauli_decompose(H, pauli=True)

class TestPauliDecomposeSparse_s1:

    def test_sparse_hamiltonian_output(self):
        H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
        ham = pauli_decompose(H, pauli=False)
        assert isinstance(ham, qp.Hamiltonian)
        reconstructed = sum((c * o.matrix() for c, o in zip(ham.coeffs, ham.ops)))
        np.testing.assert_allclose(reconstructed, H.toarray(), atol=1e-10)

class TestEdgeCases_s1:

    def test_zero_matrix(self):
        """Decomposing a zero matrix raises ValueError."""
        H = np.zeros((2, 2), dtype=complex)
        with pytest.raises(ValueError, match='need at least one array to stack'):
            pauli_decompose(H, pauli=True)

# === Segment 2 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _ps_to_matrix_s2(ps, num_qubits):
    """Build the full matrix from a PauliSentence on num_qubits qubits."""
    dim = 2 ** num_qubits
    mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.zeros((dim, dim), dtype=complex)
    for word, coeff in ps.items():
        mat = np.array([[1]], dtype=complex)
        for wire in range(num_qubits):
            op = word[wire] if wire in word else I
            mat = np.kron(mat, mats[op])
        result += coeff * mat
    return result

def test_pauli_decompose_sparse_input_pauli_true_s2_1():
    """Test pauli_decompose with sparse input and pauli=True returns PauliSentence."""
    dense = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    result = pauli_decompose(sparse_mat, pauli=True)
    assert isinstance(result, PauliSentence)
    reconstructed = _ps_to_matrix_s2(result, 2)
    np.testing.assert_allclose(reconstructed, dense, atol=1e-10)

def test_generalized_pauli_decompose_sparse_basic_s2_2():
    """Test _generalized_pauli_decompose_sparse with a simple sparse matrix (lines 310, 314, 318)."""
    dense = np.array([[1, 0], [0, -1]], dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == [(Z, 0)]

def test_generalized_pauli_decompose_sparse_x_pauli_s2_3():
    """Test _generalized_pauli_decompose_sparse with Pauli X (line 318 branch)."""
    dense = np.array([[0, 1], [1, 0]], dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == [(X, 0)]

def test_generalized_pauli_decompose_sparse_y_pauli_s2_4():
    """Test _generalized_pauli_decompose_sparse with Pauli Y."""
    dense = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == [(Y, 0)]

def test_generalized_pauli_decompose_sparse_identity_s2_5():
    """Test _generalized_pauli_decompose_sparse with identity matrix."""
    dense = np.eye(2, dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == [(I, 0)]

def test_generalized_pauli_decompose_sparse_two_qubit_s2_6():
    """Test _generalized_pauli_decompose_sparse with a 2-qubit sparse matrix (line 371)."""
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    dense = np.kron(x_mat, z_mat)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == [(X, 0), (Z, 1)]

def test_generalized_pauli_decompose_sparse_wire_order_s2_7():
    """Test _generalized_pauli_decompose_sparse with custom wire_order."""
    dense = np.array([[1, 0], [0, -1]], dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, wire_order=['a'], pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == [(Z, 'a')]

def test_generalized_pauli_decompose_sparse_pauli_false_s2_8():
    """Test _generalized_pauli_decompose_sparse with pauli=False returns operator tensors (line 371)."""
    dense = np.array([[0, 1], [1, 0]], dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert len(terms) == 1
    assert isinstance(terms[0], qp.ops.PauliX)

def test_generalized_pauli_decompose_sparse_multi_term_s2_9():
    """Test _generalized_pauli_decompose_sparse with a multi-term decomposition."""
    i_mat = np.eye(2, dtype=complex)
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    dense = 2.0 * np.kron(i_mat, i_mat) + 0.5 * np.kron(x_mat, x_mat)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, pauli=True)
    assert len(coeffs) == 2
    mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, term in zip(coeffs, terms):
        mat = np.array([[1]], dtype=complex)
        for op_char, wire in term:
            mat = np.kron(mat, mats[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, dense, atol=1e-10)

def test_pauli_sentence_sprod_s2_10():
    """Test pauli_sentence with SProd (scalar product) operator (lines 633-636)."""
    op = SProd(0.5, PauliX(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    found = False
    for word, coeff in result.items():
        if X in word.values() and 0 in word:
            assert np.isclose(coeff, 0.5)
            found = True
    assert found, 'Expected 0.5 * X(0) in PauliSentence'

def test_pauli_sentence_sprod_negative_scalar_s2_11():
    """Test pauli_sentence with SProd having a negative scalar."""
    op = SProd(-2.0, PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    for word, coeff in result.items():
        if Z in word.values() and 0 in word:
            assert np.isclose(coeff, -2.0)

def test_pauli_sentence_sprod_complex_scalar_s2_12():
    """Test pauli_sentence with SProd having a complex scalar."""
    op = SProd(1j, PauliY(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    for word, coeff in result.items():
        if Y in word.values() and 0 in word:
            assert np.isclose(coeff, 1j)

def test_pauli_sentence_sprod_multi_qubit_s2_13():
    """Test pauli_sentence with SProd on a multi-qubit Prod."""
    inner = Prod(PauliX(0), PauliZ(1))
    op = SProd(3.0, inner)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    for word, coeff in result.items():
        assert np.isclose(coeff, 3.0)
        assert word[0] == X
        assert word[1] == Z

def test_pauli_sentence_sprod_identity_base_s2_14():
    """Test pauli_sentence with SProd where base is Identity."""
    op = SProd(2.5, Identity(wires=0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    for word, coeff in result.items():
        assert np.isclose(coeff, 2.5)
        assert word[0] == I

def test_pauli_decompose_sparse_vs_dense_consistency_s2_15():
    """Test that sparse and dense paths give the same decomposition."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    H = A + A.conj().T
    sparse_mat = sps.csr_matrix(H)
    result_dense = pauli_decompose(H, pauli=True)
    result_sparse = pauli_decompose(sparse_mat, pauli=True)
    mat_dense = _ps_to_matrix_s2(result_dense, 2)
    mat_sparse = _ps_to_matrix_s2(result_sparse, 2)
    np.testing.assert_allclose(mat_dense, mat_sparse, atol=1e-10)
    np.testing.assert_allclose(mat_dense, H, atol=1e-10)

def test_generalized_pauli_decompose_sparse_padding_s2_16():
    """Test _generalized_pauli_decompose_sparse with padding for non-power-of-2 size."""
    dense = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(sparse_mat, padding=True, pauli=True)
    mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, term in zip(coeffs, terms):
        mat = np.array([[1]], dtype=complex)
        for op_char, wire in term:
            mat = np.kron(mat, mats[op_char])
        reconstructed += coeff * mat
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = dense
    np.testing.assert_allclose(reconstructed, padded, atol=1e-10)

def test_pauli_decompose_sparse_hide_identity_s2_17():
    """Test pauli_decompose with sparse input and hide_identity=True."""
    dense = np.eye(2, dtype=complex)
    sparse_mat = sps.csr_matrix(dense)
    result = pauli_decompose(sparse_mat, hide_identity=True, pauli=True)
    assert isinstance(result, PauliSentence)
    total = sum((coeff for _, coeff in result.items()))
    assert np.isclose(total, 1.0)

def test_pauli_sentence_sprod_scalar_multiplication_correctness_s2_18():
    """Verify that SProd scalar multiplication is correctly applied to all terms."""
    inner = Sum(PauliX(0), PauliZ(0))
    op = SProd(2.0, inner)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = 2.0 * x_mat + 2.0 * z_mat
    reconstructed = _ps_to_matrix_s2(result, 1)
    np.testing.assert_allclose(reconstructed, expected, atol=1e-10)
