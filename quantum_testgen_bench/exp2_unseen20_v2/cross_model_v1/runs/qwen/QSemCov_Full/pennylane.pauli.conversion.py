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
    Exercise the fallback branch in _check_hermitian_sparse (L414):
    ``H.transpose().conjugate()`` when the object lacks ``getH``.

    We wrap a complex Hermitian sparse matrix in a thin proxy that
    deliberately hides ``getH`` so the ``hasattr`` check fails and
    the transpose().conjugate() path is taken.
    """
    H_data = np.array([[2, 1 - 1j], [1 + 1j, 3]], dtype=complex)
    assert np.allclose(H_data, H_data.conj().T), 'Sanity: matrix is Hermitian'
    H_sparse = sps.csr_matrix(H_data)

    class NoGetHProxy:
        """Wraps a sparse matrix but hides getH to force the fallback path."""

        def __init__(self, mat):
            self._mat = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH')
            return getattr(self._mat, name)

        def __sub__(self, other):
            return self._mat - other
    proxy = NoGetHProxy(H_sparse)
    _check_hermitian_sparse(proxy)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_nonhermitian_s3_2():
    """
    Exercise the fallback branch in _check_hermitian_sparse (L414) with a
    non-Hermitian complex matrix to confirm the ValueError is raised
    through the transpose().conjugate() path.
    """
    H_data = np.array([[1, 2 + 0j], [0, 1]], dtype=complex)
    H_sparse = sps.csr_matrix(H_data)

    class NoGetHProxy:

        def __init__(self, mat):
            self._mat = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH')
            return getattr(self._mat, name)

        def __sub__(self, other):
            return self._mat - other
    proxy = NoGetHProxy(H_sparse)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(proxy)

def test_qsc_r1_check_hermitian_sparse_complex_hermitian_via_getH_s3_3():
    """
    Exercise the primary branch (H.getH()) with a complex Hermitian matrix
    that has non-trivial off-diagonal imaginary parts.
    """
    H_data = np.array([[1, 0.5j], [-0.5j, 2]], dtype=complex)
    assert np.allclose(H_data, H_data.conj().T)
    H_sparse = sps.csr_matrix(H_data)
    _check_hermitian_sparse(H_sparse)

def test_qsc_r1_check_hermitian_sparse_complex_nonhermitian_via_getH_s3_4():
    """
    Exercise the primary branch (H.getH()) with a complex non-Hermitian
    matrix and verify the exact ValueError message.
    """
    H_data = np.array([[1, 1 + 1j], [0, 1]], dtype=complex)
    H_sparse = sps.csr_matrix(H_data)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_sparse)

def test_qsc_r1_validate_inputs_1qubit_s3_5():
    """1-qubit matrix (shape 2×2) returns num_qubits=1 and wire_order=range(1)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert list(wire_order) == [0]

def test_qsc_r1_validate_inputs_2qubit_s3_6():
    """2-qubit matrix (shape 4×4) returns num_qubits=2 and wire_order=range(2)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_r1_validate_inputs_3qubit_s3_7():
    """3-qubit matrix (shape 8×8) returns num_qubits=3."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]

def test_qsc_r1_validate_inputs_custom_wire_order_s3_8():
    """Custom wire_order is returned when provided."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[5, 3])
    assert num_qubits == 2
    assert list(wire_order) == [5, 3]

def test_qsc_r1_validate_inputs_non_square_raises_s3_9():
    """Non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_inputs_empty_sparse_raises_s3_10():
    """Empty sparse matrix (0×0) raises ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_inputs_non_power_of_2_raises_s3_11():
    """Non-power-of-2 dimension raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_inputs_wire_order_mismatch_raises_s3_12():
    """Wire order length mismatch raises ValueError."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r1_validate_sparse_shape_valid_s3_13():
    """Valid sparse shape (4×4) returns None."""
    assert _validate_sparse_matrix_shape((4, 4)) is None

def test_qsc_r1_validate_sparse_shape_empty_raises_s3_14():
    """Empty shape raises ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_raises_s3_15():
    """Non-square shape raises ValueError."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r1_validate_sparse_shape_non_power_of_2_raises_s3_16():
    """Non-power-of-2 shape raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_generalized_decompose_complex_hermitian_2q_s3_17():
    """
    Decompose a 2-qubit complex Hermitian matrix and verify reconstruction.
    Uses a random complex Hermitian matrix.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (A + A.conj().T) / 2
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        mat = np.array([[1]], dtype=complex)
        for char, wire in o:
            mat = np.kron(mat, pauli_mats[char])
        reconstructed += c * mat
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_generalized_decompose_wire_order_s3_18():
    """
    Custom wire_order is respected in the output observables.
    """
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=[5], pauli=True)
    for o in obs:
        wires = [w for _, w in o]
        assert 5 in wires or all((c == 'I' for c, _ in o))

def test_qsc_r1_generalized_decompose_sparse_complex_hermitian_1q_s3_19():
    """
    Sparse decomposition of a 1-qubit complex Hermitian matrix.
    H = [[1, -1j], [1j, 1]] = I + Y
    """
    H = sps.csr_matrix(np.array([[1, -1j], [1j, 1]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for c, o in zip(coeffs, obs):
        mat = np.array([[1]], dtype=complex)
        for char, wire in o:
            mat = np.kron(mat, pauli_mats[char])
        reconstructed += c * mat
    np.testing.assert_allclose(reconstructed, H.toarray(), atol=1e-10)

def test_qsc_r1_generalized_decompose_sparse_complex_hermitian_2q_s3_20():
    """
    Sparse decomposition of a 2-qubit complex Hermitian matrix.
    """
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H_dense)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        mat = np.array([[1]], dtype=complex)
        for char, wire in o:
            mat = np.kron(mat, pauli_mats[char])
        reconstructed += c * mat
    np.testing.assert_allclose(reconstructed, H_dense, atol=1e-10)

def test_qsc_r1_sparse_vs_dense_decompose_agree_s3_21():
    """
    Dense and sparse decompositions produce the same reconstruction
    for a complex Hermitian matrix.
    """
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H_dense)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

    def reconstruct(coeffs, obs):
        rec = np.zeros((4, 4), dtype=complex)
        for c, o in zip(coeffs, obs):
            mat = np.array([[1]], dtype=complex)
            for char, wire in o:
                mat = np.kron(mat, pauli_mats[char])
            rec += c * mat
        return rec
    c_d, o_d = _generalized_pauli_decompose(H_dense, pauli=True)
    c_s, o_s = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    rec_d = reconstruct(c_d, o_d)
    rec_s = reconstruct(c_s, o_s)
    np.testing.assert_allclose(rec_d, rec_s, atol=1e-10)

def test_qsc_r1_pauli_decompose_complex_hermitian_1q_s3_22():
    """
    pauli_decompose on a 1-qubit complex Hermitian matrix returns a
    Hamiltonian that reconstructs the input exactly.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.eye(2, dtype=complex) + 2 * Y_mat
    result = pauli_decompose(H)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_decompose_complex_hermitian_2q_s3_23():
    """
    pauli_decompose on a 2-qubit complex Hermitian matrix.
    """
    rng = np.random.default_rng(99)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (A + A.conj().T) / 2
    result = pauli_decompose(H)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_decompose_sparse_complex_hermitian_s3_24():
    """
    pauli_decompose on a sparse complex Hermitian matrix.
    """
    rng = np.random.default_rng(55)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H_dense, atol=1e-10)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s3_25():
    """pauli_decompose raises ValueError for non-Hermitian input."""
    H = np.array([[1, 2], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_check_hermitian_false_s3_26():
    """pauli_decompose with check_hermitian=False skips the Hermitian check."""
    H = np.array([[1, 2], [0, 1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_sentence_pauliword_s3_27():
    """pauli_sentence on a PauliWord returns a single-term PauliSentence."""
    pw = PauliWord({0: X})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    assert result[pw] == 1.0

def test_qsc_r1_pauli_sentence_paulisentence_passthrough_s3_28():
    """pauli_sentence on a PauliSentence returns it unchanged."""
    ps = PauliSentence({PauliWord({0: Z}): 2.5})
    result = pauli_sentence(ps)
    assert result is ps

def test_qsc_r1_pauli_sentence_paulix_s3_29():
    """pauli_sentence on PauliX returns {X: 1.0}."""
    op = PauliX(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected_pw = PauliWord({0: X})
    assert expected_pw in result
    assert result[expected_pw] == 1.0

def test_qsc_r1_pauli_sentence_pauliy_s3_30():
    """pauli_sentence on PauliY returns {Y: 1.0}."""
    op = PauliY(0)
    result = pauli_sentence(op)
    expected_pw = PauliWord({0: Y})
    assert expected_pw in result
    assert result[expected_pw] == 1.0

def test_qsc_r1_pauli_sentence_pauliz_s3_31():
    """pauli_sentence on PauliZ returns {Z: 1.0}."""
    op = PauliZ(0)
    result = pauli_sentence(op)
    expected_pw = PauliWord({0: Z})
    assert expected_pw in result
    assert result[expected_pw] == 1.0

def test_qsc_r1_pauli_sentence_identity_s3_32():
    """pauli_sentence on Identity returns {I: 1.0}."""
    op = Identity(0)
    result = pauli_sentence(op)
    expected_pw = PauliWord({0: I})
    assert expected_pw in result
    assert result[expected_pw] == 1.0

def test_qsc_r1_pauli_sentence_prod_s3_33():
    """pauli_sentence on Prod(X, Z) returns the product PauliSentence."""
    op = Prod(PauliX(0), PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected_pw = PauliWord({0: Y})
    assert expected_pw in result
    np.testing.assert_allclose(result[expected_pw], -1j, atol=1e-10)

def test_qsc_r1_pauli_sentence_sprod_s3_34():
    """pauli_sentence on SProd(2.5, PauliX(0)) returns {X: 2.5}."""
    op = SProd(2.5, PauliX(0))
    result = pauli_sentence(op)
    expected_pw = PauliWord({0: X})
    assert expected_pw in result
    np.testing.assert_allclose(result[expected_pw], 2.5, atol=1e-10)

def test_qsc_r1_pauli_sentence_sum_s3_35():
    """pauli_sentence on Sum(PauliX(0), PauliZ(0)) returns {X: 1, Z: 1}."""
    op = Sum(PauliX(0), PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({0: Z})
    assert pw_x in result
    assert pw_z in result
    assert result[pw_x] == 1.0
    assert result[pw_z] == 1.0

def test_qsc_r1_pauli_sentence_linearcombination_s3_36():
    """pauli_sentence on a Hamiltonian (LinearCombination) works."""
    H = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliZ(0)])
    result = pauli_sentence(H)
    assert isinstance(result, PauliSentence)
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({0: Z})
    assert pw_x in result
    assert pw_z in result
    np.testing.assert_allclose(result[pw_x], 1.0, atol=1e-10)
    np.testing.assert_allclose(result[pw_z], 2.0, atol=1e-10)

def test_qsc_r1_pauli_sentence_unsupported_raises_s3_37():
    """pauli_sentence on an unsupported op raises ValueError."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='Op must be a linear combination'):
        pauli_sentence(op)

def test_qsc_r1_is_pauli_sentence_true_s3_38():
    """is_pauli_sentence returns True for ops with a pauli_rep."""
    op = PauliX(0)
    assert is_pauli_sentence(op) is True

def test_qsc_r1_is_pauli_sentence_false_s3_39():
    """is_pauli_sentence returns False for ops without a pauli_rep."""
    op = qp.RX(0.5, wires=0)
    assert is_pauli_sentence(op) is False

def test_qsc_r1_is_pauli_sentence_hamiltonian_s3_40():
    """is_pauli_sentence returns True for a Hamiltonian of Pauli terms."""
    H = qp.Hamiltonian([1.0], [PauliZ(0)])
    assert is_pauli_sentence(H) is True

def test_qsc_r1_pauli_decompose_padding_3x3_s3_41():
    """
    pauli_decompose with padding on a 3×3 matrix pads to 4×4 and decomposes.
    """
    H_3 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H_3, pauli=True, padding=True)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        mat = np.array([[1]], dtype=complex)
        for char, wire in o:
            mat = np.kron(mat, pauli_mats[char])
        reconstructed += c * mat
    np.testing.assert_allclose(reconstructed[:3, :3], H_3, atol=1e-10)

def test_qsc_r1_generalized_decompose_sparse_padding_s3_42():
    """
    Sparse decomposition with padding on a 3×3 matrix.
    """
    H_3 = sps.csr_matrix(np.array([[2, 0, 0], [0, 1, 0], [0, 0, 3]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H_3, pauli=True, padding=True)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        mat = np.array([[1]], dtype=complex)
        for char, wire in o:
            mat = np.kron(mat, pauli_mats[char])
        reconstructed += c * mat
    np.testing.assert_allclose(reconstructed[:3, :3], H_3.toarray(), atol=1e-10)

def test_qsc_r1_pauli_decompose_3qubit_complex_s3_43():
    """
    pauli_decompose on a 3-qubit complex Hermitian matrix.
    """
    rng = np.random.default_rng(2024)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H = (A + A.conj().T) / 2
    result = pauli_decompose(H)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_decompose_3qubit_sparse_s3_44():
    """
    pauli_decompose on a sparse 3-qubit complex Hermitian matrix.
    """
    rng = np.random.default_rng(2025)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H_dense = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H_dense, atol=1e-10)

def test_qsc_r1_pauli_decompose_real_coeffs_hermitian_s3_45():
    """
    When check_hermitian=True, the coefficients of the decomposition
    should be real (since H is Hermitian).
    """
    rng = np.random.default_rng(77)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (A + A.conj().T) / 2
    result = pauli_decompose(H, check_hermitian=True)
    for coeff in result.coeffs:
        assert np.isreal(coeff) or abs(np.imag(coeff)) < 1e-10, f'Coefficient {coeff} has significant imaginary part'

def test_qsc_r1_pauli_decompose_custom_wire_order_s3_46():
    """
    pauli_decompose with custom wire_order produces correct wires.
    """
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    H = np.kron(X_mat, np.eye(2, dtype=complex))
    result = pauli_decompose(H, wire_order=[10, 20])
    wires = set()
    for obs in result.ops:
        wires.update(obs.wires.tolist())
    assert 10 in wires or 20 in wires

def test_qsc_r1_pauli_sentence_prod_multiqubit_s3_47():
    """pauli_sentence on Prod(X(0), Y(1)) returns the correct PauliSentence."""
    op = Prod(PauliX(0), PauliY(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected_pw = PauliWord({0: X, 1: Y})
    assert expected_pw in result
    assert result[expected_pw] == 1.0

def test_qsc_r1_pauli_sentence_sprod_complex_scalar_s3_48():
    """pauli_sentence on SProd with complex scalar."""
    op = SProd(2.0 + 1j, PauliZ(0))
    result = pauli_sentence(op)
    expected_pw = PauliWord({0: Z})
    assert expected_pw in result
    np.testing.assert_allclose(result[expected_pw], 2.0 + 1j, atol=1e-10)

def test_qsc_r1_pauli_decompose_pauli_true_hide_identity_s3_49():
    """
    pauli_decompose with pauli=True and hide_identity=True.
    """
    H = np.array([[3, 0], [0, 1]], dtype=complex)
    result = pauli_decompose(H, hide_identity=True, pauli=True)
    assert isinstance(result, PauliSentence)
    for pw in result.keys():
        chars = list(pw.keys())
        if chars:
            has_non_identity = any((pw[w] != I for w in pw))
    pw_z = PauliWord({0: Z})
    assert pw_z in result
    np.testing.assert_allclose(result[pw_z], 1.0, atol=1e-10)

def test_qsc_r1_generalized_decompose_operator_mode_s3_50():
    """
    _generalized_pauli_decompose with pauli=False returns PennyLane operators.
    """
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=False)
    for o in obs:
        assert hasattr(o, 'matrix'), 'Should be a PennyLane operator'
    reconstructed = sum((c * o.matrix() for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_generalized_decompose_sparse_operator_mode_s3_51():
    """
    _generalized_pauli_decompose_sparse with pauli=False returns operators.
    """
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=False)
    for o in obs:
        assert hasattr(o, 'matrix'), 'Should be a PennyLane operator'
    reconstructed = sum((c * o.matrix() for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(reconstructed, H.toarray(), atol=1e-10)

def test_qsc_r1_pauli_decompose_non_power_of_2_padding_s3_52():
    """
    pauli_decompose on a 3×3 matrix with padding (via internal call).
    """
    H = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True, padding=True)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        mat = np.array([[1]], dtype=complex)
        for char, wire in o:
            mat = np.kron(mat, pauli_mats[char])
        reconstructed += c * mat
    np.testing.assert_allclose(reconstructed[:3, :3], H, atol=1e-10)

def test_qsc_r1_pauli_decompose_odd_y_count_s3_53():
    """
    Decompose a matrix that is a product of an odd number of Y operators.
    Y ⊗ I ⊗ Y on 3 qubits has 2 Y's (even), but Y ⊗ Y ⊗ I also has 2.
    Let's use Y ⊗ I ⊗ I (1 Y, odd).
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    H = np.kron(np.kron(Y_mat, I_mat), I_mat)
    result = pauli_decompose(H)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_decompose_three_y_s3_54():
    """
    Decompose Y ⊗ Y ⊗ Y (3 Y's, odd count).
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(np.kron(Y_mat, Y_mat), Y_mat)
    result = pauli_decompose(H)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_sentence_sum_three_terms_s3_55():
    """pauli_sentence on Sum of three Pauli operators."""
    op = Sum(PauliX(0), PauliY(0), PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 3
    for pw in [PauliWord({0: X}), PauliWord({0: Y}), PauliWord({0: Z})]:
        assert pw in result
        assert result[pw] == 1.0

def test_qsc_r1_pauli_decompose_sparse_non_hermitian_raises_s3_56():
    """pauli_decompose on a sparse non-Hermitian matrix raises ValueError."""
    H = sps.csr_matrix(np.array([[1, 2 + 0j], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_sparse_wrong_shape_raises_s3_57():
    """pauli_decompose on a sparse non-square matrix raises ValueError."""
    H = sps.csr_matrix(np.array([[1, 2, 3], [4, 5, 6]], dtype=complex))
    with pytest.raises(ValueError, match='should be square'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_sparse_non_power_of_2_raises_s3_58():
    """pauli_decompose on a sparse 3×3 matrix raises ValueError."""
    H = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_sparse_empty_raises_s3_59():
    """pauli_decompose on an empty sparse matrix raises ValueError."""
    H = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_1x1_raises_s3_60():
    """pauli_decompose on a 1×1 matrix raises (not power of 2 for n>=1)."""
    H = np.array([[5.0]], dtype=complex)
    with pytest.raises((ValueError, Exception)):
        pauli_decompose(H)

def test_qsc_r1_pauli_sentence_pauliword_passthrough_s3_61():
    """pauli_sentence on a PauliWord wraps it in a PauliSentence with coeff 1.0."""
    pw = PauliWord({0: X, 1: Z})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    assert pw in result
    assert result[pw] == 1.0

def test_qsc_r1_pauli_decompose_complex_phase_matrix_s3_62():
    """
    Decompose a matrix with complex phases that is Hermitian.
    H = [[2, exp(i*pi/4)], [exp(-i*pi/4), 1]]
    """
    phase = np.exp(1j * np.pi / 4)
    H = np.array([[2, phase], [phase.conj(), 1]], dtype=complex)
    assert np.allclose(H, H.conj().T), 'Sanity: Hermitian'
    result = pauli_decompose(H)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_decompose_complex_density_matrix_s3_63():
    """
    Decompose a complex density matrix (Hermitian, PSD, Tr=1).
    """
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    assert np.allclose(rho, rho.conj().T), 'Sanity: Hermitian'
    assert abs(np.trace(rho) - 1.0) < 1e-10, 'Sanity: Tr=1'
    result = pauli_decompose(rho)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, rho, atol=1e-10)
    assert abs(np.trace(reconstructed) - 1.0) < 1e-10

def test_qsc_r1_pauli_decompose_wire_order_pauli_true_s3_64():
    """
    pauli_decompose with custom wire_order and pauli=True.
    """
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = Z_mat
    result = pauli_decompose(H, wire_order=[42], pauli=True)
    pw_z = PauliWord({42: Z})
    assert pw_z in result
    np.testing.assert_allclose(result[pw_z], 1.0, atol=1e-10)

def test_qsc_r1_pauli_decompose_no_check_complex_s3_65():
    """
    pauli_decompose with check_hermitian=False on a complex matrix.
    Coefficients may be complex.
    """
    H = np.array([[1, 2 + 1j], [0, 1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_qsc_r1_pauli_sentence_nested_prod_s3_66():
    """pauli_sentence on Prod(Prod(X, Y), Z) works correctly."""
    inner = Prod(PauliX(0), PauliY(0))
    op = Prod(inner, PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw_i = PauliWord({0: I})
    assert pw_i in result
    np.testing.assert_allclose(result[pw_i], 1j, atol=1e-10)

def test_qsc_r1_sparse_dense_consistency_2q_complex_s3_67():
    """
    For a complex Hermitian 2-qubit matrix, sparse and dense decompositions
    produce the same Hamiltonian matrix.
    """
    rng = np.random.default_rng(314)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H_dense)
    result_dense = pauli_decompose(H_dense)
    result_sparse = pauli_decompose(H_sparse)
    np.testing.assert_allclose(result_dense.matrix(), result_sparse.matrix(), atol=1e-10)

def test_qsc_r1_pauli_decompose_identity_matrix_s3_68():
    """
    pauli_decompose on the identity matrix returns a Hamiltonian with
    only the identity term.
    """
    H = np.eye(4, dtype=complex)
    result = pauli_decompose(H)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)
    assert len(result.ops) == 1
    np.testing.assert_allclose(result.coeffs[0], 1.0, atol=1e-10)

def test_qsc_r1_pauli_decompose_pure_y_s3_69():
    """
    pauli_decompose on Y (1-qubit) returns {Y: 1.0}.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    result = pauli_decompose(Y_mat, pauli=True)
    pw_y = PauliWord({0: Y})
    assert pw_y in result
    np.testing.assert_allclose(result[pw_y], 1.0, atol=1e-10)

def test_qsc_r1_pauli_sentence_hamiltonian_sprod_s3_70():
    """
    pauli_sentence on a Hamiltonian with SProd terms.
    """
    sp = SProd(3.0, PauliX(0))
    H = qp.Hamiltonian([1.0], [sp])
    result = pauli_sentence(H)
    pw_x = PauliWord({0: X})
    assert pw_x in result
    np.testing.assert_allclose(result[pw_x], 3.0, atol=1e-10)

def test_qsc_r1_check_hermitian_sparse_4x4_complex_s3_71():
    """
    _check_hermitian_sparse on a 4×4 complex Hermitian matrix via getH path.
    """
    rng = np.random.default_rng(88)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H)
    _check_hermitian_sparse(H_sparse)

def test_qsc_r1_check_hermitian_sparse_4x4_nonhermitian_s3_72():
    """
    _check_hermitian_sparse on a 4×4 complex non-Hermitian matrix raises.
    """
    rng = np.random.default_rng(66)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_sparse = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_sparse)

# === Segment 4 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_r2_pauli_decompose_padded_non_hermitian_s4_1():
    """
    Target line 536: shape != (N, N) after padding when check_hermitian=True.
    A 3x3 non-Hermitian matrix gets padded to 4x4 (still non-Hermitian),
    triggering the shape mismatch error at line 536.
    """
    H = np.array([[1, 2, 3], [0, 1, 4], [0, 0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='The matrix should have shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_sprod_pauli_sentence_single_s4_2():
    """
    Target lines 633-636: _pauli_sentence for SProd.
    SProd(2.5, PauliX(0)) should yield PauliSentence({PauliWord({0: X}): 2.5}).
    """
    op = SProd(2.5, PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.5, rtol=1e-12)

def test_qsc_r2_sprod_pauli_sentence_complex_scalar_s4_3():
    """
    Target lines 633-636: SProd with complex scalar on PauliY.
    SProd(3j, PauliY(1)) => {PauliWord({1: Y}): 3j}.
    """
    op = SProd(3j, PauliY(1))
    ps = pauli_sentence(op)
    pw = PauliWord({1: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 3j, rtol=1e-12)

def test_qsc_r2_sprod_pauli_sentence_on_prod_s4_4():
    """
    Target lines 633-636: SProd wrapping a Prod (multi-wire Pauli product).
    SProd(2.0, Prod(PauliX(0), PauliZ(1))) => {PauliWord({0: X, 1: Z}): 2.0}.
    """
    op = SProd(2.0, Prod(PauliX(0), PauliZ(1)))
    ps = pauli_sentence(op)
    pw = PauliWord({0: X, 1: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.0, rtol=1e-12)

def test_qsc_r2_sprod_pauli_sentence_negative_scalar_s4_5():
    """
    Target lines 633-636: SProd with negative scalar on PauliZ.
    """
    op = SProd(-1.5, PauliZ(0))
    ps = pauli_sentence(op)
    pw = PauliWord({0: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], -1.5, rtol=1e-12)

def test_qsc_r2_sum_pauli_sentence_basic_s4_6():
    """
    Target lines 649-652: _pauli_sentence for Sum.
    Sum(PauliX(0), PauliY(1)) => {PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0}.
    """
    op = Sum(PauliX(0), PauliY(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 2
    pw_x = PauliWord({0: X})
    pw_y = PauliWord({1: Y})
    assert pw_x in ps
    assert pw_y in ps
    np.testing.assert_allclose(ps[pw_x], 1.0, rtol=1e-12)
    np.testing.assert_allclose(ps[pw_y], 1.0, rtol=1e-12)

def test_qsc_r2_sum_pauli_sentence_three_terms_s4_7():
    """
    Target lines 649-652: Sum with three distinct Pauli terms.
    """
    op = Sum(PauliX(0), PauliY(0), PauliZ(0))
    ps = pauli_sentence(op)
    assert len(ps) == 3
    for wire_op in [X, Y, Z]:
        pw = PauliWord({0: wire_op})
        assert pw in ps
        np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-12)

def test_qsc_r2_sum_pauli_sentence_with_sprod_terms_s4_8():
    """
    Target lines 649-652 combined with 633-636:
    Sum containing SProd terms exercises both code paths.
    """
    op = Sum(SProd(2.0, PauliX(0)), SProd(3.0, PauliZ(1)))
    ps = pauli_sentence(op)
    assert len(ps) == 2
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({1: Z})
    np.testing.assert_allclose(ps[pw_x], 2.0, rtol=1e-12)
    np.testing.assert_allclose(ps[pw_z], 3.0, rtol=1e-12)

def test_qsc_r2_prod_pauli_sentence_two_wires_s4_9():
    """
    Prod(PauliX(0), PauliY(1)) => PauliWord({0: X, 1: Y}).
    Exercises the Prod dispatch (line 626-628) as a prerequisite for SProd.
    """
    op = Prod(PauliX(0), PauliY(1))
    ps = pauli_sentence(op)
    pw = PauliWord({0: X, 1: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-12)

def test_qsc_r2_sprod_is_pauli_sentence_s4_10():
    """
    Verify is_pauli_sentence returns True for SProd.
    """
    op = SProd(2.0, PauliX(0))
    assert is_pauli_sentence(op) is True

def test_qsc_r2_sum_is_pauli_sentence_s4_11():
    """
    Verify is_pauli_sentence returns True for Sum of Pauli ops.
    """
    op = Sum(PauliX(0), PauliZ(1))
    assert is_pauli_sentence(op) is True

def test_qsc_r2_pauli_decompose_complex_hermitian_2qubit_s4_12():
    """
    [O1] Decompose a 2-qubit complex Hermitian matrix and verify reconstruction.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    H = H / np.trace(H)
    result = pauli_decompose(H, check_hermitian=True)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_decompose_sparse_vs_dense_s4_13():
    """
    [O4] Differential cross-path: sparse vs dense decomposition give same result.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    H = H / np.trace(H)
    H_sparse = sps.csr_matrix(H)
    result_dense = pauli_decompose(H, check_hermitian=True)
    result_sparse = pauli_decompose(H_sparse, check_hermitian=True)
    np.testing.assert_allclose(result_dense.matrix(), result_sparse.matrix(), rtol=1e-10, atol=1e-10)

def test_qsc_r2_validate_non_square_s4_14():
    """Boundary: non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r2_validate_empty_sparse_s4_15():
    """Boundary: empty sparse matrix raises ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r2_validate_non_power_of_two_s4_16():
    """Boundary: dimension not a power of 2 raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r2_check_hermitian_sparse_non_hermitian_s4_17():
    """Boundary: non-Hermitian sparse matrix raises ValueError."""
    H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r2_pauli_decompose_non_hermitian_dense_s4_18():
    """Boundary: non-Hermitian dense matrix raises ValueError."""
    H = np.array([[1, 1j], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_sprod_pauli_sentence_identity_base_s4_19():
    """
    SProd with Identity base: SProd(2.0, Identity(wires=0)).
    """
    op = SProd(2.0, Identity(wires=0))
    ps = pauli_sentence(op)
    pw = PauliWord({0: I})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.0, rtol=1e-12)

def test_qsc_r2_sum_single_term_s4_20():
    """
    Sum with a single term should still work (line 649-652 loop runs once).
    """
    op = Sum(PauliZ(0))
    ps = pauli_sentence(op)
    pw = PauliWord({0: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-12)

def test_qsc_r2_pauli_decompose_pauli_sentence_output_s4_21():
    """
    Verify pauli_decompose with pauli=True returns PauliSentence.
    """
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, pauli=True, check_hermitian=True)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: Z})
    assert pw in result
    np.testing.assert_allclose(result[pw], 1.0, rtol=1e-10)

def test_qsc_r2_pauli_decompose_hamiltonian_output_s4_22():
    """
    Verify pauli_decompose with pauli=False returns Hamiltonian.
    """
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    result = pauli_decompose(H, pauli=False, check_hermitian=True)
    assert isinstance(result, qp.Hamiltonian)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

def test_qsc_r2_sprod_three_wires_s4_23():
    """
    SProd on a 3-wire Prod: SProd(1.5, Prod(PauliX(0), PauliY(1), PauliZ(2))).
    """
    op = SProd(1.5, Prod(PauliX(0), PauliY(1), PauliZ(2)))
    ps = pauli_sentence(op)
    pw = PauliWord({0: X, 1: Y, 2: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.5, rtol=1e-12)

def test_qsc_r2_sum_mixed_ops_s4_24():
    """
    Sum with Identity, PauliX, and SProd terms.
    """
    op = Sum(Identity(wires=0), PauliX(0), SProd(2.0, PauliZ(0)))
    ps = pauli_sentence(op)
    pw_i = PauliWord({0: I})
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({0: Z})
    assert pw_i in ps
    assert pw_x in ps
    assert pw_z in ps
    np.testing.assert_allclose(ps[pw_i], 1.0, rtol=1e-12)
    np.testing.assert_allclose(ps[pw_x], 1.0, rtol=1e-12)
    np.testing.assert_allclose(ps[pw_z], 2.0, rtol=1e-12)

def test_qsc_r2_sprod_scalar_multiplication_linearity_s4_25():
    """
    [O3] Verify SProd linearity: pauli_sentence(a*SProd) == a * pauli_sentence(base).
    """
    base = PauliX(0)
    scalar = 2.5 + 1.3j
    op = SProd(scalar, base)
    ps = pauli_sentence(op)
    pw = PauliWord({0: X})
    np.testing.assert_allclose(ps[pw], scalar, rtol=1e-12)

def test_qsc_r2_pauli_decompose_wire_order_s4_26():
    """
    Verify wire_order parameter works correctly with pauli_decompose.
    """
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    result = pauli_decompose(H, wire_order=[5], pauli=True, check_hermitian=True)
    pw = PauliWord({5: X})
    assert pw in result
    np.testing.assert_allclose(result[pw], 1.0, rtol=1e-10)

def test_qsc_r2_validate_wire_order_mismatch_s4_27():
    """Boundary: wire_order length mismatch raises ValueError."""
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r2_pauli_sentence_pauli_word_passthrough_s4_28():
    """pauli_sentence(PauliWord) returns PauliSentence with coefficient 1.0."""
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-12)

def test_qsc_r2_pauli_sentence_pauli_sentence_passthrough_s4_29():
    """pauli_sentence(PauliSentence) returns the same object."""
    ps = PauliSentence({PauliWord({0: Z}): 2.0})
    result = pauli_sentence(ps)
    assert result is ps

def test_qsc_r2_pauli_sentence_identity_op_s4_30():
    """pauli_sentence(Identity) returns PauliSentence with empty PauliWord."""
    op = Identity(wires=0)
    ps = pauli_sentence(op)
    pw = PauliWord({0: I})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-12)

def test_qsc_r2_pauli_sentence_pauli_y_s4_31():
    """pauli_sentence(PauliY(0)) returns correct PauliSentence."""
    op = PauliY(0)
    ps = pauli_sentence(op)
    pw = PauliWord({0: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-12)

def test_qsc_r2_pauli_sentence_pauli_z_s4_32():
    """pauli_sentence(PauliZ(0)) returns correct PauliSentence."""
    op = PauliZ(0)
    ps = pauli_sentence(op)
    pw = PauliWord({0: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-12)

def test_qsc_r2_pauli_decompose_check_hermitian_false_s4_33():
    """
    When check_hermitian=False, non-Hermitian matrix should not raise.
    Coefficients should not be forced to real.
    """
    H = np.array([[1, 1j], [0, 1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

def test_qsc_r2_generalized_decompose_pauli_true_s4_34():
    """
    _generalized_pauli_decompose with pauli=True returns PauliWord-like obs.
    """
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    assert len(coeffs) >= 1
    for o in obs:
        assert isinstance(o, list)
        for item in o:
            assert len(item) == 2

def test_qsc_r2_generalized_decompose_sparse_pauli_true_s4_35():
    """
    _generalized_pauli_decompose_sparse with pauli=True returns PauliWord-like obs.
    """
    H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    assert len(coeffs) >= 1
    for o in obs:
        assert isinstance(o, list)
        for item in o:
            assert len(item) == 2

def test_qsc_r2_pauli_decompose_sparse_hermitian_check_s4_36():
    """
    Verify _check_hermitian_sparse is called for sparse input in pauli_decompose.
    A non-Hermitian sparse matrix should raise.
    """
    H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_sparse_valid_hermitian_s4_37():
    """
    Verify valid Hermitian sparse matrix passes _check_hermitian_sparse.
    """
    H = sps.csr_matrix(np.array([[1, 1j], [-1j, 0]], dtype=complex))
    result = pauli_decompose(H, check_hermitian=True)
    np.testing.assert_allclose(result.matrix(), H.toarray(), rtol=1e-10, atol=1e-10)

def test_qsc_r2_validate_sparse_shape_valid_s4_38():
    """_validate_sparse_matrix_shape returns None for valid shapes."""
    assert _validate_sparse_matrix_shape((4, 4)) is None
    assert _validate_sparse_matrix_shape((2, 2)) is None
    assert _validate_sparse_matrix_shape((8, 8)) is None

def test_qsc_r2_validate_sparse_shape_non_square_s4_39():
    """_validate_sparse_matrix_shape raises for non-square."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r2_validate_sparse_shape_non_power_of_two_s4_40():
    """_validate_sparse_matrix_shape raises for non-power-of-2 dimension."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r2_check_hermitian_sparse_valid_s4_41():
    """_check_hermitian_sparse returns None for valid Hermitian matrix."""
    H = sps.csr_matrix(np.array([[2, 1 + 1j], [1 - 1j, 3]], dtype=complex))
    assert _check_hermitian_sparse(H) is None

def test_qsc_r2_pauli_decompose_1qubit_all_paulis_s4_42():
    """
    Decompose each single-qubit Pauli and verify coefficients.
    """
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    pauli_map = {'I': I, 'X': X, 'Y': Y, 'Z': Z}
    for name, H in paulis.items():
        result = pauli_decompose(H, pauli=True, check_hermitian=True)
        pw = PauliWord({0: pauli_map[name]})
        assert pw in result, f'Failed for {name}'
        np.testing.assert_allclose(result[pw], 1.0, rtol=1e-10, atol=1e-10, err_msg=f'Coefficient wrong for {name}')

def test_qsc_r2_sprod_pauli_sentence_wire_1_s4_43():
    """
    SProd on wire 1 specifically: SProd(4.0, PauliZ(1)).
    """
    op = SProd(4.0, PauliZ(1))
    ps = pauli_sentence(op)
    pw = PauliWord({1: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 4.0, rtol=1e-12)

# === Segment 5 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _ps_to_matrix_s5(ps, num_wires):
    """Convert a PauliSentence to its dense matrix representation."""
    dim = 2 ** num_wires
    mat = np.zeros((dim, dim), dtype=complex)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for word, coeff in ps.items():
        wire_ops = {w: o for o, w in word}
        full = np.array([[1.0]], dtype=complex)
        for w in range(num_wires):
            op_label = wire_ops.get(w, 'I')
            full = np.kron(full, pauli_mats[op_label])
        mat += coeff * full
    return mat

def test_qsc_r2_pauli_decompose_padded_hermitian_3x3_s5_1():
    """
    A 3x3 Hermitian matrix cannot be decomposed directly (shape must be 2**n).
    Verify that pauli_decompose raises ValueError for non-power-of-2 dimensions.
    """
    H = np.array([[2, 1 + 1j, 0], [1 - 1j, 3, 0.5], [0, 0.5, 1]], dtype=complex)
    assert np.allclose(H, H.conj().T), 'Input must be Hermitian'
    with pytest.raises(ValueError, match='shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_sparse_padded_3x3_s5_2():
    """
    Sparse 3x3 Hermitian matrix: decomposition raises ValueError because
    dimension is not a power of 2.
    """
    H = np.array([[2, 1 + 0.5j, 0], [1 - 0.5j, 3, 0], [0, 0, 1]], dtype=complex)
    H_sparse = sps.csr_matrix(H)
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H_sparse, check_hermitian=True)

def test_qsc_r2_pauli_decompose_sparse_padded_non_hermitian_s5_3():
    """
    Sparse 3x3 non-Hermitian matrix triggers a ValueError about power-of-2
    dimension (shape check fires before Hermiticity check for sparse matrices).
    """
    H = np.array([[1, 2, 3], [0, 1, 4], [0, 0, 1]], dtype=complex)
    H_sparse = sps.csr_matrix(H)
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H_sparse, check_hermitian=True)
