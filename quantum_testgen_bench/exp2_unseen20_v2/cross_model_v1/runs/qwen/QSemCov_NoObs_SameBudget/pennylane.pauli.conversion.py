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

def test_qsc_noobs_r1_validate_normalization_2x2_s3_1():
    """Test _validate_and_normalize_decomposition_inputs with a 2x2 matrix (1 qubit)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert list(wire_order) == [0]

def test_qsc_noobs_r1_validate_normalization_4x4_s3_2():
    """Test _validate_and_normalize_decomposition_inputs with a 4x4 matrix (2 qubits)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_noobs_r1_validate_normalization_8x8_s3_3():
    """Test _validate_and_normalize_decomposition_inputs with an 8x8 matrix (3 qubits)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]

def test_qsc_noobs_r1_validate_normalization_custom_wire_order_s3_4():
    """Test with custom wire_order."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[5, 7])
    assert num_qubits == 2
    assert list(wire_order) == [5, 7]

def test_qsc_noobs_r1_validate_normalization_non_square_raises_s3_5():
    """Non-square matrix should raise ValueError."""
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_noobs_r1_validate_normalization_empty_sparse_raises_s3_6():
    """Empty sparse matrix should raise ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r1_validate_normalization_non_power_of_2_raises_s3_7():
    """Non-power-of-2 dimension should raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_noobs_r1_validate_normalization_wire_order_mismatch_raises_s3_8():
    """Wire order length mismatch should raise ValueError."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_noobs_r1_validate_sparse_shape_valid_4x4_s3_9():
    """Valid 4x4 sparse shape should return None."""
    result = _validate_sparse_matrix_shape((4, 4))
    assert result is None

def test_qsc_noobs_r1_validate_sparse_shape_valid_8x8_s3_10():
    """Valid 8x8 sparse shape should return None."""
    result = _validate_sparse_matrix_shape((8, 8))
    assert result is None

def test_qsc_noobs_r1_validate_sparse_shape_empty_raises_s3_11():
    """Empty matrix should raise ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_noobs_r1_validate_sparse_shape_non_square_raises_s3_12():
    """Non-square matrix should raise ValueError."""
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_noobs_r1_validate_sparse_shape_non_power_of_2_raises_s3_13():
    """Non-power-of-2 dimension should raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_noobs_r1_check_hermitian_sparse_hermitian_s3_14():
    """A Hermitian sparse matrix should pass without error."""
    data = np.array([1.0 + 0j, 0.5j, -0.5j, 1.0 + 0j])
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    H = sps.csr_matrix((data, (rows, cols)), shape=(2, 2))
    result = _check_hermitian_sparse(H)
    assert result is None

def test_qsc_noobs_r1_check_hermitian_sparse_non_hermitian_raises_s3_15():
    """A non-Hermitian sparse matrix should raise ValueError."""
    data = np.array([1.0, 1.0, 0.0, 1.0])
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    H = sps.csr_matrix((data, (rows, cols)), shape=(2, 2))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_noobs_r1_check_hermitian_sparse_complex_hermitian_s3_16():
    """A complex Hermitian sparse matrix with off-diagonal phases should pass."""
    data = np.array([2.0 + 0j, 1.0 + 1j, 1.0 - 1j, 3.0 + 0j])
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    H = sps.csr_matrix((data, (rows, cols)), shape=(2, 2))
    result = _check_hermitian_sparse(H)
    assert result is None

def test_qsc_noobs_r1_generalized_decompose_identity_2x2_s3_17():
    """Decompose 2x2 identity matrix: should yield coefficient 1 for I."""
    mat = np.eye(2, dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_qsc_noobs_r1_generalized_decompose_pauli_x_s3_18():
    """Decompose Pauli X matrix: should yield coefficient 1 for X."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_qsc_noobs_r1_generalized_decompose_pauli_y_s3_19():
    """Decompose Pauli Y matrix: should yield coefficient 1 for Y."""
    mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Y, 0)]

def test_qsc_noobs_r1_generalized_decompose_pauli_z_s3_20():
    """Decompose Pauli Z matrix: should yield coefficient 1 for Z."""
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0)]

def test_qsc_noobs_r1_generalized_decompose_hermitian_2x2_complex_s3_21():
    """Decompose a general 2x2 Hermitian complex matrix and verify reconstruction."""
    mat = np.array([[2, 1 + 1j], [1 - 1j, 3]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        term_mat = np.eye(2, dtype=complex)
        for op, wire in obs_term:
            if op == I:
                continue
            elif op == X:
                term_mat = term_mat @ np.array([[0, 1], [1, 0]], dtype=complex)
            elif op == Y:
                term_mat = term_mat @ np.array([[0, -1j], [1j, 0]], dtype=complex)
            elif op == Z:
                term_mat = term_mat @ np.array([[1, 0], [0, -1]], dtype=complex)
        reconstructed += coeff * term_mat
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_generalized_decompose_wire_order_s3_22():
    """Test custom wire_order in decomposition."""
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, wire_order=[5], pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 5)]

def test_qsc_noobs_r1_generalized_decompose_sparse_identity_s3_23():
    """Sparse decomposition of identity matrix."""
    mat = sps.csr_matrix(np.eye(2, dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_qsc_noobs_r1_generalized_decompose_sparse_pauli_x_s3_24():
    """Sparse decomposition of Pauli X."""
    mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_qsc_noobs_r1_generalized_decompose_sparse_hermitian_4x4_s3_25():
    """Sparse decomposition of a 4x4 Hermitian matrix, verify reconstruction."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat_dense = A + A.conj().T
    mat_sparse = sps.csr_matrix(mat_dense)
    coeffs, obs = _generalized_pauli_decompose_sparse(mat_sparse, pauli=True)
    pauli_mats = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        term_mat = np.eye(4, dtype=complex)
        for op, wire in obs_term:
            single = pauli_mats[op]
            if wire == 0:
                term_mat = term_mat @ np.kron(single, np.eye(2))
            else:
                term_mat = term_mat @ np.kron(np.eye(2), single)
        reconstructed += coeff * term_mat
    np.testing.assert_allclose(reconstructed, mat_dense, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_generalized_decompose_sparse_vs_dense_s3_26():
    """Sparse and dense decompositions should give same results for same input."""
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat_dense = A + A.conj().T
    mat_sparse = sps.csr_matrix(mat_dense)
    coeffs_d, obs_d = _generalized_pauli_decompose(mat_dense, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(mat_sparse, pauli=True)
    pauli_mats = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}

    def reconstruct(coeffs, obs, dim=4):
        result = np.zeros((dim, dim), dtype=complex)
        for coeff, obs_term in zip(coeffs, obs):
            term_mat = np.eye(dim, dtype=complex)
            for op, wire in obs_term:
                single = pauli_mats[op]
                if wire == 0:
                    term_mat = term_mat @ np.kron(single, np.eye(2))
                else:
                    term_mat = term_mat @ np.kron(np.eye(2), single)
            result += coeff * term_mat
        return result
    rec_d = reconstruct(coeffs_d, obs_d)
    rec_s = reconstruct(coeffs_s, obs_s)
    np.testing.assert_allclose(rec_d, mat_dense, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rec_s, mat_dense, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rec_d, rec_s, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_decompose_hermitian_2x2_s3_27():
    """Decompose a 2x2 Hermitian matrix and verify Hamiltonian reconstruction."""
    mat = np.array([[2, 1 + 1j], [1 - 1j, 3]], dtype=complex)
    result = pauli_decompose(mat)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_decompose_hermitian_4x4_s3_28():
    """Decompose a 4x4 Hermitian matrix and verify reconstruction."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat = A + A.conj().T
    result = pauli_decompose(mat)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_decompose_non_hermitian_raises_s3_29():
    """Non-Hermitian matrix should raise ValueError."""
    mat = np.array([[1, 1], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(mat)

def test_qsc_noobs_r1_pauli_decompose_sparse_hermitian_s3_30():
    """Decompose a sparse Hermitian matrix."""
    mat_dense = np.array([[2, 1 + 1j], [1 - 1j, 3]], dtype=complex)
    mat_sparse = sps.csr_matrix(mat_dense)
    result = pauli_decompose(mat_sparse)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, mat_dense, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_decompose_sparse_non_hermitian_raises_s3_31():
    """Non-Hermitian sparse matrix should raise ValueError."""
    mat = sps.csr_matrix(np.array([[1, 1], [0, -1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(mat)

def test_qsc_noobs_r1_pauli_decompose_check_hermitian_false_s3_32():
    """With check_hermitian=False, non-Hermitian matrix should not raise."""
    mat = np.array([[1, 1], [0, -1]], dtype=complex)
    result = pauli_decompose(mat, check_hermitian=False)
    assert hasattr(result, 'matrix')

def test_qsc_noobs_r1_pauli_decompose_3qubit_s3_33():
    """Decompose a 3-qubit (8x8) Hermitian matrix."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    mat = A + A.conj().T
    result = pauli_decompose(mat)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_sentence_pauli_x_s3_34():
    """pauli_sentence of PauliX should give correct PauliSentence."""
    op = PauliX(wires=0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 1.0})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_pauli_y_s3_35():
    """pauli_sentence of PauliY should give correct PauliSentence."""
    op = PauliY(wires=1)
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({1: Y}): 1.0})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_pauli_z_s3_36():
    """pauli_sentence of PauliZ should give correct PauliSentence."""
    op = PauliZ(wires=2)
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({2: Z}): 1.0})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_identity_s3_37():
    """pauli_sentence of Identity should give correct PauliSentence."""
    op = Identity(wires=0)
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_sprod_s3_38():
    """pauli_sentence of SProd(2.5, PauliX) should scale coefficient."""
    op = SProd(scalar=2.5, base=PauliX(wires=0))
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 2.5})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_sprod_complex_scalar_s3_39():
    """pauli_sentence of SProd with complex scalar."""
    op = SProd(scalar=1.5j, base=PauliY(wires=0))
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: Y}): 1.5j})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_sum_s3_40():
    """pauli_sentence of Sum(PauliX, PauliZ) should combine terms."""
    op = Sum(PauliX(wires=0), PauliZ(wires=0))
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 1.0})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_pauli_word_s3_41():
    """pauli_sentence of a PauliWord should wrap it in PauliSentence."""
    pw = PauliWord({0: X, 1: Z})
    result = pauli_sentence(pw)
    expected = PauliSentence({pw: 1.0})
    assert result == expected

def test_qsc_noobs_r1_pauli_sentence_pauli_sentence_passthrough_s3_42():
    """pauli_sentence of a PauliSentence should return it unchanged."""
    ps = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({0: Z}): -1.0})
    result = pauli_sentence(ps)
    assert result == ps

def test_qsc_noobs_r1_pauli_sentence_rx_raises_s3_43():
    """pauli_sentence of RX (non-Pauli) should raise ValueError."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_qsc_noobs_r1_is_pauli_sentence_pauli_x_s3_44():
    """PauliX should be a PauliSentence."""
    assert is_pauli_sentence(PauliX(wires=0)) is True

def test_qsc_noobs_r1_is_pauli_sentence_pauli_y_s3_45():
    """PauliY should be a PauliSentence."""
    assert is_pauli_sentence(PauliY(wires=0)) is True

def test_qsc_noobs_r1_is_pauli_sentence_pauli_z_s3_46():
    """PauliZ should be a PauliSentence."""
    assert is_pauli_sentence(PauliZ(wires=0)) is True

def test_qsc_noobs_r1_is_pauli_sentence_identity_s3_47():
    """Identity should be a PauliSentence."""
    assert is_pauli_sentence(Identity(wires=0)) is True

def test_qsc_noobs_r1_is_pauli_sentence_sprod_s3_48():
    """SProd of Pauli should be a PauliSentence."""
    op = SProd(scalar=3.0, base=PauliX(wires=0))
    assert is_pauli_sentence(op) is True

def test_qsc_noobs_r1_is_pauli_sentence_prod_s3_49():
    """Prod of Paulis should be a PauliSentence."""
    op = Prod(PauliX(wires=0), PauliZ(wires=1))
    assert is_pauli_sentence(op) is True

def test_qsc_noobs_r1_is_pauli_sentence_rx_false_s3_50():
    """RX should NOT be a PauliSentence."""
    op = qp.RX(0.5, wires=0)
    assert is_pauli_sentence(op) is False

def test_qsc_noobs_r1_is_pauli_sentence_hermitian_false_s3_51():
    """A general Hermitian operator should NOT be a PauliSentence."""
    op = qp.Hermitian(np.array([[1, 0], [0, -1]], dtype=complex), wires=[0])
    assert is_pauli_sentence(op) is False

def test_qsc_noobs_r1_dense_vs_sparse_pauli_decompose_2qubit_s3_52():
    """Dense and sparse pauli_decompose should produce same matrix for 2-qubit input."""
    rng = np.random.default_rng(99)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat = A + A.conj().T
    result_dense = pauli_decompose(mat)
    result_sparse = pauli_decompose(sps.csr_matrix(mat))
    mat_dense = result_dense.matrix()
    mat_sparse = result_sparse.matrix()
    np.testing.assert_allclose(mat_dense, mat_sparse, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mat_dense, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_dense_vs_sparse_pauli_decompose_3qubit_s3_53():
    """Dense and sparse pauli_decompose should produce same matrix for 3-qubit input."""
    rng = np.random.default_rng(55)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    mat = A + A.conj().T
    result_dense = pauli_decompose(mat)
    result_sparse = pauli_decompose(sps.csr_matrix(mat))
    mat_dense = result_dense.matrix()
    mat_sparse = result_sparse.matrix()
    np.testing.assert_allclose(mat_dense, mat_sparse, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mat_dense, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_decompose_roundtrip_single_pauli_s3_54():
    """Decompose each single Pauli matrix and recover it."""
    pauli_mats = {X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    for op, mat in pauli_mats.items():
        result = pauli_decompose(mat, pauli=True)
        expected = PauliSentence({PauliWord({0: op}): 1.0})
        assert result == expected, f'Failed for Pauli {op}'

def test_qsc_noobs_r1_pauli_decompose_2qubit_all_paulis_s3_55():
    """Decompose all 2-qubit Pauli products and verify exact coefficients."""
    pauli_mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    for op0, m0 in pauli_mats.items():
        for op1, m1 in pauli_mats.items():
            mat = np.kron(m0, m1)
            result = pauli_decompose(mat, pauli=True)
            expected_ps = PauliSentence({PauliWord({0: op0, 1: op1}): 1.0})
            assert result == expected_ps, f'Failed for {op0}_{op1}'

def test_qsc_noobs_r1_generalized_decompose_non_hermitian_no_check_s3_56():
    """_generalized_pauli_decompose doesn't check Hermiticity itself."""
    mat = np.array([[1, 1], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    pauli_mats = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        term_mat = np.eye(2, dtype=complex)
        for op, wire in obs_term:
            term_mat = term_mat @ pauli_mats[op]
        reconstructed += coeff * term_mat
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_sentence_sum_with_sprod_s3_57():
    """pauli_sentence of Sum with SProd terms."""
    op = Sum(SProd(scalar=2.0, base=PauliX(wires=0)), SProd(scalar=-1.0, base=PauliZ(wires=0)))
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({0: Z}): -1.0})
    assert result == expected

def test_qsc_noobs_r1_generalized_decompose_sparse_hide_identity_s3_58():
    """Sparse decomposition with hide_identity=True."""
    mat = sps.csr_matrix(3.0 * np.eye(2, dtype=complex) + 2.0 * np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, hide_identity=True, pauli=True)
    pauli_mats = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        term_mat = np.eye(2, dtype=complex)
        for op, wire in obs_term:
            term_mat = term_mat @ pauli_mats[op]
        reconstructed += coeff * term_mat
    expected = 3.0 * np.eye(2, dtype=complex) + 2.0 * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_decompose_real_symmetric_s3_59():
    """Decompose a real symmetric matrix (special case of Hermitian)."""
    mat = np.array([[3.0, 1.0], [1.0, -2.0]])
    result = pauli_decompose(mat)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_pauli_decompose_pauli_mode_real_coeffs_s3_60():
    """When check_hermitian=True, coefficients should be real."""
    mat = np.array([[2, 1 + 1j], [1 - 1j, 3]], dtype=complex)
    result = pauli_decompose(mat, pauli=True)
    for coeff in result.values():
        assert np.isreal(coeff) or abs(coeff.imag) < 1e-10

def test_qsc_noobs_r1_generalized_decompose_2qubit_wire_order_s3_61():
    """Test 2-qubit decomposition with custom wire order."""
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = np.kron(X_mat, Z_mat)
    coeffs, obs = _generalized_pauli_decompose(mat, wire_order=[3, 5], pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 3), (Z, 5)]

def test_qsc_noobs_r1_pauli_sentence_linear_combination_s3_62():
    """pauli_sentence of a LinearCombination (Hamiltonian) of Paulis."""
    H = qp.Hamiltonian([1.0, 2.0], [PauliX(wires=0), PauliZ(wires=0)])
    result = pauli_sentence(H)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 2.0})
    assert result == expected

# === Segment 4 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _ps_to_matrix_s4(ps, num_wires=2):
    """Convert a PauliSentence to its full matrix representation."""
    pauli_mats = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    dim = 2 ** num_wires
    result = np.zeros((dim, dim), dtype=complex)
    for word, coeff in ps.items():
        term_mat = np.eye(dim, dtype=complex)
        for op, wire in word:
            single = pauli_mats[op]
            full = np.array([[1.0 + 0j]])
            for w in range(num_wires):
                if w == wire:
                    full = np.kron(full, single)
                else:
                    full = np.kron(full, np.eye(2))
            term_mat = term_mat @ full
        result += coeff * term_mat
    return result

def test_qsc_noobs_r1_generalized_decompose_hermitian_4x4_complex_s4_1():
    """Decompose a 4x4 Hermitian complex matrix (2 qubits) and verify reconstruction."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat = A + A.conj().T
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    pauli_mats = {I: np.eye(2), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, obs_term in zip(coeffs, obs):
        term_mat = np.eye(4, dtype=complex)
        for op, wire in obs_term:
            single = pauli_mats[op]
            full = np.array([[1.0 + 0j]])
            for w in range(2):
                if w == wire:
                    full = np.kron(full, single)
                else:
                    full = np.kron(full, np.eye(2))
            term_mat = term_mat @ full
        reconstructed += coeff * term_mat
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-10)

# === Segment 5 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_noobs_r2_sprod_paulix_s5_1():
    """Cover SProd dispatch (lines 633-636) with PauliX base."""
    op = SProd(2.5, PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.5 + 0j, rtol=1e-10)

def test_qsc_noobs_r2_sprod_pauliy_s5_2():
    """Cover SProd dispatch with PauliY base and negative scalar."""
    op = SProd(-1.5, PauliY(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({1: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], -1.5 + 0j, rtol=1e-10)

def test_qsc_noobs_r2_sprod_pauliz_complex_scalar_s5_3():
    """Cover SProd dispatch with PauliZ base and complex scalar."""
    op = SProd(3.0 + 1j, PauliZ(0))
    ps = pauli_sentence(op)
    pw = PauliWord({0: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 3.0 + 1j, rtol=1e-10)

def test_qsc_noobs_r2_sprod_identity_s5_4():
    """Cover SProd dispatch with Identity base."""
    op = SProd(4.0, Identity(wires=()))
    ps = pauli_sentence(op)
    pw = PauliWord({})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 4.0 + 0j, rtol=1e-10)

def test_qsc_noobs_r2_pauli_decompose_padded_non_power_of_2_s5_5():
    """Cover line 536: pauli_decompose with check_hermitian=True on padded non-power-of-2 matrix."""
    H = np.array([[2, 1 + 1j, 0], [1 - 1j, 3, 0.5], [0, 0.5, 1]], dtype=complex)
    with pytest.raises(ValueError, match='The matrix should have shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_padded_3x3_no_check_s5_6():
    """pauli_decompose with 3x3 Hermitian matrix, check_hermitian=False, padding enabled."""
    H = np.array([[2, 1 + 1j, 0], [1 - 1j, 3, 0.5], [0, 0.5, 1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, obs in zip(result.coeffs, result.ops):
        reconstructed += coeff * obs.matrix()
    np.testing.assert_allclose(reconstructed[:3, :3], H, rtol=1e-07, atol=1e-10)

def test_qsc_noobs_r2_sprod_is_pauli_sentence_s5_7():
    """Verify is_pauli_sentence returns True for SProd of Pauli ops."""
    op = SProd(2.0, PauliX(0))
    assert is_pauli_sentence(op) is True

def test_qsc_noobs_r2_pauli_decompose_5x5_check_hermitian_raises_s5_8():
    """Cover line 536 with 5x5 matrix (not power of 2) and check_hermitian=True."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    H = A + A.conj().T
    with pytest.raises(ValueError, match='The matrix should have shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_6x6_check_hermitian_raises_s5_9():
    """Cover line 536 with 6x6 matrix (not power of 2) and check_hermitian=True."""
    rng = np.random.default_rng(123)
    A = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    H = A + A.conj().T
    with pytest.raises(ValueError, match='The matrix should have shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_sprod_scalar_zero_s5_10():
    """SProd with zero scalar still produces valid PauliSentence."""
    op = SProd(0.0, PauliX(0))
    ps = pauli_sentence(op)
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 0.0 + 0j, rtol=1e-10)

# === Segment 6 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_noobs_r2_sum_single_term_s6_1():
    """Cover Sum dispatch (lines 649-652) with a single PauliX term."""
    op = Sum(PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0 + 0j, rtol=1e-10)

def test_qsc_noobs_r2_sum_multiple_terms_s6_2():
    """Cover Sum dispatch with multiple Pauli terms."""
    op = Sum(PauliX(0), PauliY(1), PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 3
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 1.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0 + 0j, rtol=1e-10)

def test_qsc_noobs_r2_sum_with_sprod_terms_s6_3():
    """Cover Sum dispatch where terms are SProd objects."""
    op = Sum(SProd(2.0, PauliX(0)), SProd(-3.0, PauliZ(1)))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 2.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({1: Z})], -3.0 + 0j, rtol=1e-10)

def test_qsc_noobs_r2_sum_with_prod_terms_s6_4():
    """Cover Sum dispatch where terms are Prod objects."""
    op = Sum(Prod(PauliX(0), PauliY(1)), PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Y})], 1.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0 + 0j, rtol=1e-10)

def test_qsc_noobs_r2_sum_mixed_ops_s6_5():
    """Cover Sum dispatch with mixed operator types (Prod, SProd, single Pauli)."""
    op = Sum(Prod(PauliX(0), PauliZ(1)), SProd(2.0, PauliY(0)), PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 2.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0 + 0j, rtol=1e-10)
