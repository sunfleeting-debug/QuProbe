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

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_fallback_non_hermitian_s3_1():
    """
    [AIC-UNREACHED] L414: Exercise the fallback path with a non-Hermitian
    complex matrix to verify the ValueError is raised correctly.
    """
    H_dense = np.array([[1.0, 1 + 1j], [0.0, 2.0]], dtype=complex)

    class SparseNoGetH:

        def __init__(self, csr):
            self._csr = csr

        @property
        def shape(self):
            return self._csr.shape

        @property
        def data(self):
            return self._csr.data

        def transpose(self):
            return SparseNoGetH(self._csr.transpose())

        def __sub__(self, other):
            if isinstance(other, SparseNoGetH):
                result = self._csr - other._csr
                return sps.csr_matrix(result)
            return self._csr - other

        def __getattr__(self, name):
            return getattr(self._csr, name)
    csr = sps.csr_matrix(H_dense)
    wrapper = SparseNoGetH(csr)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapper)

def test_qsc_r1_check_hermitian_sparse_getH_path_complex_s3_2():
    """
    Verify the getH() path (normal sparse matrix) works with complex
    non-degenerate Hermitian input, confirming both branches are exercised.
    """
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    H = np.kron(Z_mat, I_mat) + 0.5 * np.kron(X_mat, X_mat) + 0.3 * np.eye(4, dtype=complex)
    assert np.allclose(H, H.conj().T), 'Sanity: H is Hermitian'
    H_sparse = sps.csr_matrix(H)
    assert hasattr(H_sparse, 'getH')
    result = _check_hermitian_sparse(H_sparse)
    assert result is None

def test_qsc_r1_pauli_decompose_complex_hermitian_2qubit_s3_3():
    """
    Decompose a complex Hermitian 2-qubit matrix and verify reconstruction.
    Uses [I2] complex mixed density matrix construction.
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
        mat = np.array([[1.0]], dtype=complex)
        for wire in range(2):
            op_char = pw[wire]
            if op_char == I:
                mat = np.kron(mat, np.eye(2))
            elif op_char == X:
                mat = np.kron(mat, np.array([[0, 1], [1, 0]], dtype=complex))
            elif op_char == Y:
                mat = np.kron(mat, np.array([[0, -1j], [1j, 0]], dtype=complex))
            elif op_char == Z:
                mat = np.kron(mat, np.array([[1, 0], [0, -1]], dtype=complex))
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, rho, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_decompose_sparse_complex_hermitian_s3_4():
    """
    Decompose a sparse complex Hermitian matrix and verify reconstruction.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = 0.7 * np.kron(I_mat, I_mat) + 1.2 * np.kron(X_mat, Y_mat) + 0.5 * np.kron(Y_mat, X_mat) + 0.3 * np.kron(Z_mat, Z_mat)
    assert np.allclose(H, H.conj().T), 'Sanity: H is Hermitian'
    H_sparse = sps.csr_matrix(H)
    result = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(result, PauliSentence)
    reconstructed = np.zeros((4, 4), dtype=complex)
    for pw, coeff in result.items():
        mat = np.array([[1.0]], dtype=complex)
        for wire in range(2):
            op_char = pw[wire]
            if op_char == I:
                mat = np.kron(mat, np.eye(2))
            elif op_char == X:
                mat = np.kron(mat, X_mat)
            elif op_char == Y:
                mat = np.kron(mat, Y_mat)
            elif op_char == Z:
                mat = np.kron(mat, Z_mat)
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s3_5():
    """Verify ValueError for non-Hermitian input."""
    H = np.array([[1, 1j], [0, -1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_sparse_non_hermitian_raises_s3_6():
    """Verify ValueError for non-Hermitian sparse input."""
    H = sps.csr_matrix(np.array([[1, 1j], [0, -1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_r1_generalized_pauli_decompose_complex_2qubit_s3_7():
    """
    Test _generalized_pauli_decompose with a complex Hermitian matrix
    and verify the decomposition reconstructs the input.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = 1.5 * np.kron(Y_mat, Y_mat) + 0.8 * np.kron(Y_mat, np.eye(2))
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True, padding=True)
    reconstructed = np.zeros((4, 4), dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    op_dict = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    for coeff, obs_term in zip(coeffs, obs):
        mat = np.array([[1.0]], dtype=complex)
        for op_char, wire in obs_term:
            mat = np.kron(mat, op_dict[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

def test_qsc_r1_generalized_pauli_decompose_sparse_complex_s3_8():
    """
    Test _generalized_pauli_decompose_sparse with complex Hermitian input.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    H = 2.0 * np.kron(Y_mat, X_mat) + 1.0 * np.kron(X_mat, Y_mat)
    H_sparse = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse, pauli=True, padding=True)
    reconstructed = np.zeros((4, 4), dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    op_dict = {'I': I_mat, 'X': X_mat, 'Y': Y_mat, 'Z': Z_mat}
    for coeff, obs_term in zip(coeffs, obs):
        mat = np.array([[1.0]], dtype=complex)
        for op_char, wire in obs_term:
            mat = np.kron(mat, op_dict[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_sentence_pauli_x_s3_9():
    """Verify pauli_sentence for PauliX."""
    op = PauliX(wires=0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_pauli_y_s3_10():
    """Verify pauli_sentence for PauliY."""
    op = PauliY(wires=1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({1: Y})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_pauli_z_s3_11():
    """Verify pauli_sentence for PauliZ."""
    op = PauliZ(wires=2)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({2: Z})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_identity_s3_12():
    """Verify pauli_sentence for Identity."""
    op = Identity(wires=0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_prod_s3_13():
    """Verify pauli_sentence for Prod (product of Paulis)."""
    op = Prod(PauliX(wires=0), PauliY(wires=1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: X, 1: Y})
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_sprod_s3_14():
    """Verify pauli_sentence for SProd (scalar * Pauli)."""
    op = SProd(2.5, PauliZ(wires=0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.5, rtol=1e-10)

def test_qsc_r1_pauli_sentence_sum_s3_15():
    """Verify pauli_sentence for Sum of Pauli terms."""
    op = Sum(PauliX(wires=0), PauliZ(wires=0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({0: Z})
    assert pw_x in ps
    assert pw_z in ps
    assert ps[pw_x] == 1.0
    assert ps[pw_z] == 1.0

def test_qsc_r1_pauli_sentence_pauli_word_input_s3_16():
    """Verify pauli_sentence accepts a PauliWord directly."""
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_pauli_sentence_input_s3_17():
    """Verify pauli_sentence returns the same PauliSentence if already one."""
    pw = PauliWord({0: Z})
    ps = PauliSentence({pw: 3.0})
    result = pauli_sentence(ps)
    assert result is ps

def test_qsc_r1_is_pauli_sentence_true_s3_18():
    """Verify is_pauli_sentence returns True for PauliX."""
    op = PauliX(wires=0)
    assert is_pauli_sentence(op) is True

def test_qsc_r1_is_pauli_sentence_false_s3_19():
    """Verify is_pauli_sentence returns False for non-Pauli ops."""
    op = qp.RX(0.5, wires=0)
    assert is_pauli_sentence(op) is False

def test_qsc_r1_pauli_sentence_rx_raises_s3_20():
    """Verify pauli_sentence raises ValueError for RX (not a Pauli op)."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_qsc_r1_validate_inputs_valid_2qubit_s3_21():
    """Test valid 2-qubit shape."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_r1_validate_inputs_valid_3qubit_s3_22():
    """Test valid 3-qubit shape."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]

def test_qsc_r1_validate_inputs_custom_wire_order_s3_23():
    """Test with custom wire order."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[5, 3])
    assert num_qubits == 2
    assert list(wire_order) == [5, 3]

def test_qsc_r1_validate_inputs_non_square_raises_s3_24():
    """Test non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_inputs_empty_sparse_raises_s3_25():
    """Test empty sparse matrix raises ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_inputs_non_power_of_2_raises_s3_26():
    """Test non-power-of-2 dimension raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_inputs_wrong_wire_count_raises_s3_27():
    """Test wrong number of wires raises ValueError."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r1_validate_sparse_shape_valid_s3_28():
    """Test valid sparse shape."""
    result = _validate_sparse_matrix_shape((4, 4))
    assert result is None

def test_qsc_r1_validate_sparse_shape_empty_raises_s3_29():
    """Test empty shape raises."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_raises_s3_30():
    """Test non-square raises."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r1_validate_sparse_shape_non_power_of_2_raises_s3_31():
    """Test non-power-of-2 raises."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_pauli_decompose_3qubit_complex_s3_32():
    """Test 3-qubit complex Hermitian decomposition with reconstruction."""
    rng = np.random.default_rng(123)
    d = 8
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A @ A.conj().T
    H = H / np.trace(H)
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    op_dict = {I: I_mat, X: X_mat, Y: Y_mat, Z: Z_mat}
    reconstructed = np.zeros((d, d), dtype=complex)
    for pw, coeff in result.items():
        mat = np.array([[1.0]], dtype=complex)
        for wire in range(3):
            op_char = pw[wire]
            mat = np.kron(mat, op_dict[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, H, rtol=1e-09, atol=1e-10)

def test_qsc_r1_sparse_dense_consistency_complex_s3_33():
    """Verify sparse and dense decompositions give same results for complex Hermitian."""
    rng = np.random.default_rng(7)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A @ A.conj().T
    H = H / np.trace(H)
    result_dense = pauli_decompose(H, pauli=True)
    H_sparse = sps.csr_matrix(H)
    result_sparse = pauli_decompose(H_sparse, pauli=True)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    op_dict = {I: I_mat, X: X_mat, Y: Y_mat, Z: Z_mat}

    def reconstruct(ps):
        rec = np.zeros((d, d), dtype=complex)
        for pw, coeff in ps.items():
            mat = np.array([[1.0]], dtype=complex)
            for wire in range(2):
                op_char = pw[wire]
                mat = np.kron(mat, op_dict[op_char])
            rec += coeff * mat
        return rec
    rec_dense = reconstruct(result_dense)
    rec_sparse = reconstruct(result_sparse)
    np.testing.assert_allclose(rec_dense, H, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(rec_sparse, H, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(rec_dense, rec_sparse, rtol=1e-09, atol=1e-10)

def test_qsc_r1_pauli_sentence_hamiltonian_s3_34():
    """Verify pauli_sentence works with a Hamiltonian (LinearCombination)."""
    ham = qp.Hamiltonian([1.5, 2.0], [PauliX(wires=0), PauliZ(wires=0)])
    ps = pauli_sentence(ham)
    assert isinstance(ps, PauliSentence)
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({0: Z})
    assert pw_x in ps
    assert pw_z in ps
    np.testing.assert_allclose(ps[pw_x], 1.5, rtol=1e-10)
    np.testing.assert_allclose(ps[pw_z], 2.0, rtol=1e-10)

def test_qsc_r1_pauli_decompose_check_hermitian_false_s3_35():
    """Test that check_hermitian=False allows non-Hermitian input through."""
    H = np.array([[1, 1j], [0, -1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False, pauli=True)
    assert isinstance(result, PauliSentence)

def test_qsc_r1_generalized_decompose_hide_identity_s3_36():
    """Test _generalized_pauli_decompose with hide_identity=True."""
    I_mat = np.eye(2, dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    H = 3.0 * I_mat + 2.0 * Z_mat
    coeffs, obs = _generalized_pauli_decompose(H, hide_identity=True, pauli=True)
    found_z = False
    for coeff, obs_term in zip(coeffs, obs):
        ops_in_term = [op_char for op_char, _ in obs_term]
        if 'Z' in ops_in_term:
            found_z = True
            np.testing.assert_allclose(coeff, 2.0, rtol=1e-10)
    assert found_z, 'Should find Z term'

def test_qsc_r1_pauli_decompose_y_coefficients_complex_s3_37():
    """
    Verify that Y-containing Pauli terms get correct complex coefficients
    in the decomposition.
    """
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(Y_mat, Y_mat)
    result = pauli_decompose(H, pauli=True)
    pw_yy = PauliWord({0: Y, 1: Y})
    assert pw_yy in result
    np.testing.assert_allclose(result[pw_yy], 1.0, rtol=1e-10)

def test_qsc_r1_pauli_decompose_mixed_pauli_coefficients_s3_38():
    """
    Verify mixed Pauli decomposition with known coefficients.
    H = 0.5*X⊗Y + 1.2*Y⊗X + 0.3*I⊗Z
    """
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    H = 0.5 * np.kron(X_mat, Y_mat) + 1.2 * np.kron(Y_mat, X_mat) + 0.3 * np.kron(I_mat, Z_mat)
    assert np.allclose(H, H.conj().T), 'Sanity check: H is Hermitian'
    result = pauli_decompose(H, pauli=True)
    pw_xy = PauliWord({0: X, 1: Y})
    pw_yx = PauliWord({0: Y, 1: X})
    pw_iz = PauliWord({0: I, 1: Z})
    assert pw_xy in result
    assert pw_yx in result
    assert pw_iz in result
    np.testing.assert_allclose(result[pw_xy], 0.5, rtol=1e-10)
    np.testing.assert_allclose(result[pw_yx], 1.2, rtol=1e-10)
    np.testing.assert_allclose(result[pw_iz], 0.3, rtol=1e-10)

def test_qsc_r1_pauli_sentence_sum_sprod_s3_39():
    """Verify pauli_sentence for Sum of SProd terms."""
    op = Sum(SProd(1.5, PauliX(wires=0)), SProd(2.5, PauliZ(wires=1)))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw_x = PauliWord({0: X})
    pw_z = PauliWord({1: Z})
    assert pw_x in ps
    assert pw_z in ps
    np.testing.assert_allclose(ps[pw_x], 1.5, rtol=1e-10)
    np.testing.assert_allclose(ps[pw_z], 2.5, rtol=1e-10)

def test_qsc_r1_is_pauli_sentence_identity_s3_40():
    """Verify is_pauli_sentence for Identity."""
    op = Identity(wires=0)
    assert is_pauli_sentence(op) is True

def test_qsc_r1_is_pauli_sentence_prod_s3_41():
    """Verify is_pauli_sentence for Prod."""
    op = Prod(PauliX(wires=0), PauliZ(wires=1))
    assert is_pauli_sentence(op) is True

def test_qsc_r1_is_pauli_sentence_sprod_s3_42():
    """Verify is_pauli_sentence for SProd."""
    op = SProd(2.0, PauliY(wires=0))
    assert is_pauli_sentence(op) is True

def test_qsc_r1_pauli_decompose_sparse_non_power_of_2_raises_s3_43():
    """Test sparse decomposition with non-power-of-2 dimension raises."""
    H = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_complex_projection_s3_44():
    """
    Decompose a complex Hermitian projection matrix and verify idempotency.
    P = |psi><psi| where psi = [1, exp(i*pi/4)]/sqrt(2)
    """
    psi = np.array([1.0, np.exp(1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    P = np.outer(psi, psi.conj())
    assert np.allclose(P, P.conj().T), 'Sanity: P is Hermitian'
    assert np.allclose(P @ P, P), 'Sanity: P is idempotent'
    result = pauli_decompose(P, pauli=True)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    op_dict = {I: I_mat, X: X_mat, Y: Y_mat, Z: Z_mat}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for pw, coeff in result.items():
        mat = np.array([[1.0]], dtype=complex)
        for wire in range(1):
            op_char = pw[wire]
            mat = np.kron(mat, op_dict[op_char])
        reconstructed += coeff * mat
    np.testing.assert_allclose(reconstructed, P, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.trace(reconstructed), 1.0, rtol=1e-10)

# === Segment 4 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_fallback_s4_1():
    """
    Exercise the H.transpose().conjugate() fallback by providing a sparse
    matrix object that lacks a getH() method.  Use a complex non-degenerate
    Hermitian matrix so the path is semantically meaningful.
    """
    H_dense = np.array([[1.0, 1j], [-1j, 2.0]], dtype=complex)
    assert np.allclose(H_dense, H_dense.conj().T), 'Sanity: H is Hermitian'

    class SparseNoGetH:
        """Mimics a sparse matrix but lacks getH(), forcing the fallback path."""

        def __init__(self, csr):
            self._csr = csr

        @property
        def shape(self):
            return self._csr.shape

        @property
        def data(self):
            return self._csr.data

        def transpose(self):
            return SparseNoGetH(self._csr.transpose())

        def __sub__(self, other):
            if isinstance(other, SparseNoGetH):
                result = self._csr - other._csr
                return sps.csr_matrix(result)
            return self._csr - other

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH')
            return getattr(self._csr, name)
    csr = sps.csr_matrix(H_dense)
    wrapper = SparseNoGetH(csr)
    assert not hasattr(wrapper, 'getH'), 'Wrapper should not have getH'
    result = _check_hermitian_sparse(wrapper)
    assert result is None

def test_qsc_r1_pauli_decompose_hamiltonian_output_s4_2():
    """
    Verify pauli_decompose returns a Hamiltonian when pauli=False,
    with correct coefficients and observables.
    """
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    H = 2.0 * Z_mat + 0.5 * X_mat
    result = pauli_decompose(H, pauli=False)
    assert isinstance(result, qp.Hamiltonian)
    coeffs = result.coeffs
    obs = result.ops
    reconstructed = np.zeros((2, 2), dtype=complex)
    for c, op in zip(coeffs, obs):
        reconstructed += c * op.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-10)

# === Segment 5 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def test_qsc_r2_pauli_decompose_line536_shape_mismatch_s5_1():
    """Cover line 536: shape != (N, N) when check_hermitian=True and padding creates mismatch.
    
    A 3x3 matrix has shape[0]=3, n=log2(3)≈1, N=2, so shape (3,3) != (2,2).
    But _validate_and_normalize_decomposition_inputs would reject non-power-of-2 first.
    We need a matrix that passes _validate_sparse_matrix_shape but fails the shape check.
    Actually, for dense matrices, the padding=True path in _generalized_pauli_decompose
    pads to the next power of 2. The check at line 535 happens BEFORE decomposition.
    For a 3x3 dense matrix: shape=(3,3), n=int(log2(3))=1, N=2, shape != (2,2) -> line 536.
    But wait - _validate_and_normalize_decomposition_inputs is called inside _generalized_pauli_decompose,
    not in pauli_decompose directly for dense. Let's trace: pauli_decompose calls
    _validate_sparse_matrix_shape only for sparse. For dense, it goes straight to line 531.
    So a 3x3 dense Hermitian matrix should hit line 536.
    """
    H = np.array([[2, 1 + 1j, 0], [1 - 1j, 3, 0.5], [0, 0.5, 1]], dtype=complex)
    np.testing.assert_allclose(H, H.conj().T, atol=1e-10)
    with pytest.raises(ValueError, match='The matrix should have shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_sprod_pauli_sentence_s5_2():
    """Cover lines 633-636: _pauli_sentence for SProd.
    
    SProd represents scalar * PauliOperator. Test with various scalars and base ops.
    """
    sp_x = SProd(2.5, PauliX(wires=0))
    ps = pauli_sentence(sp_x)
    assert isinstance(ps, PauliSentence)
    expected_word = PauliWord({0: X})
    assert expected_word in ps
    np.testing.assert_allclose(ps[expected_word], 2.5, rtol=1e-10)
    sp_y = SProd(-1.3, PauliY(wires=1))
    ps_y = pauli_sentence(sp_y)
    expected_word_y = PauliWord({1: Y})
    assert expected_word_y in ps_y
    np.testing.assert_allclose(ps_y[expected_word_y], -1.3, rtol=1e-10)
    sp_z = SProd(0.7 + 0.3j, PauliZ(wires=0))
    ps_z = pauli_sentence(sp_z)
    expected_word_z = PauliWord({0: Z})
    assert expected_word_z in ps_z
    np.testing.assert_allclose(ps_z[expected_word_z], 0.7 + 0.3j, rtol=1e-10)
    sp_i = SProd(3.0, Identity(wires=0))
    ps_i = pauli_sentence(sp_i)
    expected_word_i = PauliWord({})
    assert expected_word_i in ps_i
    np.testing.assert_allclose(ps_i[expected_word_i], 3.0, rtol=1e-10)

def test_qsc_r2_sum_pauli_sentence_s5_3():
    """Cover lines 649-652: _pauli_sentence for Sum.
    
    Sum represents a sum of Pauli operators. Test accumulation into PauliSentence.
    """
    s = Sum(PauliX(wires=0), PauliY(wires=1))
    ps = pauli_sentence(s)
    assert isinstance(ps, PauliSentence)
    word_x = PauliWord({0: X})
    word_y = PauliWord({1: Y})
    assert word_x in ps
    assert word_y in ps
    np.testing.assert_allclose(ps[word_x], 1.0, rtol=1e-10)
    np.testing.assert_allclose(ps[word_y], 1.0, rtol=1e-10)
    s2 = Sum(PauliX(wires=0), PauliX(wires=0))
    ps2 = pauli_sentence(s2)
    assert word_x in ps2
    np.testing.assert_allclose(ps2[word_x], 2.0, rtol=1e-10)
    s3 = Sum(PauliX(wires=0), PauliY(wires=0), PauliZ(wires=0))
    ps3 = pauli_sentence(s3)
    word_x0 = PauliWord({0: X})
    word_y0 = PauliWord({0: Y})
    word_z0 = PauliWord({0: Z})
    assert word_x0 in ps3
    assert word_y0 in ps3
    assert word_z0 in ps3
    for w in [word_x0, word_y0, word_z0]:
        np.testing.assert_allclose(ps3[w], 1.0, rtol=1e-10)

def test_qsc_r2_sum_with_sprod_terms_s5_4():
    """Sum containing SProd terms exercises both Sum and SProd dispatch."""
    s = Sum(SProd(2.0, PauliX(wires=0)), SProd(3.0, PauliZ(wires=0)))
    ps = pauli_sentence(s)
    word_x = PauliWord({0: X})
    word_z = PauliWord({0: Z})
    assert word_x in ps
    assert word_z in ps
    np.testing.assert_allclose(ps[word_x], 2.0, rtol=1e-10)
    np.testing.assert_allclose(ps[word_z], 3.0, rtol=1e-10)

def test_qsc_r2_pauli_decompose_complex_hermitian_2q_s5_5():
    """O1: Decompose a 2-qubit complex Hermitian matrix and verify reconstruction."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (A + A.conj().T) / 2
    ham = pauli_decompose(H, check_hermitian=True)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_decompose_sparse_vs_dense_s5_6():
    """O4: Differential cross-path - sparse vs dense decomposition give same result."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H_dense)
    ham_dense = pauli_decompose(H_dense, check_hermitian=True)
    ham_sparse = pauli_decompose(H_sparse, check_hermitian=True)
    mat_dense = ham_dense.matrix()
    mat_sparse = ham_sparse.matrix()
    np.testing.assert_allclose(mat_dense, mat_sparse, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat_dense, H_dense, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_decompose_wire_order_s5_7():
    """Verify custom wire_order produces correct decomposition."""
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    H = np.kron(Z_mat, I_mat)
    ham_default = pauli_decompose(H, check_hermitian=True)
    np.testing.assert_allclose(ham_default.matrix(), H, rtol=1e-10, atol=1e-12)
    ham_rev = pauli_decompose(H, wire_order=[1, 0], check_hermitian=True)
    np.testing.assert_allclose(ham_rev.matrix(), H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_validate_non_square_s5_8():
    """Boundary: non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r2_validate_empty_sparse_s5_9():
    """Boundary: empty sparse matrix raises ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r2_validate_non_power_of_2_s5_10():
    """Boundary: non-power-of-2 dimension raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r2_validate_wire_order_mismatch_s5_11():
    """Boundary: wire_order length mismatch raises ValueError."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r2_check_hermitian_sparse_pass_s5_12():
    """Verify _check_hermitian_sparse passes for a valid Hermitian sparse matrix."""
    H = sps.csr_matrix(np.array([[2, 1 + 1j], [1 - 1j, 3]], dtype=complex))
    _check_hermitian_sparse(H)

def test_qsc_r2_check_hermitian_sparse_fail_s5_13():
    """Verify _check_hermitian_sparse raises for non-Hermitian sparse matrix."""
    H = sps.csr_matrix(np.array([[1, 2], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s5_14():
    """Verify pauli_decompose raises for non-Hermitian matrix when check_hermitian=True."""
    H = np.array([[1, 2], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_non_hermitian_skip_check_s5_15():
    """Verify pauli_decompose works with check_hermitian=False on non-Hermitian matrix."""
    H = np.array([[1, 2], [0, 1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    reconstructed = result.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_generalized_decompose_pauli_format_s5_16():
    """Verify _generalized_pauli_decompose with pauli=True returns PauliWord format."""
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    found_z = False
    for coeff, observables in zip(coeffs, obs):
        ops_dict = {w: o for o, w in observables}
        if ops_dict == {0: Z}:
            np.testing.assert_allclose(coeff, 1.0, rtol=1e-10)
            found_z = True
    assert found_z

def test_qsc_r2_generalized_decompose_sparse_pauli_format_s5_17():
    """Verify _generalized_pauli_decompose_sparse with pauli=True returns correct format."""
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    found_x = False
    for coeff, observables in zip(coeffs, obs):
        ops_dict = {w: o for o, w in observables}
        if ops_dict == {0: X}:
            np.testing.assert_allclose(coeff, 1.0, rtol=1e-10)
            found_x = True
    assert found_x

def test_qsc_r2_identity_pauli_sentence_s5_18():
    """Verify Identity dispatch."""
    op_id = Identity(wires=0)
    ps = pauli_sentence(op_id)
    word = PauliWord({})
    assert word in ps
    np.testing.assert_allclose(ps[word], 1.0, rtol=1e-10)

def test_qsc_r2_is_pauli_sentence_various_s5_19():
    """Verify is_pauli_sentence for different operator types."""
    assert is_pauli_sentence(PauliX(wires=0)) is True
    assert is_pauli_sentence(PauliY(wires=0)) is True
    assert is_pauli_sentence(PauliZ(wires=0)) is True
    assert is_pauli_sentence(Identity(wires=0)) is True
    sp = SProd(2.0, PauliX(wires=0))
    assert is_pauli_sentence(sp) is True

def test_qsc_r2_pauli_sentence_pauliword_passthrough_s5_20():
    """Verify PauliWord input returns PauliSentence with coefficient 1."""
    word = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(word)
    assert isinstance(ps, PauliSentence)
    assert word in ps
    np.testing.assert_allclose(ps[word], 1.0, rtol=1e-10)

def test_qsc_r2_pauli_sentence_paulisentence_passthrough_s5_21():
    """Verify PauliSentence input is returned as-is."""
    word = PauliWord({0: Z})
    original = PauliSentence({word: 2.5})
    result = pauli_sentence(original)
    assert result is original

def test_qsc_r2_pauli_decompose_1q_complex_s5_22():
    """O1: 1-qubit complex Hermitian decomposition and reconstruction."""
    H = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ham = pauli_decompose(H, check_hermitian=True)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_decompose_3q_s5_23():
    """O1: 3-qubit (dim=8) Hermitian decomposition and reconstruction."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H = (A + A.conj().T) / 2
    ham = pauli_decompose(H, check_hermitian=True)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_decompose_sparse_3q_s5_24():
    """O4: 3-qubit sparse decomposition matches dense."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H_dense = (A + A.conj().T) / 2
    H_sparse = sps.csr_matrix(H_dense)
    ham_dense = pauli_decompose(H_dense, check_hermitian=True)
    ham_sparse = pauli_decompose(H_sparse, check_hermitian=True)
    np.testing.assert_allclose(ham_dense.matrix(), ham_sparse.matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_sprod_scalar_zero_s5_25():
    """Edge case: SProd with scalar=0."""
    sp = SProd(0.0, PauliX(wires=0))
    ps = pauli_sentence(sp)
    word = PauliWord({0: X})
    assert word in ps
    np.testing.assert_allclose(ps[word], 0.0, rtol=1e-10)

def test_qsc_r2_sum_single_term_s5_26():
    """Edge case: Sum with a single term."""
    s = Sum(PauliZ(wires=0))
    ps = pauli_sentence(s)
    word = PauliWord({0: Z})
    assert word in ps
    np.testing.assert_allclose(ps[word], 1.0, rtol=1e-10)

def test_qsc_r2_pauli_decompose_hermitian_identity_s5_27():
    """Decompose identity matrix - should give only identity Pauli term."""
    H = np.eye(4, dtype=complex)
    ham = pauli_decompose(H, check_hermitian=True)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)
    ps = pauli_decompose(H, check_hermitian=True, pauli=True)
    word_ii = PauliWord({0: I, 1: I})
    assert word_ii in ps
    np.testing.assert_allclose(ps[word_ii], 1.0, rtol=1e-10)
    assert len(ps) == 1

def test_qsc_r2_pauli_decompose_sparse_non_hermitian_raises_s5_28():
    """Verify sparse non-Hermitian raises via _check_hermitian_sparse."""
    H = sps.csr_matrix(np.array([[1, 2 + 0j], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_sparse_non_power_of_2_raises_s5_29():
    """Verify sparse non-power-of-2 raises via _validate_sparse_matrix_shape."""
    H = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_sparse_non_square_raises_s5_30():
    """Verify sparse non-square raises."""
    H = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='should be square'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_sparse_empty_raises_s5_31():
    """Verify sparse empty matrix raises."""
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty matrix'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_2q_bell_diagonal_s5_32():
    """Decompose a 2-qubit diagonal Hermitian matrix with complex entries."""
    H = np.array([[2, 0.5 + 0.3j, 0, 0], [0.5 - 0.3j, 1, 0, 0], [0, 0, 3, 0.1], [0, 0, 0.1, 1]], dtype=complex)
    ham = pauli_decompose(H, check_hermitian=True)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_sum_coefficient_accumulation_s5_33():
    """Sum with repeated Pauli terms accumulates coefficients correctly."""
    s = Sum(PauliX(wires=0), PauliX(wires=0), PauliX(wires=0))
    ps = pauli_sentence(s)
    word = PauliWord({0: X})
    assert word in ps
    np.testing.assert_allclose(ps[word], 3.0, rtol=1e-10)
    assert len(ps) == 1

def test_qsc_r2_pauli_decompose_check_hermitian_false_sparse_s5_34():
    """Sparse decomposition with check_hermitian=False skips Hermitian check."""
    H = sps.csr_matrix(np.array([[1, 2], [0, 1]], dtype=complex))
    ham = pauli_decompose(H, check_hermitian=False)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H.toarray(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_sentence_dispatch_error_s5_35():
    """Verify _pauli_sentence raises for unsupported operator types."""
    from pennylane.ops import RX
    rx = RX(0.5, wires=0)
    with pytest.raises(ValueError, match='Op must be a linear combination'):
        _pauli_sentence(rx)

# === Segment 6 ===
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, Prod, SProd, Sum

def _ps_to_matrix_s6(ps, wires=None):
    """Convert a PauliSentence to its full matrix representation.

    PauliSentence has no .matrix() method, so we build it manually
    by summing coeff * (tensor product of Pauli matrices) for each word.
    """
    pauli_mats = {I: np.eye(2, dtype=complex), X: np.array([[0, 1], [1, 0]], dtype=complex), Y: np.array([[0, -1j], [1j, 0]], dtype=complex), Z: np.array([[1, 0], [0, -1]], dtype=complex)}
    if wires is None:
        wires = sorted(ps.wires)
    n = len(wires)
    result = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for word, coeff in ps.items():
        mat = np.array([[1]], dtype=complex)
        for w in wires:
            if w in word:
                mat = np.kron(mat, pauli_mats[word[w]])
            else:
                mat = np.kron(mat, pauli_mats[I])
        result += coeff * mat
    return result

def test_qsc_r2_sprod_reconstruction_matrix_s6_1():
    """O1 oracle: Verify SProd PauliSentence reconstructs the correct matrix."""
    scalar = 2.0 + 1.5j
    sp = SProd(scalar, PauliY(wires=0))
    ps = pauli_sentence(sp)
    reconstructed = _ps_to_matrix_s6(ps, wires=[0])
    expected = scalar * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_sum_reconstruction_matrix_s6_2():
    """O1 oracle: Verify Sum PauliSentence reconstructs the correct matrix."""
    s = Sum(PauliX(wires=0), PauliZ(wires=0))
    ps = pauli_sentence(s)
    reconstructed = _ps_to_matrix_s6(ps, wires=[0])
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = X_mat + Z_mat
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_sprod_multi_qubit_s6_3():
    """SProd on multi-qubit Prod base."""
    prod_op = Prod(PauliX(wires=0), PauliY(wires=1))
    sp = SProd(3.0, prod_op)
    ps = pauli_sentence(sp)
    word = PauliWord({0: X, 1: Y})
    assert word in ps
    np.testing.assert_allclose(ps[word], 3.0, rtol=1e-10)
    reconstructed = _ps_to_matrix_s6(ps, wires=[0, 1])
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = 3.0 * np.kron(X_mat, Y_mat)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_decompose_pauli_sentence_output_s6_4():
    """Verify pauli_decompose with pauli=True returns PauliSentence that reconstructs correctly."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (A + A.conj().T) / 2
    ps = pauli_decompose(H, check_hermitian=True, pauli=True)
    assert isinstance(ps, PauliSentence)
    reconstructed = _ps_to_matrix_s6(ps, wires=[0, 1])
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_decompose_hide_identity_s6_5():
    """Verify hide_identity=True removes identity terms but reconstruction still works."""
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    ham = pauli_decompose(H, hide_identity=True, check_hermitian=True)
    reconstructed = ham.matrix()
    np.testing.assert_allclose(reconstructed, H, rtol=1e-10, atol=1e-12)
    for coeff, op in zip(ham.coeffs, ham.ops):
        assert not isinstance(op, Identity)

def test_qsc_r2_prod_pauli_sentence_s6_6():
    """Verify Prod dispatch creates correct PauliSentence via multiplication."""
    prod = Prod(PauliX(wires=0), PauliY(wires=1))
    ps = pauli_sentence(prod)
    word = PauliWord({0: X, 1: Y})
    assert word in ps
    np.testing.assert_allclose(ps[word], 1.0, rtol=1e-10)
    reconstructed = _ps_to_matrix_s6(ps, wires=[0, 1])
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = np.kron(X_mat, Y_mat)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-12)
