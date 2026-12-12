# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence

class TestPauliDecompose:
    """Tests for pauli_decompose."""

    def test_identity_matrix(self):
        """Test decomposition of the identity matrix."""
        H = np.eye(2)
        res = pauli_decompose(H)
        assert isinstance(res, qp.Hamiltonian)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.Identity(0)]))

    def test_pauli_x_matrix(self):
        """Test decomposition of the Pauli X matrix."""
        H = np.array([[0, 1], [1, 0]])
        res = pauli_decompose(H)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliX(0)]))

    def test_pauli_y_matrix(self):
        """Test decomposition of the Pauli Y matrix."""
        H = np.array([[0, -1j], [1j, 0]])
        res = pauli_decompose(H)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliY(0)]))

    def test_pauli_z_matrix(self):
        """Test decomposition of the Pauli Z matrix."""
        H = np.array([[1, 0], [0, -1]])
        res = pauli_decompose(H)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliZ(0)]))

    def test_two_qubit_matrix(self):
        """Test decomposition of a two-qubit matrix."""
        H = np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]]))
        res = pauli_decompose(H)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliX(0) @ qp.PauliZ(1)]))

    def test_pauli_true_returns_pauli_sentence(self):
        """Test that pauli=True returns a PauliSentence."""
        H = np.array([[0, 1], [1, 0]])
        res = pauli_decompose(H, pauli=True)
        assert isinstance(res, PauliSentence)
        assert res == PauliSentence({PauliWord({0: 'X'}): 1.0})

    def test_hide_identity(self):
        """Test hide_identity removes identity factors from multi-qubit terms."""
        H = np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
        res = pauli_decompose(H, hide_identity=True)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliX(0)]))

    def test_wire_order(self):
        """Test wire_order is respected."""
        H = np.array([[0, 1], [1, 0]])
        res = pauli_decompose(H, wire_order=['a'])
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliX('a')]))

    def test_non_hermitian_raises(self):
        """Test that a non-Hermitian matrix raises an error."""
        H = np.array([[0, 1], [0, 0]])
        with pytest.raises(ValueError, match='not Hermitian'):
            pauli_decompose(H)

    def test_non_square_raises(self):
        """Test that a non-square matrix raises an error."""
        H = np.array([[0, 1, 0], [1, 0, 0]])
        with pytest.raises(ValueError):
            pauli_decompose(H)

    def test_non_power_of_two_raises(self):
        """Test that a non-power-of-two dimension raises an error."""
        H = np.eye(3)
        with pytest.raises(ValueError):
            pauli_decompose(H)

    def test_sparse_matrix(self):
        """Test decomposition of a sparse matrix."""
        H = sps.csr_matrix(np.array([[0, 1], [1, 0]]))
        res = pauli_decompose(H)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliX(0)]))

    def test_sparse_pauli_true(self):
        """Test sparse decomposition with pauli=True."""
        H = sps.csr_matrix(np.array([[1, 0], [0, -1]]))
        res = pauli_decompose(H, pauli=True)
        assert isinstance(res, PauliSentence)
        assert res == PauliSentence({PauliWord({0: 'Z'}): 1.0})

    def test_sparse_non_hermitian_raises(self):
        """Test that a non-Hermitian sparse matrix raises an error."""
        H = sps.csr_matrix(np.array([[0, 1], [0, 0]]))
        with pytest.raises(ValueError, match='not Hermitian'):
            pauli_decompose(H)

    def test_check_hermitian_false(self):
        """Test that check_hermitian=False skips the check."""
        H = np.array([[0, 1], [0, 0]])
        res = pauli_decompose(H, check_hermitian=False)
        assert isinstance(res, qp.Hamiltonian)

    def test_identity_only_hidden(self):
        """Test hide_identity with a matrix that is a multiple of identity."""
        H = 2.0 * np.eye(2)
        res = pauli_decompose(H, hide_identity=True)
        assert qp.equal(res, qp.Hamiltonian([2.0], [qp.Identity(0)]))

    def test_three_qubit_decomposition(self):
        """Test decomposition of a three-qubit matrix."""
        H = np.kron(np.kron(np.array([[0, 1], [1, 0]]), np.eye(2)), np.array([[1, 0], [0, -1]]))
        res = pauli_decompose(H)
        assert qp.equal(res, qp.Hamiltonian([1.0], [qp.PauliX(0) @ qp.PauliZ(2)]))

class TestPauliSentence:
    """Tests for pauli_sentence."""

    def test_pauli_word(self):
        """Test conversion of a PauliWord."""
        pw = PauliWord({0: 'X', 1: 'Z'})
        res = pauli_sentence(pw)
        assert res == PauliSentence({pw: 1.0})

    def test_pauli_sentence_passthrough(self):
        """Test that a PauliSentence is returned unchanged."""
        ps = PauliSentence({PauliWord({0: 'X'}): 1.0})
        res = pauli_sentence(ps)
        assert res is ps

    def test_pauli_x(self):
        """Test conversion of a PauliX operator."""
        op = qp.PauliX(0)
        res = pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: 'X'}): 1.0})

    def test_pauli_y(self):
        """Test conversion of a PauliY operator."""
        op = qp.PauliY(1)
        res = pauli_sentence(op)
        assert res == PauliSentence({PauliWord({1: 'Y'}): 1.0})

    def test_pauli_z(self):
        """Test conversion of a PauliZ operator."""
        op = qp.PauliZ(2)
        res = pauli_sentence(op)
        assert res == PauliSentence({PauliWord({2: 'Z'}): 1.0})

    def test_identity(self):
        """Test conversion of an Identity operator."""
        op = qp.Identity(0)
        res = pauli_sentence(op)
        assert res == PauliSentence({PauliWord({}): 1.0})

    def test_prod(self):
        """Test conversion of a Prod operator."""
        op = qp.PauliX(0) @ qp.PauliZ(1)
        res = pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 1.0})

    def test_sprod(self):
        """Test conversion of an SProd operator."""
        op = 2.0 * qp.PauliX(0)
        res = pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: 'X'}): 2.0})

    def test_sum(self):
        """Test conversion of a Sum operator."""
        op = qp.PauliX(0) + qp.PauliZ(1)
        res = pauli_sentence(op)
        expected = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 1.0})
        assert res == expected

    def test_hamiltonian(self):
        """Test conversion of a Hamiltonian."""
        H = qp.Hamiltonian([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
        res = pauli_sentence(H)
        expected = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0})
        assert res == expected

    def test_invalid_operator_raises(self):
        """Test that an invalid operator raises an error."""
        op = qp.Hadamard(0)
        with pytest.raises(ValueError):
            pauli_sentence(op)

    def test_linear_combination_non_pauli_raises(self):
        """Test that a LinearCombination with non-Pauli ops raises."""
        op = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError):
            pauli_sentence(op)

class TestIsPauliSentence:
    """Tests for is_pauli_sentence."""

    def test_pauli_x(self):
        """Test that a PauliX is a Pauli sentence."""
        assert is_pauli_sentence(qp.PauliX(0))

    def test_pauli_z(self):
        """Test that a PauliZ is a Pauli sentence."""
        assert is_pauli_sentence(qp.PauliZ(0))

    def test_prod(self):
        """Test that a Prod of Paulis is a Pauli sentence."""
        assert is_pauli_sentence(qp.PauliX(0) @ qp.PauliZ(1))

    def test_sum(self):
        """Test that a Sum of Paulis is a Pauli sentence."""
        assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1))

    def test_hamiltonian(self):
        """Test that a Hamiltonian of Paulis is a Pauli sentence."""
        H = qp.Hamiltonian([1.0], [qp.PauliX(0)])
        assert is_pauli_sentence(H)

    def test_hadamard_not_pauli_sentence(self):
        """Test that a Hadamard is not a Pauli sentence."""
        assert not is_pauli_sentence(qp.Hadamard(0))

    def test_identity(self):
        """Test that an Identity is a Pauli sentence."""
        assert is_pauli_sentence(qp.Identity(0))
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

class TestValidateAndNormalize:

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match='should be square'):
            _validate_and_normalize_decomposition_inputs((2, 4))

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match='empty matrix'):
            _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match='power of 2'):
            _validate_and_normalize_decomposition_inputs((3, 3))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match='not compatible'):
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

    def test_default_wire_order(self):
        n, wires = _validate_and_normalize_decomposition_inputs((8, 8))
        assert n == 3
        assert list(wires) == [0, 1, 2]

    def test_explicit_wire_order(self):
        n, wires = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
        assert n == 2
        assert wires == ['a', 'b']

class TestValidateSparseShape:

    def test_empty_raises(self):
        with pytest.raises(ValueError, match='empty matrix'):
            _validate_sparse_matrix_shape((0, 0))

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match='should be square'):
            _validate_sparse_matrix_shape((2, 4))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match='power of 2'):
            _validate_sparse_matrix_shape((6, 6))

    def test_valid(self):
        _validate_sparse_matrix_shape((4, 4))

class TestCheckHermitianSparse:

    def test_non_hermitian_raises(self):
        H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match='not Hermitian'):
            _check_hermitian_sparse(H)

    def test_hermitian_ok(self):
        H = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
        _check_hermitian_sparse(H)

class TestGeneralizedPauliDecompose:

    def test_identity_hide_identity(self):
        mat = np.eye(2)
        coeffs, obs = _generalized_pauli_decompose(mat, hide_identity=True)
        assert len(coeffs) == 1
        assert np.allclose(coeffs[0], 1.0)

    def test_identity_keep(self):
        mat = np.eye(2)
        coeffs, obs = _generalized_pauli_decompose(mat, hide_identity=False)
        assert len(coeffs) == 1
        assert np.allclose(coeffs[0], 1.0)

    def test_pauli_flag_returns_wire_tuples(self):
        mat = np.array([[0, 1], [1, 0]])
        coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
        assert len(coeffs) == 1
        assert obs[0] == [('X', 0)]

    def test_padding_rectangular(self):
        mat = np.array([[1, 0, 0], [0, 1, 0]])
        coeffs, obs = _generalized_pauli_decompose(mat, padding=True)
        assert len(coeffs) > 0

    def test_non_power_of_two_no_padding_raises(self):
        mat = np.eye(3)
        with pytest.raises(ValueError, match='power of 2'):
            _generalized_pauli_decompose(mat, padding=False)

    def test_wire_order(self):
        mat = np.array([[0, 1], [1, 0]])
        coeffs, obs = _generalized_pauli_decompose(mat, wire_order=['w0'], pauli=True)
        assert obs[0] == [('X', 'w0')]

class TestGeneralizedPauliDecomposeSparse:

    def test_identity_hide(self):
        mat = sps.eye(2, format='csr')
        coeffs, obs = _generalized_pauli_decompose_sparse(mat, hide_identity=True)
        assert len(coeffs) == 1
        assert np.allclose(coeffs[0], 1.0)

    def test_identity_keep(self):
        mat = sps.eye(2, format='csr')
        coeffs, obs = _generalized_pauli_decompose_sparse(mat, hide_identity=False)
        assert len(coeffs) == 1
        assert np.allclose(coeffs[0], 1.0)

    def test_pauli_flag(self):
        mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
        coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
        assert len(coeffs) == 1
        assert obs[0] == [('X', 0)]

    def test_padding_rectangular(self):
        mat = sps.csr_matrix(np.array([[1, 0, 0], [0, 1, 0]], dtype=complex))
        coeffs, obs = _generalized_pauli_decompose_sparse(mat, padding=True)
        assert len(coeffs) > 0

    def test_zero_matrix_returns_empty(self):
        mat = sps.csr_matrix((2, 2), dtype=complex)
        coeffs, obs = _generalized_pauli_decompose_sparse(mat)
        assert len(coeffs) == 0

    def test_zero_matrix_padding(self):
        mat = sps.csr_matrix((0, 0), dtype=complex)
        coeffs, obs = _generalized_pauli_decompose_sparse(mat, padding=True)
        assert len(coeffs) == 0

class TestPauliDecompose_s1:

    def test_non_hermitian_raises(self):
        mat = np.array([[0, 1], [0, 0]], dtype=complex)
        with pytest.raises(ValueError, match='not Hermitian'):
            pauli_decompose(mat)

    def test_check_hermitian_false_skips(self):
        mat = np.array([[0, 1], [0, 0]], dtype=complex)
        res = pauli_decompose(mat, check_hermitian=False)
        assert res is not None

    def test_pauli_true_returns_pauli_sentence(self):
        mat = np.array([[0, 1], [1, 0]])
        res = pauli_decompose(mat, pauli=True)
        assert isinstance(res, PauliSentence)

    def test_pauli_false_returns_hamiltonian(self):
        mat = np.array([[0, 1], [1, 0]])
        res = pauli_decompose(mat, pauli=False)
        assert isinstance(res, qp.Hamiltonian)

    def test_sparse_input(self):
        mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
        res = pauli_decompose(mat, pauli=True)
        assert isinstance(res, PauliSentence)

    def test_sparse_non_hermitian_raises(self):
        mat = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        with pytest.raises(ValueError, match='not Hermitian'):
            pauli_decompose(mat)

    def test_hide_identity(self):
        mat = np.eye(2)
        res = pauli_decompose(mat, hide_identity=True, pauli=True)
        assert len(res) == 1

    def test_wire_order(self):
        mat = np.array([[0, 1], [1, 0]])
        res = pauli_decompose(mat, wire_order=['a'], pauli=True)
        assert PauliWord({'a': 'X'}) in res

class TestPauliSentence_s1:

    def test_pauli_word_input(self):
        pw = PauliWord({0: 'X'})
        res = pauli_sentence(pw)
        assert isinstance(res, PauliSentence)
        assert res[pw] == 1.0

    def test_pauli_sentence_input(self):
        ps = PauliSentence({PauliWord({0: 'X'}): 1.0})
        assert pauli_sentence(ps) is ps

    def test_pauli_rep_shortcut(self):
        op = qp.PauliX(0)
        res = pauli_sentence(op)
        assert isinstance(res, PauliSentence)

    def test_unsupported_op_raises(self):
        op = qp.Hadamard(0)
        with pytest.raises(ValueError, match='linear combination of Pauli operators'):
            pauli_sentence(op)

class TestIsPauliSentence_s1:

    def test_true_for_pauli_op(self):
        assert is_pauli_sentence(qp.PauliX(0))

    def test_false_for_non_pauli(self):
        assert not is_pauli_sentence(qp.Hadamard(0))

class TestPrivatePauliSentenceDispatch:

    def test_pauli_x(self):
        res = _pauli_sentence(qp.PauliX(0))
        assert res == PauliSentence({PauliWord({0: 'X'}): 1.0})

    def test_pauli_y(self):
        res = _pauli_sentence(qp.PauliY(1))
        assert res == PauliSentence({PauliWord({1: 'Y'}): 1.0})

    def test_pauli_z(self):
        res = _pauli_sentence(qp.PauliZ(2))
        assert res == PauliSentence({PauliWord({2: 'Z'}): 1.0})

    def test_identity(self):
        res = _pauli_sentence(qp.Identity(0))
        assert res == PauliSentence({PauliWord({}): 1.0})

    def test_prod(self):
        op = qp.prod(qp.PauliX(0), qp.PauliZ(1))
        res = _pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 1.0})

    def test_sprod(self):
        op = 2.0 * qp.PauliX(0)
        res = _pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: 'X'}): 2.0})

    def test_sum(self):
        op = qp.PauliX(0) + qp.PauliZ(1)
        res = _pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 1.0})

    def test_linear_combination_valid(self):
        op = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
        res = _pauli_sentence(op)
        assert res == PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0})

    def test_linear_combination_invalid_raises(self):
        op = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError, match='linear combination of Pauli operators'):
            _pauli_sentence(op)

    def test_unsupported_raises(self):
        with pytest.raises(ValueError, match='linear combination of Pauli operators'):
            _pauli_sentence(qp.Hadamard(0))
import pytest
import pennylane as qp
from pennylane.pauli import PauliWord, PauliSentence
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_rep_shortcut_returns_same_object_s1_1_s0_1_s0_1():
    op = qp.PauliX(0)
    ps = op.pauli_rep
    assert ps is not None
    res = pauli_sentence(op)
    assert res is ps
import numpy as np
import pytest
import scipy.sparse as sp
from pennylane.pauli.conversion import _check_hermitian_sparse

def test_check_hermitian_sparse_raises_for_non_hermitian_s1_1_s0_2():
    H = sp.csr_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1e-12], [0.0, 0.0, 1.0]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_check_hermitian_sparse_passes_for_hermitian_s1_2_s0_3():
    H = sp.csr_matrix(np.array([[1.0, 2.0 + 1j], [2.0 - 1j, 3.0]]))
    _check_hermitian_sparse(H)

# === Segment 1 ===
import pytest
import pennylane as qp
from pennylane.pauli import PauliWord, PauliSentence
from pennylane.pauli.conversion import _pauli_sentence

def test_sum_does_not_mutate_original_term_pauli_sentence_s1_1():
    """The mutated version multiplies each term's PauliSentence by 1.0.

    PauliSentence.__mul__ returns a NEW object, so the original term's
    pauli_rep should be untouched. But more importantly, we can detect the
    mutation by checking that the returned PauliSentence's internal
    coefficient objects are the SAME objects as those in the term's
    pauli_rep (identity preservation), which the original code guarantees
    via direct `+=` of the term's PauliSentence.
    """
    x = qp.PauliX(0)
    z = qp.PauliZ(1)
    op = x + z
    res = _pauli_sentence(op)
    x_coeff_orig = _pauli_sentence(x)[PauliWord({0: 'X'})]
    z_coeff_orig = _pauli_sentence(z)[PauliWord({1: 'Z'})]
    assert res[PauliWord({0: 'X'})] is x_coeff_orig
    assert res[PauliWord({1: 'Z'})] is z_coeff_orig

def test_sum_coefficient_identity_preserved_s1_2():
    """Directly verify that the coefficient objects in the result are the
    same objects as those stored in each term's pauli_rep."""
    x = qp.PauliX(0)
    z = qp.PauliZ(1)
    op = x + z
    res = _pauli_sentence(op)
    x_ps = _pauli_sentence(x)
    z_ps = _pauli_sentence(z)
    x_key = PauliWord({0: 'X'})
    z_key = PauliWord({1: 'Z'})
    assert res[x_key] is x_ps[x_key]
    assert res[z_key] is z_ps[z_key]
