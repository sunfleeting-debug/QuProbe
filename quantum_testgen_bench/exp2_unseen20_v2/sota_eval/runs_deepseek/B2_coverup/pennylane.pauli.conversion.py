# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane import math
from pennylane.pauli.conversion import pauli_decompose, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord

def test_pauli_decompose_sparse_returns_hamiltonian_s0_1():
    """Sparse input path (lines 525-564) returning a LinearCombination/Hamiltonian."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    res = pauli_decompose(H)
    assert isinstance(res, qp.Hamiltonian)
    assert math.allclose(res.coeffs, [1.0])
    assert res.operands[0].base == qp.Z(0) @ qp.Z(1)

def test_pauli_decompose_sparse_pauli_true_s0_2():
    """Sparse input with pauli=True returns a PauliSentence (lines 555-561)."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert math.allclose(res[PauliWord({0: 'Z', 1: 'Z'})], 1.0)

def test_pauli_decompose_sparse_hide_identity_s0_3():
    """Sparse path with hide_identity=True."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    res = pauli_decompose(H, hide_identity=True, pauli=True)
    assert isinstance(res, PauliSentence)
    assert PauliWord({0: 'Z', 1: 'Z'}) in res

def test_pauli_decompose_sparse_wire_order_s0_4():
    """Sparse path with custom wire_order."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    res = pauli_decompose(H, wire_order=['a', 'b'], pauli=True)
    assert PauliWord({'a': 'Z', 'b': 'Z'}) in res

def test_pauli_decompose_sparse_check_hermitian_false_s0_5():
    """Sparse path with check_hermitian=False skips hermitian check (line 552 branch)."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    res = pauli_decompose(H, check_hermitian=False)
    assert isinstance(res, qp.Hamiltonian)

def test_pauli_decompose_sparse_not_hermitian_raises_s0_6():
    """Sparse non-Hermitian matrix raises ValueError (line 540)."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
    H[0, 1] = 1j
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_dense_not_hermitian_raises_s0_7():
    """Dense non-Hermitian matrix raises ValueError (line 542-543)."""
    H = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
    H[0, 1] = 1j
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_dense_wrong_shape_raises_s0_8():
    """Dense matrix with non-power-of-two shape raises ValueError (line 535-536)."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='shape'):
        pauli_decompose(H)

def test_pauli_decompose_dense_returns_hamiltonian_s0_9():
    """Dense path returning Hamiltonian (lines 563-564)."""
    H = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
    res = pauli_decompose(H)
    assert isinstance(res, qp.Hamiltonian)
    assert math.allclose(res.coeffs, [1.0])

def test_pauli_decompose_dense_pauli_true_s0_10():
    """Dense path with pauli=True returns PauliSentence (lines 555-561)."""
    H = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert math.allclose(res[PauliWord({0: 'Z', 1: 'Z'})], 1.0)

def test_validate_sparse_matrix_shape_empty_s0_11():
    """Empty sparse matrix raises ValueError (line 528-529)."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_validate_sparse_matrix_shape_not_square_s0_12():
    """Non-square sparse matrix raises ValueError."""
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_validate_sparse_matrix_shape_not_power_of_two_s0_13():
    """Non-power-of-two sparse matrix raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_pauli_decompose_sparse_empty_raises_s0_14():
    """Empty sparse matrix through pauli_decompose raises ValueError."""
    H = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H)

def test_pauli_decompose_sparse_not_square_raises_s0_15():
    """Non-square sparse matrix through pauli_decompose raises ValueError."""
    H = sps.csr_matrix((2, 4))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H)

def test_pauli_decompose_sparse_not_power_of_two_raises_s0_16():
    """Non-power-of-two sparse matrix through pauli_decompose raises ValueError."""
    H = sps.csr_matrix((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_check_hermitian_sparse_hermitian_s0_17():
    """Hermitian sparse matrix passes (no raise)."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
    _check_hermitian_sparse(H)

def test_check_hermitian_sparse_not_hermitian_s0_18():
    """Non-Hermitian sparse matrix raises ValueError."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
    H[0, 1] = 1j
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_check_hermitian_sparse_no_getH_s0_19():
    """Sparse matrix without getH attribute uses transpose().conjugate() branch."""

    class NoGetH:
        """Sparse-like wrapper lacking getH, delegating to an inner sparse matrix."""

        def __init__(self, mat):
            self._mat = mat

        def __sub__(self, other):
            return self._mat - other._mat

        def transpose(self):
            return NoGetH(self._mat.transpose())

        def conjugate(self):
            return NoGetH(self._mat.conjugate())
    mat = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=complex)
    obj = NoGetH(mat)
    _check_hermitian_sparse(obj)

def test_generalized_pauli_decompose_sparse_basic_s0_20():
    """Sparse decomposition returns coeffs and terms."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    coeffs, terms = _generalized_pauli_decompose_sparse(H, wire_order=[0, 1])
    assert math.allclose(coeffs, [1.0])
    assert terms[0] == qp.Z(0) @ qp.Z(1)

def test_generalized_pauli_decompose_sparse_pauli_true_s0_21():
    """Sparse decomposition with pauli=True returns (char, wire) pairs."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    coeffs, terms = _generalized_pauli_decompose_sparse(H, wire_order=[0, 1], pauli=True)
    assert math.allclose(coeffs, [1.0])
    assert terms[0] == [('Z', 0), ('Z', 1)]

def test_generalized_pauli_decompose_sparse_padding_s0_22():
    """Sparse decomposition with padding for non-power-of-two matrix."""
    H = sps.csr_matrix(np.eye(3))
    coeffs, terms = _generalized_pauli_decompose_sparse(H, padding=True)
    assert len(coeffs) == len(terms)
    assert len(coeffs) > 0

def test_generalized_pauli_decompose_sparse_empty_padding_s0_23():
    """Sparse decomposition of empty matrix with padding (max_dim == 0 branch)."""
    H = sps.csr_matrix((0, 0))
    coeffs, terms = _generalized_pauli_decompose_sparse(H, padding=True)
    assert len(coeffs) == len(terms)

def test_generalized_pauli_decompose_sparse_hide_identity_s0_24():
    """Sparse decomposition with hide_identity=True."""
    H = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    coeffs, terms = _generalized_pauli_decompose_sparse(H, wire_order=[0, 1], hide_identity=True)
    assert math.allclose(coeffs, [1.0])
    assert terms[0] == qp.Z(0) @ qp.Z(1)

def test_pauli_decompose_sparse_roundtrip_s0_25():
    """Verify sparse decomposition reconstructs the original matrix."""
    H = sps.csr_matrix([[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]])
    res = pauli_decompose(H)
    reconstructed = qp.matrix(res)
    assert math.allclose(reconstructed, H.toarray())

# === Segment 1 ===
import pytest
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord

def test_pauli_sentence_from_pauli_word_s1_1():
    """Test that a PauliWord is converted to a PauliSentence with coefficient 1.0 (line 580-581)."""
    pw = PauliWord({0: 'X', 1: 'Y'})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({pw: 1.0})

def test_pauli_sentence_from_pauli_sentence_s1_2():
    """Test that a PauliSentence is returned unchanged (line 583-584)."""
    ps = PauliSentence({PauliWord({0: 'X'}): 0.5, PauliWord({1: 'Z'}): 2.0})
    result = pauli_sentence(ps)
    assert result is ps

def test_pauli_sentence_from_op_with_pauli_rep_s1_3():
    """Test that an operator with a pauli_rep returns that rep (line 586-587)."""
    from pennylane.operation import Operator

    class DummyOp(Operator):
        num_wires = 1

        def __init__(self):
            super().__init__(0)
            self._pauli_rep = PauliSentence({PauliWord({0: 'X'}): 1.0})

        @property
        def pauli_rep(self):
            return self._pauli_rep
    op = DummyOp()
    result = pauli_sentence(op)
    assert result is op.pauli_rep

def test_pauli_sentence_fallback_s1_4(monkeypatch):
    """Test the fallback path calling _pauli_sentence (line 589)."""
    import pennylane.pauli.conversion as conversion
    sentinel = PauliSentence({PauliWord({0: 'Z'}): 3.0})
    calls = []

    def fake_pauli_sentence(op):
        calls.append(op)
        return sentinel
    monkeypatch.setattr(conversion, '_pauli_sentence', fake_pauli_sentence)

    class NoRepOp:
        pauli_rep = None
    op = NoRepOp()
    result = pauli_sentence(op)
    assert result is sentinel
    assert calls == [op]

# === Segment 2 ===
import pytest
from pennylane.pauli.conversion import is_pauli_sentence
from pennylane.pauli import PauliWord, PauliSentence

def test_is_pauli_sentence_true_for_pauli_sentence_s2_1():
    """is_pauli_sentence returns True when op.pauli_rep is not None."""
    ps = PauliSentence({PauliWord({0: 'X', 1: 'Y'}): 1.0})
    assert ps.pauli_rep is not None
    assert is_pauli_sentence(ps) is True

def test_is_pauli_sentence_true_for_operator_with_pauli_rep_s2_2():
    """is_pauli_sentence returns True for an operator whose pauli_rep is set."""
    op = PauliWord({0: 'X'})
    assert op.pauli_rep is not None
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_false_when_pauli_rep_is_none_s2_3():
    """is_pauli_sentence returns False when op.pauli_rep is None."""

    class NoPauliRep:
        pauli_rep = None
    op = NoPauliRep()
    assert op.pauli_rep is None
    assert is_pauli_sentence(op) is False

def test_is_pauli_sentence_false_for_plain_object_s2_4(monkeypatch):
    """is_pauli_sentence returns False for an object with pauli_rep None."""
    import pennylane.pauli.conversion as conversion

    class Dummy:
        pauli_rep = None
    dummy = Dummy()
    assert conversion.is_pauli_sentence(dummy) is False
    assert dummy.pauli_rep is None

# === Segment 3 ===
import pytest
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs

def test_non_square_matrix_raises_s3_1():
    """Line 51: non-square shape raises ValueError."""
    with pytest.raises(ValueError, match='should be square'):
        _validate_and_normalize_decomposition_inputs((2, 3))

def test_empty_sparse_matrix_raises_s3_2():
    """Lines 56-57: empty sparse matrix raises ValueError."""
    with pytest.raises(ValueError, match='empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_non_power_of_two_raises_s3_3():
    """Lines 58-61: dimension not a power of 2 raises ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_incompatible_wire_order_raises_s3_4():
    """Lines 67-68: wire_order length mismatch raises ValueError."""
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_valid_inputs_normalize_wire_order_s3_5():
    """Happy path: valid square power-of-2 shape with no wire_order."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_valid_inputs_with_wire_order_s3_6():
    """Happy path: valid shape with matching wire_order is preserved."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert num_qubits == 3
    assert wire_order == ['a', 'b', 'c']

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _check_hermitian_sparse

class _FakeDiff:
    """Fake sparse diff object that has no 'nnz' attribute."""

    def __init__(self, data):
        self.data = np.array(data)

    def eliminate_zeros(self):
        return self

    def count_nonzero(self):
        return int(np.count_nonzero(self.data))

class _FakeSparse:
    """Fake sparse matrix whose subtraction yields a diff without 'nnz'."""

    def __init__(self, data):
        self.data = np.array(data)

    def getH(self):
        return self

    def __sub__(self, other):
        return _FakeDiff(self.data)

def test_check_hermitian_sparse_no_nnz_attribute_and_small_diff_s4_1():
    H = _FakeSparse([1e-12, -1e-12, 0.0])
    assert not hasattr(H - H.getH(), 'nnz')
    result = _check_hermitian_sparse(H)
    assert result is None

def test_check_hermitian_sparse_no_nnz_attribute_raises_when_not_hermitian_s4_2():
    H = _FakeSparse([1.0, 0.0])
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

# === Segment 5 ===
import pytest
from pennylane.ops import Hadamard, LinearCombination, PauliX, PauliY
from pennylane.pauli.conversion import _pauli_sentence, pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord

def test_pauli_sentence_linear_combination_valid_s5_1():
    """Test that _pauli_sentence returns the pauli_rep for a LinearCombination of Pauli ops (line 644)."""
    op = LinearCombination([1.0, 2.0], [PauliX(0), PauliY(1)])
    result = _pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): 2.0})
    assert result == op.pauli_rep

def test_pauli_sentence_linear_combination_invalid_s5_2():
    """Test that _pauli_sentence raises ValueError for a LinearCombination with non-Pauli ops (lines 641-642)."""
    op = LinearCombination([1.0, 2.0], [PauliX(0), Hadamard(1)])
    assert op.pauli_rep is None
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        _pauli_sentence(op)

def test_pauli_sentence_linear_combination_invalid_via_public_s5_3():
    """Test the error branch through the public pauli_sentence (falls through to _pauli_sentence)."""
    op = LinearCombination([1.0, 2.0], [PauliX(0), Hadamard(1)])
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

# === Segment 6 ===
import pytest
from pennylane.pauli.conversion import pauli_sentence, _pauli_sentence

def test_pauli_sentence_raises_for_unsupported_op_s6_1():
    """Line 602: the singledispatch fallback raises ValueError for unsupported ops."""

    class UnsupportedOp:
        pauli_rep = None
    op = UnsupportedOp()
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        _pauli_sentence(op)
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

# === Segment 7 ===
import pytest
from pennylane.ops import PauliX
from pennylane.pauli.conversion import _pauli_sentence, pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, X

def test_pauli_sentence_paulix_dispatch_direct_s7_1():
    """Calling _pauli_sentence directly on a PauliX executes the registered
    singledispatch branch (line 607) and returns the expected PauliSentence."""
    op = PauliX(0)
    result = _pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 1.0})
    assert result == expected
    assert result[PauliWord({0: X})] == 1.0

def test_pauli_sentence_paulix_dispatch_via_public_s7_2(monkeypatch):
    """Force PauliX.pauli_rep to be None so the public pauli_sentence function
    falls through to _pauli_sentence, executing the registered PauliX branch."""
    op = PauliX(1)
    monkeypatch.setattr(type(op), 'pauli_rep', None, raising=False)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({1: X}): 1.0})
    assert result == expected
    assert result[PauliWord({1: X})] == 1.0

# === Segment 8 ===
import pytest
from pennylane.ops import PauliY
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, Y

def test_pauli_sentence_pauli_y_dispatch_s8_1(monkeypatch):
    """Executes the PauliY singledispatch handler (line 612) by forcing
    pauli_rep to be None so pauli_sentence falls through to _pauli_sentence."""
    op = PauliY(0)
    monkeypatch.setattr(type(op), 'pauli_rep', None, raising=False)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({0: Y}): 1.0})
    assert result[PauliWord({0: Y})] == 1.0

def test_pauli_sentence_pauli_y_dispatch_wire_s8_2(monkeypatch):
    """Same dispatch handler with a non-zero wire to verify wire mapping."""
    op = PauliY(3)
    monkeypatch.setattr(type(op), 'pauli_rep', None, raising=False)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({3: Y}): 1.0})
    assert list(result.keys()) == [PauliWord({3: Y})]

# === Segment 9 ===
import pytest
from pennylane.ops import PauliZ
from pennylane.pauli.conversion import _pauli_sentence, pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, Z

def test_pauli_sentence_pauli_z_dispatch_s9_1():
    """Test that _pauli_sentence dispatches PauliZ to the registered implementation (line 617)."""
    op = PauliZ(0)
    result = _pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({0: Z}): 1.0})
    assert len(result) == 1
    assert result[PauliWord({0: Z})] == 1.0

def test_pauli_sentence_pauli_z_dispatch_multiple_wires_s9_2():
    """Test the PauliZ dispatch uses the first wire of the operator."""
    op = PauliZ(3)
    result = _pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({3: Z}): 1.0})
    assert result[PauliWord({3: Z})] == 1.0

def test_pauli_sentence_pauli_z_via_public_api_s9_3(monkeypatch):
    """Test that pauli_sentence reaches the PauliZ dispatch when pauli_rep is None."""
    op = PauliZ(0)
    monkeypatch.setattr(type(op), 'pauli_rep', None, raising=False)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({0: Z}): 1.0})
    assert result[PauliWord({0: Z})] == 1.0

# === Segment 10 ===
import pytest
from pennylane.ops import Identity
from pennylane.pauli.conversion import pauli_sentence, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord

def test_pauli_sentence_identity_dispatch_s10_1():
    """Test that pauli_sentence on an Identity op executes the registered
    Identity handler (line 622) and returns the expected PauliSentence."""
    op = Identity(wires=0)
    result = _pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({}): 1.0})
    assert len(result) == 1
    assert result[PauliWord({})] == 1.0

def test_pauli_sentence_identity_public_api_s10_2():
    """Test the public pauli_sentence API on an Identity op, which should
    route through the Identity handler and produce the identity PauliSentence."""
    op = Identity(wires=0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({}): 1.0})
    assert result[PauliWord({})] == 1.0

def test_pauli_sentence_identity_no_wires_s10_3():
    """Test the Identity handler with an Identity op that has no wires,
    ensuring the empty PauliWord mapping is produced."""
    op = Identity()
    result = _pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result == PauliSentence({PauliWord({}): 1.0})
    assert result[PauliWord({})] == 1.0
