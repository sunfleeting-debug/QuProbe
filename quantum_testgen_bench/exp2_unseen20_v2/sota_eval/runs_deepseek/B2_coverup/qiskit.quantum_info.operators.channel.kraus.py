# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.instruction import Instruction
from qiskit.circuit.library import HGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator

def test_init_single_matrix_s0_1():
    """Single unitary matrix -> single Kraus pair (lines 97-100)."""
    mat = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus(mat)
    assert kraus.input_dims() == (2,)
    assert kraus.output_dims() == (2,)
    assert len(kraus.data) == 1
    np.testing.assert_allclose(kraus.data[0], mat)

def test_init_list_of_kraus_s0_2():
    """List of Kraus ops -> single Kraus set (lines 104-115)."""
    a0 = np.array([[1, 0], [0, 1]], dtype=complex)
    a1 = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus([a0, a1])
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0], a0)
    np.testing.assert_allclose(kraus.data[1], a1)

def test_init_list_of_kraus_dim_mismatch_s0_3():
    """List of Kraus ops with mismatched dims raises (lines 110-112)."""
    a0 = np.eye(2, dtype=complex)
    a1 = np.eye(4, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([a0, a1])

def test_init_tuple_general_kraus_s0_4():
    """Generalized Kraus tuple ([A_i], [B_i]) (lines 119-136)."""
    a0 = np.array([[1, 0], [0, 1]], dtype=complex)
    a1 = np.array([[0, 1], [1, 0]], dtype=complex)
    b0 = np.array([[1, 0], [0, 0]], dtype=complex)
    b1 = np.array([[0, 0], [0, 1]], dtype=complex)
    kraus = Kraus(([a0, a1], [b0, b1]))
    assert isinstance(kraus.data, tuple)
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0][0], a0)
    np.testing.assert_allclose(kraus.data[0][1], a1)
    np.testing.assert_allclose(kraus.data[1][0], b0)
    np.testing.assert_allclose(kraus.data[1][1], b1)

def test_init_tuple_left_only_s0_5():
    """Tuple with None right side (lines 127-128)."""
    a0 = np.eye(2, dtype=complex)
    a1 = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(([a0, a1], None))
    assert len(kraus.data) == 2

def test_init_tuple_left_dim_mismatch_s0_6():
    """Tuple left side mismatched dims raises (lines 123-125)."""
    a0 = np.eye(2, dtype=complex)
    a1 = np.eye(4, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([a0, a1], None))

def test_init_tuple_right_dim_mismatch_s0_7():
    """Tuple right side mismatched dims raises (lines 132-134)."""
    a0 = np.eye(2, dtype=complex)
    b0 = np.eye(2, dtype=complex)
    b1 = np.eye(4, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([a0], [b0, b1]))

def test_init_invalid_input_s0_8():
    """Invalid input raises (line 138)."""
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus('not a valid input')

def test_init_from_quantum_circuit_s0_9():
    """QuantumCircuit input -> SuperOp conversion (lines 143-146)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    kraus = Kraus(qc)
    assert kraus.is_cptp()
    expected = Kraus(Operator(qc))
    np.testing.assert_allclose(SuperOp(kraus).data, SuperOp(expected).data, atol=1e-08)

def test_init_from_instruction_s0_10():
    """Instruction input -> SuperOp conversion (lines 143-146)."""
    inst = HGate()
    kraus = Kraus(inst)
    assert kraus.is_cptp()

def test_init_from_operator_s0_11():
    """Operator input -> conversion via _init_transformer (lines 150-155)."""
    op = Operator(np.array([[1, 0], [0, 1]], dtype=complex))
    kraus = Kraus(op)
    assert kraus.is_cptp()
    np.testing.assert_allclose(np.abs(kraus.data[0]), np.eye(2))

def test_init_from_superop_general_s0_12():
    """SuperOp input that is non-CPTP -> general Kraus (lines 154-155, 163)."""
    a0 = np.array([[1, 0], [0, 1]], dtype=complex)
    b0 = np.array([[1, 0], [0, 0]], dtype=complex)
    superop = SuperOp(Kraus(([a0], [b0])))
    kraus = Kraus(superop)
    assert not kraus.is_cptp()

def test_init_from_superop_cptp_s0_13():
    """SuperOp input that is CPTP -> standard Kraus (lines 158-160)."""
    superop = SuperOp(Kraus(np.eye(2, dtype=complex)))
    kraus = Kraus(superop)
    assert kraus.is_cptp()
    np.testing.assert_allclose(np.abs(kraus.data[0]), np.eye(2))

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator

def _generalized_kraus():
    """Return a generalized Kraus channel with both left and right operators."""
    a0 = np.array([[1, 0], [0, 1]], dtype=complex)
    a1 = np.array([[0, 1], [0, 0]], dtype=complex)
    b0 = np.array([[1, 0], [0, 0]], dtype=complex)
    b1 = np.array([[0, 0], [1, 0]], dtype=complex)
    return Kraus(([a0, a1], [b0, b1]))

def test_compose_qargs_none_and_not_none_s1_1():
    """Cover lines 227-230: qargs None (fallback) and qargs not None path."""
    k1 = Kraus(Operator(np.eye(2)))
    k2 = Kraus(Operator(np.array([[0, 1], [1, 0]], dtype=complex)))
    res = k1.compose(k2)
    assert isinstance(res, Kraus)
    assert res.is_cptp()
    k3 = Kraus(Operator(np.eye(4)))
    k4 = Kraus(Operator(np.eye(2)))
    res2 = k3.compose(k4, qargs=[0])
    assert isinstance(res2, Kraus)
    expected = Kraus(SuperOp(k3).compose(k4, qargs=[0]))
    assert np.allclose(res2.data, expected.data)

def test_compose_qargs_fallback_via_getattr_s1_2():
    """Cover line 228 getattr fallback when other has no qargs attribute."""
    k1 = Kraus(Operator(np.eye(2)))
    k2 = Kraus(Operator(np.eye(2)))
    res = k1.compose(k2)
    assert isinstance(res, Kraus)
    assert res.is_cptp()

def test_compose_non_kraus_other_s1_3():
    """Cover lines 232-233: other is not a Kraus instance."""
    k1 = Kraus(Operator(np.eye(2)))
    other = np.eye(2, dtype=complex)
    res = k1.compose(other)
    assert isinstance(res, Kraus)
    expected = k1.compose(Kraus(other))
    assert np.allclose(res.data, expected.data)

def test_compose_front_true_and_false_s1_4():
    """Cover lines 238-243: front True and False branches."""
    k1 = Kraus(Operator(np.array([[0, 1], [1, 0]], dtype=complex)))
    k2 = Kraus(Operator(np.array([[1, 0], [0, -1]], dtype=complex)))
    res_front = k1.compose(k2, front=True)
    res_back = k1.compose(k2, front=False)
    assert isinstance(res_front, Kraus)
    assert isinstance(res_back, Kraus)
    assert np.allclose(res_front.data, k2.compose(k1, front=False).data)

def test_compose_both_right_none_s1_5():
    """Cover line 246-247: ka_r is None and kb_r is None -> kab_r = None."""
    k1 = Kraus(Operator(np.eye(2)))
    k2 = Kraus(Operator(np.eye(2)))
    assert k1._data[1] is None
    assert k2._data[1] is None
    res = k1.compose(k2)
    assert res._data[1] is None
    assert res.is_cptp()

def test_compose_ka_r_none_kb_r_present_s1_6():
    """Cover line 248-249: ka_r is None, kb_r not None."""
    k_std = Kraus(Operator(np.eye(2)))
    k_gen = _generalized_kraus()
    assert k_std._data[1] is None
    assert k_gen._data[1] is not None
    res_b = k_std.compose(k_gen, front=True)
    assert isinstance(res_b, Kraus)
    assert res_b._data[1] is not None

def test_compose_kb_r_none_ka_r_present_s1_7():
    """Cover line 250-251: kb_r is None, ka_r not None."""
    k_std = Kraus(Operator(np.eye(2)))
    k_gen = _generalized_kraus()
    res = k_std.compose(k_gen, front=False)
    assert isinstance(res, Kraus)
    assert res._data[1] is not None

def test_compose_both_right_present_s1_8():
    """Cover line 252-253: both ka_r and kb_r present."""
    k1 = _generalized_kraus()
    k2 = _generalized_kraus()
    assert k1._data[1] is not None
    assert k2._data[1] is not None
    res = k1.compose(k2)
    assert isinstance(res, Kraus)
    assert res._data[1] is not None
    assert not res.is_cptp()

def test_compose_returns_correct_shape_and_data_s1_9():
    """Verify postconditions: shape and data of composed channel."""
    k1 = Kraus(Operator(np.eye(2)))
    k2 = Kraus(Operator(np.array([[0, 1], [1, 0]], dtype=complex)))
    res = k1.compose(k2)
    expected = Kraus(Operator(np.array([[0, 1], [1, 0]], dtype=complex)))
    assert np.allclose(res.data, expected.data)
    assert res.input_dims() == expected.input_dims()
    assert res.output_dims() == expected.output_dims()

# === Segment 2 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_is_cptp_with_explicit_atol_rtol_s2_1():
    """Exercise branches where atol and rtol are both provided (not None)."""
    kraus = Kraus(np.eye(2, dtype=complex))
    result = kraus.is_cptp(atol=1e-08, rtol=1e-08)
    assert result is True
    assert kraus.is_cptp() is True

def test_is_cptp_explicit_atol_rtol_non_cptp_s2_2():
    """Explicit atol/rtol with a non-trace-preserving channel."""
    kraus = Kraus(2.0 * np.eye(2, dtype=complex))
    result = kraus.is_cptp(atol=1e-08, rtol=1e-08)
    assert result is False

def test_is_cptp_returns_false_when_data_1_not_none_s2_3(monkeypatch):
    """When _data[1] is not None, is_cptp returns False before atol/rtol logic."""
    kraus = Kraus(np.eye(2, dtype=complex))
    original_data = kraus._data
    monkeypatch.setattr(kraus, '_data', (original_data[0], [np.eye(2, dtype=complex)]))
    assert kraus.is_cptp(atol=1e-08, rtol=1e-08) is False
    assert kraus.is_cptp() is False

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_transpose_regular_kraus_s3_1():
    """Test transpose of a regular Kraus channel (kraus_r is None)."""
    kraus_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    chan = Kraus(kraus_ops)
    assert chan._data[1] is None
    transposed = chan.transpose()
    assert transposed is not chan
    assert chan._data[1] is None
    for orig, new in zip(chan._data[0], transposed._data[0]):
        assert np.allclose(new, np.transpose(orig))
    assert transposed._data[1] is None
    assert transposed._op_shape == chan._op_shape.transpose()

def test_transpose_generalized_kraus_s3_2():
    """Test transpose of a generalized Kraus channel (kraus_r is not None)."""
    kraus_l = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus_r = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    chan = Kraus((kraus_l, kraus_r))
    assert chan._data[1] is not None
    transposed = chan.transpose()
    assert transposed is not chan
    assert chan._data[1] is not None
    for orig, new in zip(chan._data[0], transposed._data[0]):
        assert np.allclose(new, np.transpose(orig))
    for orig, new in zip(chan._data[1], transposed._data[1]):
        assert np.allclose(new, np.transpose(orig))
    assert transposed._op_shape == chan._op_shape.transpose()

def test_transpose_does_not_mutate_original_s3_3():
    """Ensure transpose leaves the original channel data intact."""
    kraus_l = [np.array([[1, 0], [0, 0]], dtype=complex)]
    kraus_r = [np.array([[0, 1], [1, 0]], dtype=complex)]
    chan = Kraus((kraus_l, kraus_r))
    orig_l = [k.copy() for k in chan._data[0]]
    orig_r = [k.copy() for k in chan._data[1]]
    orig_shape = chan._op_shape
    _ = chan.transpose()
    for before, after in zip(orig_l, chan._data[0]):
        assert np.allclose(before, after)
    for before, after in zip(orig_r, chan._data[1]):
        assert np.allclose(before, after)
    assert chan._op_shape == orig_shape

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_adjoint_cptp_channel_s4_1():
    """Test adjoint of a CPTP channel (kraus_r is None)."""
    mat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus = Kraus(mat)
    assert kraus._data[1] is None
    assert kraus.is_cptp()
    adj = kraus.adjoint()
    assert isinstance(adj, Kraus)
    assert adj._data[1] is None
    expected = np.conj(np.transpose(mat))
    assert np.allclose(adj.data[0], expected)
    assert adj._op_shape == kraus._op_shape.transpose()
    assert np.allclose(kraus.data[0], mat)
    assert adj.adjoint() == kraus

def test_adjoint_non_cptp_channel_s4_2():
    """Test adjoint of a non-CPTP channel (kraus_r is not None)."""
    kraus_l = [np.array([[1, 0], [0, 0]], dtype=complex)]
    kraus_r = [np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus = Kraus((kraus_l, kraus_r))
    assert kraus._data[1] is not None
    assert not kraus.is_cptp()
    adj = kraus.adjoint()
    assert isinstance(adj, Kraus)
    assert adj._data[1] is not None
    expected_l = [np.conj(np.transpose(k)) for k in kraus_l]
    expected_r = [np.conj(np.transpose(k)) for k in kraus_r]
    assert np.allclose(adj._data[0], expected_l)
    assert np.allclose(adj._data[1], expected_r)
    assert adj._op_shape == kraus._op_shape.transpose()
    assert np.allclose(kraus._data[0], kraus_l)
    assert np.allclose(kraus._data[1], kraus_r)
    assert adj.adjoint() == kraus

def test_adjoint_does_not_mutate_original_s4_3():
    """Ensure adjoint returns a copy and does not mutate the original channel."""
    kraus_l = [np.array([[1, 0], [0, 0]], dtype=complex)]
    kraus_r = [np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus = Kraus((kraus_l, kraus_r))
    orig_l = [k.copy() for k in kraus._data[0]]
    orig_r = [k.copy() for k in kraus._data[1]]
    orig_shape = kraus._op_shape
    adj = kraus.adjoint()
    assert np.allclose(kraus._data[0], orig_l)
    assert np.allclose(kraus._data[1], orig_r)
    assert kraus._op_shape == orig_shape
    assert adj is not kraus

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_conjugate_standard_kraus_s5_1():
    """Test conjugate with a standard Kraus channel (kraus_r is None)."""
    mat = np.array([[1.0, 1j], [0.0, 1.0]], dtype=complex)
    kraus = Kraus(mat)
    assert kraus._data[1] is None
    conj = kraus.conjugate()
    assert conj is not kraus
    assert kraus._data[1] is None
    assert conj._data[1] is None
    expected_l = [np.conj(mat)]
    assert len(conj._data[0]) == len(expected_l)
    for got, exp in zip(conj._data[0], expected_l):
        assert np.allclose(got, exp)
    assert np.allclose(kraus._data[0][0], mat)

def test_conjugate_generalized_kraus_s5_2():
    """Test conjugate with a generalized Kraus channel (kraus_r is not None)."""
    left = np.array([[1.0, 1j], [0.0, 1.0]], dtype=complex)
    right = np.array([[0.5, 0.0], [1j, 0.5]], dtype=complex)
    kraus = Kraus(([left], [right]))
    assert kraus._data[1] is not None
    conj = kraus.conjugate()
    assert conj is not kraus
    assert conj._data[1] is not None
    assert len(conj._data[1]) == 1
    assert np.allclose(conj._data[1][0], np.conj(right))
    assert len(conj._data[0]) == 1
    assert np.allclose(conj._data[0][0], np.conj(left))
    assert np.allclose(kraus._data[0][0], left)
    assert np.allclose(kraus._data[1][0], right)

def test_conjugate_multiple_operators_s5_3():
    """Test conjugate with multiple Kraus operators on both sides."""
    left = [np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex), np.array([[0.0, 1j], [1.0, 0.0]], dtype=complex)]
    right = [np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex), np.array([[0.0, 1.0], [1j, 0.0]], dtype=complex)]
    kraus = Kraus((left, right))
    conj = kraus.conjugate()
    assert conj._data[1] is not None
    assert len(conj._data[0]) == 2
    assert len(conj._data[1]) == 2
    for got, exp in zip(conj._data[0], left):
        assert np.allclose(got, np.conj(exp))
    for got, exp in zip(conj._data[1], right):
        assert np.allclose(got, np.conj(exp))
    for got, exp in zip(kraus._data[0], left):
        assert np.allclose(got, exp)
    for got, exp in zip(kraus._data[1], right):
        assert np.allclose(got, exp)

def test_conjugate_returns_kraus_type_s5_4():
    """Test that conjugate returns a Kraus instance with correct data."""
    mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    kraus = Kraus(mat)
    conj = kraus.conjugate()
    assert isinstance(conj, Kraus)
    twice = conj.conjugate()
    assert np.allclose(twice._data[0][0], mat)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel

def test_kraus_sub_non_quantum_channel_s6_1():
    """__sub__ with a non-QuantumChannel operand converts via Choi (lines 295-298)."""
    kraus = Kraus(np.eye(2))
    other = Choi(kraus).data
    assert not isinstance(other, QuantumChannel)
    result = kraus - other
    assert isinstance(result, Kraus)
    expected_choi = Choi(kraus).data - Choi(other).data
    assert np.allclose(Choi(result).data, expected_choi)

def test_kraus_sub_quantum_channel_s6_2():
    """__sub__ with a QuantumChannel operand skips the Choi conversion (line 296 false branch)."""
    kraus = Kraus(np.eye(2))
    other = Kraus(np.eye(2))
    assert isinstance(other, QuantumChannel)
    result = kraus - other
    assert isinstance(result, Kraus)
    expected_choi = Choi(kraus).data - Choi(other).data
    assert np.allclose(Choi(result).data, expected_choi)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.operator import Operator

def test_tensor_with_non_kraus_ndarray_s7_1():
    """tensor() with a raw ndarray should convert it to Kraus (lines 259-261)."""
    kraus = Kraus([np.array([[1, 0], [0, 1]], dtype=complex)])
    other = np.array([[1, 0], [0, 1]], dtype=complex)
    result = kraus.tensor(other)
    assert isinstance(result, Kraus)
    expected = Kraus([np.eye(4, dtype=complex)])
    assert result == expected
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    assert result.is_cptp()

def test_tensor_with_non_kraus_operator_s7_2():
    """tensor() with an Operator should convert it to Kraus (lines 259-261)."""
    kraus = Kraus([np.array([[1, 0], [0, 1]], dtype=complex)])
    other = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    result = kraus.tensor(other)
    assert isinstance(result, Kraus)
    expected = Kraus([np.kron(np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex))])
    assert result == expected
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

def test_tensor_with_non_kraus_list_s7_3():
    """tensor() with a list of matrices should convert it to Kraus (lines 259-261)."""
    kraus = Kraus([np.array([[1, 0], [0, 1]], dtype=complex)])
    other = [np.array([[1, 0], [0, 1]], dtype=complex)]
    result = kraus.tensor(other)
    assert isinstance(result, Kraus)
    expected = Kraus([np.eye(4, dtype=complex)])
    assert result == expected
    assert result.is_cptp()

def test_tensor_with_kraus_instance_unchanged_s7_4():
    """tensor() with an actual Kraus should skip the conversion branch."""
    kraus = Kraus([np.array([[1, 0], [0, 1]], dtype=complex)])
    other = Kraus([np.array([[0, 1], [1, 0]], dtype=complex)])
    result = kraus.tensor(other)
    assert isinstance(result, Kraus)
    expected = Kraus([np.kron(np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex))])
    assert result == expected
    assert kraus == Kraus([np.eye(2, dtype=complex)])
    assert other == Kraus([np.array([[0, 1], [1, 0]], dtype=complex)])

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_expand_with_non_kraus_ndarray_s8_1():
    """expand() should convert a non-Kraus argument (ndarray) via Kraus(other)."""
    kraus = Kraus(np.eye(2, dtype=complex))
    other = np.eye(2, dtype=complex)
    assert not isinstance(other, Kraus)
    result = kraus.expand(other)
    assert isinstance(result, Kraus)
    expected = Kraus(other).tensor(kraus)
    assert result == expected
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    result_data = result.data
    expected_data = expected.data
    assert len(result_data) == len(expected_data)
    for r, e in zip(result_data, expected_data):
        np.testing.assert_allclose(r, e)

def test_expand_with_non_kraus_quantum_channel_s8_2():
    """expand() should convert a non-Kraus QuantumChannel argument."""
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    kraus = Kraus(np.eye(2, dtype=complex))
    other = SuperOp(np.eye(4, dtype=complex))
    assert not isinstance(other, Kraus)
    result = kraus.expand(other)
    assert isinstance(result, Kraus)
    expected = Kraus(other).tensor(kraus)
    assert result == expected
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

def test_expand_with_kraus_instance_unchanged_s8_3():
    """expand() with an actual Kraus instance should skip the conversion branch."""
    kraus = Kraus(np.eye(2, dtype=complex))
    other = Kraus(np.array([[0, 1], [1, 0]], dtype=complex))
    assert isinstance(other, Kraus)
    result = kraus.expand(other)
    assert isinstance(result, Kraus)
    expected = other.tensor(kraus)
    assert result == expected
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

# === Segment 9 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _make_kraus_with_right():
    """Build a Kraus channel whose _data has a non-None right (B) list."""
    a = Kraus(np.eye(2))
    left = a._data[0]
    right = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    a._data = (left, right)
    return a

def test_tensor_left_none_right_not_none_s9_1():
    """ka_r is None, kb_r is not None -> lines 280-281 execute."""
    a = Kraus(np.eye(2))
    b = _make_kraus_with_right()
    a._data = (a._data[0], None)
    assert a._data[1] is None
    assert b._data[1] is not None
    ret = Kraus._tensor(a, b)
    assert ret._data[1] is not None
    ka_l = a._data[0]
    kb_r = b._data[1]
    expected = [np.kron(ka, kb) for ka in ka_l for kb in kb_r]
    assert len(ret._data[1]) == len(expected)
    for got, exp in zip(ret._data[1], expected):
        assert np.allclose(got, exp)

def test_tensor_right_none_left_not_none_s9_2():
    """kb_r is None, ka_r is not None -> lines 282-283 execute."""
    a = _make_kraus_with_right()
    b = Kraus(np.eye(2))
    b._data = (b._data[0], None)
    assert b._data[1] is None
    assert a._data[1] is not None
    ret = Kraus._tensor(a, b)
    assert ret._data[1] is not None
    ka_r = a._data[1]
    kb_l = b._data[0]
    expected = [np.kron(ka, kb) for ka in ka_r for kb in kb_l]
    assert len(ret._data[1]) == len(expected)
    for got, exp in zip(ret._data[1], expected):
        assert np.allclose(got, exp)

def test_tensor_both_right_none_s9_3():
    """Both ka_r and kb_r are None -> line 277 branch, no 280-284."""
    a = Kraus(np.eye(2))
    b = Kraus(np.eye(2))
    a._data = (a._data[0], None)
    b._data = (b._data[0], None)
    ret = Kraus._tensor(a, b)
    assert ret._data[1] is None

def test_tensor_both_right_present_s9_4():
    """Both ka_r and kb_r present -> line 284 executes without 280-283."""
    a = _make_kraus_with_right()
    b = _make_kraus_with_right()
    assert a._data[1] is not None
    assert b._data[1] is not None
    ret = Kraus._tensor(a, b)
    ka_r = a._data[1]
    kb_r = b._data[1]
    expected = [np.kron(ka, kb) for ka in ka_r for kb in kb_r]
    assert len(ret._data[1]) == len(expected)
    for got, exp in zip(ret._data[1], expected):
        assert np.allclose(got, exp)

# === Segment 10 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_multiply_non_number_raises_s10_1():
    kraus = Kraus(np.eye(2))
    with pytest.raises(QiskitError):
        kraus._multiply('not a number')

def test_multiply_real_positive_updates_kraus_operators_s10_2():
    kraus = Kraus(np.eye(2))
    result = kraus._multiply(4.0)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result._data[0][0], 2.0 * np.eye(2))
    assert result._data[1] is None
    np.testing.assert_allclose(kraus._data[0][0], np.eye(2))

def test_multiply_real_positive_with_right_operators_s10_3():
    left = [np.eye(2)]
    right = [2.0 * np.eye(2)]
    kraus = Kraus((left, right))
    assert kraus._data[1] is not None
    result = kraus._multiply(9.0)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result._data[0][0], 3.0 * np.eye(2))
    assert result._data[1] is not None
    np.testing.assert_allclose(result._data[1][0], 6.0 * np.eye(2))

def test_multiply_negative_uses_choi_s10_4():
    kraus = Kraus(np.eye(2))
    result = kraus._multiply(-1.0)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result._data[0][0], -1.0 * np.eye(2))

def test_multiply_complex_uses_choi_s10_5():
    kraus = Kraus(np.eye(2))
    result = kraus._multiply(1j)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result._data[0][0], -1j * np.eye(2))

# === Segment 11 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_kraus_evolve_density_matrix_s11_1():
    """Exercise Kraus._evolve (line 191) via _evolve on a DensityMatrix."""
    kraus_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    chan = Kraus(kraus_ops)
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = chan._evolve(rho)
    assert isinstance(out, DensityMatrix)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(out.data, expected, atol=1e-12)

def test_kraus_evolve_statevector_s11_2():
    """Exercise Kraus._evolve (line 191) via _evolve on a Statevector."""
    kraus_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    chan = Kraus(kraus_ops)
    sv = Statevector(np.array([1, 0], dtype=complex))
    out = chan._evolve(sv)
    assert isinstance(out, DensityMatrix)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(out.data, expected, atol=1e-12)

def test_kraus_evolve_with_qargs_s11_3():
    """Exercise Kraus._evolve (line 191) with qargs on a 2-qubit state."""
    kraus_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    chan = Kraus(kraus_ops)
    rho = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex))
    out = chan._evolve(rho, qargs=[0])
    assert isinstance(out, DensityMatrix)
    expected = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    np.testing.assert_allclose(out.data, expected, atol=1e-12)

def test_kraus_evolve_flips_state_s11_4():
    """Exercise Kraus._evolve (line 191) with a bit-flip channel."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus([x])
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = chan._evolve(rho)
    assert isinstance(out, DensityMatrix)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(out.data, expected, atol=1e-12)
