# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_kraus(rng, n_ops, dim):
    """Generate a random CPTP Kraus set via random unitary on extended space."""
    d2 = dim * dim
    u = rng.standard_normal((d2, d2)) + 1j * rng.standard_normal((d2, d2))
    q, _ = np.linalg.qr(u)
    ops = []
    for i in range(n_ops):
        ops.append(q[:dim, i * dim:(i + 1) * dim])
    return ops

def _amplitude_damping(gamma):
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [k0, k1]

def test_init_single_matrix_s0_1():
    k = np.array([[1, 0], [0, 1]], dtype=complex)
    chan = Kraus(k)
    assert len(chan.data) == 1
    np.testing.assert_allclose(chan.data[0], k)
    assert chan.is_cptp()

def test_init_list_of_matrices_s0_2():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    assert len(chan.data) == 2
    for a, b in zip(chan.data, ops):
        np.testing.assert_allclose(a, b)
    assert chan.is_cptp()

def test_init_tuple_left_right_s0_3():
    k = np.array([[1, 0], [0, 1]], dtype=complex)
    chan = Kraus(([k], [k]))
    assert len(chan.data) == 1
    np.testing.assert_allclose(chan.data[0], k)

def test_init_tuple_left_right_different_s0_4():
    kl = np.array([[1, 0], [0, 1]], dtype=complex)
    kr = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus(([kl], [kr]))
    assert isinstance(chan.data, tuple)
    np.testing.assert_allclose(chan.data[0][0], kl)
    np.testing.assert_allclose(chan.data[1][0], kr)
    assert not chan.is_cptp()

def test_init_mismatched_dims_raises_s0_5():
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([a, b])

def test_init_invalid_input_raises_s0_6():
    with pytest.raises(QiskitError):
        Kraus('not a channel')

def test_init_from_operator_s0_7():
    op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    chan = Kraus(op)
    assert chan.is_cptp()
    np.testing.assert_allclose(chan.data[0], op.data)

def test_init_from_choi_s0_8():
    ops = _amplitude_damping(0.4)
    choi = Choi(Kraus(ops))
    chan = Kraus(choi)
    assert chan.is_cptp()
    rho = DensityMatrix(np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex))
    np.testing.assert_allclose(np.asarray(chan._evolve(rho).data), np.asarray(choi._evolve(rho).data), atol=1e-10)

def test_init_from_superop_s0_9():
    ops = _amplitude_damping(0.2)
    so = SuperOp(Kraus(ops))
    chan = Kraus(so)
    assert chan.is_cptp()
    rho = DensityMatrix(np.array([[0.5, 0.2], [0.2, 0.5]], dtype=complex))
    np.testing.assert_allclose(np.asarray(chan._evolve(rho).data), np.asarray(so._evolve(rho).data), atol=1e-10)

def test_is_cptp_true_s0_10():
    chan = Kraus(_amplitude_damping(0.5))
    assert chan.is_cptp() is True

def test_is_cptp_false_non_tp_s0_11():
    k = np.array([[1, 0], [0, 0.5]], dtype=complex)
    chan = Kraus([k])
    assert chan.is_cptp() is False

def test_is_cptp_false_left_right_s0_12():
    kl = np.array([[1, 0], [0, 1]], dtype=complex)
    kr = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus(([kl], [kr]))
    assert chan.is_cptp() is False

def test_is_cptp_atol_rtol_s0_13():
    k = np.array([[1, 0], [0, 1 + 1e-09]], dtype=complex)
    chan = Kraus([k])
    assert chan.is_cptp(atol=1e-06, rtol=1e-06) is True
    assert chan.is_cptp(atol=1e-12, rtol=1e-12) is False

def test_conjugate_s0_14():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    conj = chan.conjugate()
    for a, b in zip(conj.data, ops):
        np.testing.assert_allclose(a, np.conj(b))

def test_transpose_s0_15():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    tr = chan.transpose()
    for a, b in zip(tr.data, ops):
        np.testing.assert_allclose(a, np.transpose(b))

def test_adjoint_s0_16():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    adj = chan.adjoint()
    for a, b in zip(adj.data, ops):
        np.testing.assert_allclose(a, np.conj(np.transpose(b)))

def test_adjoint_is_conjugate_transpose_s0_17():
    ops = _amplitude_damping(0.25)
    chan = Kraus(ops)
    np.testing.assert_allclose(np.asarray(chan.adjoint().data[0]), np.asarray(chan.conjugate().transpose().data[0]))

def test_compose_identity_s0_18():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    ident = Kraus(np.eye(2, dtype=complex))
    comp = chan.compose(ident)
    assert comp.is_cptp()
    rho = DensityMatrix(np.array([[0.6, 0.1], [0.1, 0.4]], dtype=complex))
    np.testing.assert_allclose(np.asarray(comp._evolve(rho).data), np.asarray(chan._evolve(rho).data), atol=1e-10)

def test_compose_two_channels_s0_19():
    a = Kraus(_amplitude_damping(0.2))
    b = Kraus(_amplitude_damping(0.3))
    comp = a.compose(b)
    assert comp.is_cptp()
    rho = DensityMatrix(np.array([[0.5, 0.2], [0.2, 0.5]], dtype=complex))
    expected = b._evolve(a._evolve(rho))
    np.testing.assert_allclose(np.asarray(comp._evolve(rho).data), np.asarray(expected.data), atol=1e-10)

def test_compose_front_s0_20():
    a = Kraus(_amplitude_damping(0.2))
    b = Kraus(_amplitude_damping(0.3))
    comp = a.compose(b, front=True)
    rho = DensityMatrix(np.array([[0.5, 0.2], [0.2, 0.5]], dtype=complex))
    expected = a._evolve(b._evolve(rho))
    np.testing.assert_allclose(np.asarray(comp._evolve(rho).data), np.asarray(expected.data), atol=1e-10)

def test_compose_with_non_kraus_s0_21():
    a = Kraus(_amplitude_damping(0.2))
    op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    comp = a.compose(op)
    assert comp.is_cptp()

def test_tensor_s0_22():
    a = Kraus(_amplitude_damping(0.2))
    b = Kraus(_amplitude_damping(0.3))
    t = a.tensor(b)
    assert t.is_cptp()
    assert t._op_shape.dims_l() == (2, 2)
    assert t._op_shape.dims_r() == (2, 2)
    assert len(t.data) == len(a.data) * len(b.data)

def test_expand_s0_23():
    a = Kraus(_amplitude_damping(0.2))
    b = Kraus(_amplitude_damping(0.3))
    e = a.expand(b)
    assert e.is_cptp()
    assert e._op_shape.dims_l() == (2, 2)
    t = b.tensor(a)
    for x, y in zip(e.data, t.data):
        np.testing.assert_allclose(x, y)

def test_tensor_with_non_kraus_s0_24():
    a = Kraus(_amplitude_damping(0.2))
    op = Operator(np.eye(2, dtype=complex))
    t = a.tensor(op)
    assert t.is_cptp()

def test_add_s0_25():
    a = Kraus(_amplitude_damping(0.2))
    b = Kraus(_amplitude_damping(0.3))
    s = a + b
    assert isinstance(s, Kraus)

def test_sub_s0_26():
    a = Kraus(_amplitude_damping(0.2))
    b = Kraus(_amplitude_damping(0.3))
    d = a - b
    assert isinstance(d, Kraus)

def test_multiply_positive_scalar_s0_27():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    scaled = chan._multiply(0.25)
    val = np.sqrt(0.25)
    for a, b in zip(scaled.data, ops):
        np.testing.assert_allclose(a, val * b)

def test_multiply_negative_scalar_s0_28():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    scaled = chan._multiply(-1.0)
    assert isinstance(scaled, Kraus)

def test_multiply_complex_scalar_s0_29():
    ops = _amplitude_damping(0.3)
    chan = Kraus(ops)
    scaled = chan._multiply(1j)
    assert isinstance(scaled, Kraus)

def test_multiply_non_number_raises_s0_30():
    chan = Kraus(_amplitude_damping(0.3))
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_evolve_matches_manual_s0_31():
    ops = _amplitude_damping(0.4)
    chan = Kraus(ops)
    rho = np.array([[0.6, 0.2], [0.2, 0.4]], dtype=complex)
    expected = sum((k @ rho @ k.conj().T for k in ops))
    out = chan._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(np.asarray(out.data), expected, atol=1e-10)

def test_data_property_single_s0_32():
    k = np.array([[1, 0], [0, 1]], dtype=complex)
    chan = Kraus([k])
    assert isinstance(chan.data, list)
    assert len(chan.data) == 1

def test_data_property_left_right_s0_33():
    kl = np.array([[1, 0], [0, 1]], dtype=complex)
    kr = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus(([kl], [kr]))
    assert isinstance(chan.data, tuple)
    assert len(chan.data) == 2

def test_is_matrix_true_s0_34():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix([[1, 0], [0, 1]]) is True

def test_is_matrix_false_s0_35():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix([np.eye(2), np.eye(2)]) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False

def test_kraus_choi_roundtrip_s0_36():
    ops = _amplitude_damping(0.35)
    chan = Kraus(ops)
    choi = Choi(chan)
    back = Kraus(choi)
    rho = DensityMatrix(np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex))
    np.testing.assert_allclose(np.asarray(back._evolve(rho).data), np.asarray(chan._evolve(rho).data), atol=1e-10)

def test_kraus_superop_roundtrip_s0_37():
    ops = _amplitude_damping(0.15)
    chan = Kraus(ops)
    so = SuperOp(chan)
    back = Kraus(so)
    rho = DensityMatrix(np.array([[0.4, 0.2], [0.2, 0.6]], dtype=complex))
    np.testing.assert_allclose(np.asarray(back._evolve(rho).data), np.asarray(chan._evolve(rho).data), atol=1e-10)

def test_two_qubit_tensor_s0_38():
    a = Kraus(_amplitude_damping(0.2))
    b = Kraus(_amplitude_damping(0.3))
    t = a.tensor(b)
    assert t._op_shape.dims_l() == (2, 2)
    assert t._op_shape.dims_r() == (2, 2)
    assert t.is_cptp()

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.states import DensityMatrix

def _rand_kraus_s1(rng, n_ops, dim):
    """Generate a random CPTP Kraus set via a random unitary on extended space.

    Requires ``n_ops == dim``.  We take the isometry ``W = U[:, :dim]``
    (so ``W^dagger W = I_dim``) and partition its rows into ``n_ops``
    blocks of size ``dim``.  Then ``sum_i K_i^dagger K_i = W^dagger W = I``,
    which guarantees the resulting channel is CPTP (trace preserving).
    """
    d2 = dim * dim
    u = rng.standard_normal((d2, d2)) + 1j * rng.standard_normal((d2, d2))
    q, _ = np.linalg.qr(u)
    ops = []
    for i in range(n_ops):
        ops.append(q[i * dim:(i + 1) * dim, :dim])
    return ops

def test_evolve_preserves_trace_s1_1():
    rng = np.random.default_rng(42)
    ops = _rand_kraus_s1(rng, 2, 2)
    chan = Kraus(ops)
    rho = DensityMatrix(np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex))
    out = chan._evolve(rho)
    assert abs(np.trace(np.asarray(out.data)) - 1.0) < 1e-10

def test_two_qubit_kraus_s1_2():
    rng = np.random.default_rng(42)
    ops = _rand_kraus_s1(rng, 4, 4)
    chan = Kraus(ops)
    assert chan.is_cptp()
    assert chan._op_shape.dims_l() == (2, 2)
    assert chan._op_shape.dims_r() == (2, 2)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _amplitude_damping_s2(gamma):
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [k0, k1]

def _rand_kraus_s2(rng, n_ops, dim):
    d2 = dim * dim
    u = rng.standard_normal((d2, d2)) + 1j * rng.standard_normal((d2, d2))
    q, _ = np.linalg.qr(u)
    ops = []
    for i in range(n_ops):
        ops.append(q[:dim, i * dim:(i + 1) * dim])
    return ops

def test_init_from_quantum_circuit_s2_1():
    """Line 125: constructing Kraus from a QuantumCircuit."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    kraus = Kraus(qc)
    assert kraus.num_qubits == 1
    assert kraus.input_dims() == (2,)
    assert kraus.output_dims() == (2,)
    dm = DensityMatrix.from_label('0')
    out = kraus._evolve(dm)
    expected = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    assert np.allclose(out.data, expected.data, atol=1e-10)

def test_init_from_instruction_s2_2():
    """Line 125: constructing Kraus from an Instruction."""
    from qiskit.circuit.library import XGate
    inst = XGate()
    kraus = Kraus(inst)
    assert kraus.num_qubits == 1
    dm = DensityMatrix.from_label('0')
    out = kraus._evolve(dm)
    expected = DensityMatrix.from_label('1')
    assert np.allclose(out.data, expected.data, atol=1e-10)

def test_init_from_operator_s2_3():
    """Line 134: constructing Kraus from a BaseOperator (Operator)."""
    op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    kraus = Kraus(op)
    assert kraus.num_qubits == 1
    dm = DensityMatrix.from_label('0')
    out = kraus._evolve(dm)
    expected = DensityMatrix.from_label('1')
    assert np.allclose(out.data, expected.data, atol=1e-10)

def test_init_invalid_data_raises_s2_4():
    """Line 146: invalid data raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not valid data')

def test_init_invalid_ndarray_raises_s2_5():
    """Line 146: invalid ndarray shape raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus(np.zeros((2, 3, 4), dtype=complex))

def test_init_empty_list_raises_s2_6():
    """Line 146: empty list raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_conjugate_values_s2_7():
    """Line 202: conjugate returns element-wise complex conjugate of Kraus ops."""
    rng = np.random.default_rng(42)
    ops = _rand_kraus_s2(rng, 2, 2)
    kraus = Kraus(ops)
    conj = kraus.conjugate()
    assert isinstance(conj, Kraus)
    for orig, c in zip(kraus.data, conj.data):
        assert np.allclose(c, np.conjugate(orig), atol=1e-12)

def test_compose_basic_s2_8():
    """Line 230: basic compose of two Kraus channels."""
    k1 = Kraus(_amplitude_damping_s2(0.2))
    k2 = Kraus(_amplitude_damping_s2(0.3))
    composed = k1.compose(k2)
    assert isinstance(composed, Kraus)
    assert composed.num_qubits == 1
    dm = DensityMatrix(np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex))
    out_composed = composed._evolve(dm)
    out_manual = k1._evolve(k2._evolve(dm))
    assert np.allclose(out_composed.data, out_manual.data, atol=1e-10)

def test_compose_with_qargs_s2_9():
    """Lines 248-251: compose with qargs on a 2-qubit channel."""
    rng = np.random.default_rng(11)
    u = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(u)
    k2q = Kraus(q)
    k1q = Kraus(_amplitude_damping_s2(0.25))
    composed = k2q.compose(k1q, qargs=[0])
    assert isinstance(composed, Kraus)
    assert composed.num_qubits == 2
    dm = DensityMatrix(np.eye(4, dtype=complex) / 4)
    out = composed._evolve(dm)
    assert np.isclose(np.trace(out.data), 1.0, atol=1e-10)

def test_compose_with_qargs_qubit1_s2_10():
    """Lines 248-251: compose with qargs on qubit 1."""
    rng = np.random.default_rng(13)
    u = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(u)
    k2q = Kraus(q)
    k1q = Kraus(_amplitude_damping_s2(0.4))
    composed = k2q.compose(k1q, qargs=[1])
    assert isinstance(composed, Kraus)
    assert composed.num_qubits == 2
    dm = DensityMatrix(np.eye(4, dtype=complex) / 4)
    out = composed._evolve(dm)
    assert np.isclose(np.trace(out.data), 1.0, atol=1e-10)

def test_compose_front_true_s2_11():
    """Line 253: compose with front=True."""
    k1 = Kraus(_amplitude_damping_s2(0.2))
    k2 = Kraus(_amplitude_damping_s2(0.3))
    composed = k1.compose(k2, front=True)
    assert isinstance(composed, Kraus)
    dm = DensityMatrix(np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex))
    out_composed = composed._evolve(dm)
    out_manual = k2._evolve(k1._evolve(dm))
    assert np.allclose(out_composed.data, out_manual.data, atol=1e-10)

def test_compose_front_true_with_qargs_s2_12():
    """Lines 248-253: compose with front=True and qargs."""
    rng = np.random.default_rng(17)
    u = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(u)
    k2q = Kraus(q)
    k1q = Kraus(_amplitude_damping_s2(0.3))
    composed = k2q.compose(k1q, qargs=[0], front=True)
    assert isinstance(composed, Kraus)
    assert composed.num_qubits == 2
    dm = DensityMatrix(np.eye(4, dtype=complex) / 4)
    out = composed._evolve(dm)
    assert np.isclose(np.trace(out.data), 1.0, atol=1e-10)

def test_compose_dimension_mismatch_raises_s2_13():
    """Compose with mismatched dimensions raises QiskitError."""
    k1 = Kraus(_amplitude_damping_s2(0.2))
    rng = np.random.default_rng(19)
    u = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(u)
    k2q = Kraus(q)
    with pytest.raises(QiskitError):
        k1.compose(k2q)

def test_compose_identity_s2_14():
    """Compose with identity channel returns equivalent channel."""
    k = Kraus(_amplitude_damping_s2(0.3))
    ident = Kraus(np.eye(2, dtype=complex))
    composed = k.compose(ident)
    dm = DensityMatrix(np.array([[0.6, 0.2], [0.2, 0.4]], dtype=complex))
    out1 = k._evolve(dm)
    out2 = composed._evolve(dm)
    assert np.allclose(out1.data, out2.data, atol=1e-10)

def test_compose_associativity_s2_15():
    """Composition is associative."""
    k1 = Kraus(_amplitude_damping_s2(0.1))
    k2 = Kraus(_amplitude_damping_s2(0.2))
    k3 = Kraus(_amplitude_damping_s2(0.3))
    left = k1.compose(k2).compose(k3)
    right = k1.compose(k2.compose(k3))
    dm = DensityMatrix(np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex))
    out_left = left._evolve(dm)
    out_right = right._evolve(dm)
    assert np.allclose(out_left.data, out_right.data, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _complex_kraus_ops(seed=42, d=2, n=2):
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ops.append(A)
    return ops

def _channel_action(kraus_ops, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        out = out + k @ rho @ k.conj().T
    return out

def test_qsc_r1_init_single_matrix_and_list_s3_1():
    """Constructor: single matrix vs list of matrices produce same channel action."""
    rng = np.random.default_rng(31)
    d = 2
    k = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    chan_single = Kraus(k)
    chan_list = Kraus([k])
    rho = np.array([[0.7, 0.2j], [-0.2j, 0.3]], dtype=complex)
    np.testing.assert_allclose(_channel_action(chan_single.data, rho), _channel_action(chan_list.data, rho), rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_dimension_mismatch_raises_s3_2():
    """Constructor raises QiskitError when Kraus ops have different shapes."""
    k1 = np.eye(2, dtype=complex)
    k2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([k1, k2])

def test_qsc_r1_init_invalid_input_raises_s3_3():
    """Constructor raises QiskitError for invalid input."""
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_qsc_r1_is_cptp_true_and_false_s3_4():
    """is_cptp: True for unitary channel, False for non-trace-preserving."""
    rng = np.random.default_rng(41)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert Kraus([U]).is_cptp() is True
    assert Kraus([0.5 * U]).is_cptp() is False

def test_qsc_r1_evolve_matches_explicit_action_s3_5():
    """[O1] _evolve matches explicit sum K rho K^dag."""
    rng = np.random.default_rng(43)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action(kl, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_multiply_complex_scalar_s3_6():
    """_multiply with complex scalar goes through Choi path."""
    rng = np.random.default_rng(73)
    d = 2
    k = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    chan = Kraus([k])
    z = 0.5 + 0.5j
    scaled = chan._multiply(z)
    np.testing.assert_allclose(Choi(scaled).data, z * Choi(chan).data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_multiply_invalid_raises_s3_7():
    """_multiply with non-number raises QiskitError."""
    chan = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r1_is_matrix_helper_s3_8():
    """_is_matrix returns True for 2D arrays, False otherwise."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2, dtype=complex)) is True
    assert _is_matrix(np.zeros((2, 2, 2), dtype=complex)) is False
    assert _is_matrix(np.array([1.0, 2.0, 3.0])) is False

def test_qsc_r1_data_property_left_only_s3_9():
    """data property returns list when right is None."""
    k = np.eye(2, dtype=complex)
    chan = Kraus([k])
    assert isinstance(chan.data, list)
    assert len(chan.data) == 1
    np.testing.assert_allclose(chan.data[0], k, rtol=1e-12, atol=1e-12)

def test_qsc_r1_data_property_left_right_s3_10():
    """data property returns tuple when right is present."""
    rng = np.random.default_rng(79)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    kr = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    chan = Kraus((kl, kr))
    assert isinstance(chan.data, tuple)
    assert len(chan.data) == 2

def test_qsc_r1_init_from_operator_s3_11():
    """Constructor from Operator produces unitary Kraus."""
    rng = np.random.default_rng(83)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    U = Q * (np.diag(R) / np.abs(np.diag(R)))
    op = Operator(U)
    chan = Kraus(op)
    np.testing.assert_allclose(chan.data[0], U, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_choi_roundtrip_s3_12():
    """[O3] Kraus -> Choi -> Kraus round-trip preserves channel action."""
    rng = np.random.default_rng(89)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    choi = Choi(chan)
    chan2 = Kraus(choi)
    rho = np.array([[0.6, 0.1 + 0.2j], [0.1 - 0.2j, 0.4]], dtype=complex)
    np.testing.assert_allclose(_channel_action(chan.data, rho), _channel_action(chan2.data, rho), rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_superop_roundtrip_s3_13():
    """[O3] Kraus -> SuperOp -> Kraus round-trip preserves channel action."""
    rng = np.random.default_rng(97)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    so = SuperOp(chan)
    chan2 = Kraus(so)
    rho = np.array([[0.5, 0.3j], [-0.3j, 0.5]], dtype=complex)
    np.testing.assert_allclose(_channel_action(chan.data, rho), _channel_action(chan2.data, rho), rtol=1e-10, atol=1e-12)

def test_qsc_r1_conjugate_channel_action_s3_14():
    """[O1] conjugate channel action equals conj of original action on conj(rho)."""
    rng = np.random.default_rng(101)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    conj_chan = chan.conjugate()
    rho = np.array([[0.7, 0.2 + 0.1j], [0.2 - 0.1j, 0.3]], dtype=complex)
    out_conj = _channel_action(conj_chan.data, rho)
    expected = np.conj(_channel_action(kl, np.conj(rho)))
    np.testing.assert_allclose(out_conj, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_compose_with_qargs_s3_15():
    """compose with qargs routes through SuperOp path."""
    rng = np.random.default_rng(109)
    d = 2
    Z1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Z2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q1, R1 = np.linalg.qr(Z1)
    Q2, R2 = np.linalg.qr(Z2)
    U1 = Q1 * (np.diag(R1) / np.abs(np.diag(R1)))
    U2 = Q2 * (np.diag(R2) / np.abs(np.diag(R2)))
    c1 = Kraus([U1])
    c2 = Kraus([U2])
    composed = c1.compose(c2, qargs=[0])
    assert isinstance(composed, Kraus)
    so_expected = SuperOp(c1).compose(SuperOp(c2), qargs=[0])
    np.testing.assert_allclose(SuperOp(composed).data, so_expected.data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_with_non_kraus_input_s3_16():
    """tensor accepts non-Kraus input by converting."""
    rng = np.random.default_rng(113)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    U = Q * (np.diag(R) / np.abs(np.diag(R)))
    c1 = Kraus([U])
    c2 = c1.tensor(Operator(U))
    assert c2._op_shape.shape == (4, 4)

def test_qsc_r1_expand_with_non_kraus_input_s3_17():
    """expand accepts non-Kraus input by converting."""
    rng = np.random.default_rng(127)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    U = Q * (np.diag(R) / np.abs(np.diag(R)))
    c1 = Kraus([U])
    c2 = c1.expand(Operator(U))
    assert c2._op_shape.shape == (4, 4)

def test_qsc_r1_add_with_non_channel_s3_18():
    """__add__ with non-QuantumChannel converts via Choi."""
    rng = np.random.default_rng(131)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    U = Q * (np.diag(R) / np.abs(np.diag(R)))
    c1 = Kraus([U])
    added = c1 + Operator(U)
    assert isinstance(added, Kraus)

def test_qsc_r1_sub_with_non_channel_s3_19():
    """__sub__ with non-QuantumChannel converts via Choi."""
    rng = np.random.default_rng(137)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    U = Q * (np.diag(R) / np.abs(np.diag(R)))
    c1 = Kraus([U])
    subbed = c1 - Operator(U)
    assert isinstance(subbed, Kraus)

def test_qsc_r1_init_with_dims_s3_20():
    """Constructor with explicit input/output dims."""
    k = np.eye(4, dtype=complex)
    chan = Kraus([k], input_dims=(2, 2), output_dims=(2, 2))
    assert chan._op_shape.shape == (4, 4)
    assert chan.input_dims() == (2, 2)
    assert chan.output_dims() == (2, 2)

def test_qsc_r1_init_tuple_with_none_right_s3_21():
    """Constructor with (left, None) tuple."""
    rng = np.random.default_rng(139)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    chan = Kraus((kl, None))
    assert chan._data[1] is None
    np.testing.assert_allclose(chan.data[0], kl[0], rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_tuple_left_dimension_mismatch_s3_22():
    """Constructor raises when left Kraus ops have different shapes."""
    k1 = np.eye(2, dtype=complex)
    k2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus(([k1, k2], None))

def test_qsc_r1_init_empty_list_raises_s3_23():
    """Constructor raises for empty list."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_qsc_r1_init_empty_tuple_raises_s3_24():
    """Constructor raises for empty tuple."""
    with pytest.raises(QiskitError):
        Kraus(([], None))

def test_qsc_r1_compose_left_right_data_s3_25():
    """compose with both left and right data exercises all branches."""
    rng = np.random.default_rng(149)
    d = 2
    ka_l = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    chan_a = Kraus(ka_l)
    kb_l = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    kb_r = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    chan_b = Kraus((kb_l, kb_r))
    composed = chan_a.compose(chan_b)
    assert isinstance(composed, Kraus)
    so_expected = SuperOp(chan_a).compose(SuperOp(chan_b))
    np.testing.assert_allclose(SuperOp(composed).data, so_expected.data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_left_right_data_s3_26():
    """tensor with mixed left/right data exercises all branches."""
    rng = np.random.default_rng(151)
    d = 2
    ka_l = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    chan_a = Kraus(ka_l)
    kb_l = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    kb_r = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    chan_b = Kraus((kb_l, kb_r))
    t = chan_a.tensor(chan_b)
    assert isinstance(t, Kraus)
    so_expected = SuperOp(chan_a).tensor(SuperOp(chan_b))
    np.testing.assert_allclose(SuperOp(t).data, so_expected.data, rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _channel_action_s4(kraus_ops, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        out = out + k @ rho @ k.conj().T
    return out

def test_qsc_r1_transpose_channel_action_s4_1():
    """[O1] transpose channel action equals direct action of transposed Kraus."""
    rng = np.random.default_rng(103)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    tr_chan = chan.transpose()
    rho = np.array([[0.6, 0.15 + 0.25j], [0.15 - 0.25j, 0.4]], dtype=complex)
    out_tr = _channel_action_s4(tr_chan.data, rho)
    expected = _channel_action_s4([np.transpose(k) for k in kl], rho)
    np.testing.assert_allclose(out_tr, expected, rtol=1e-10, atol=1e-12)
    out_orig = _channel_action_s4(kl, rho)
    assert not np.allclose(out_tr, out_orig)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _complex_kraus_pair(seed=42, d=2):
    """Return (kraus_l, kraus_r) with generic complex non-degenerate entries."""
    rng = np.random.default_rng(seed)
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kr = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    return (kl, kr)

def _complex_kraus_single(seed=7, d=2):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]

def test_qsc_r2_adjoint_equivariance_choi_s5_1():
    """Adjoint of Kraus matches adjoint of Choi representation."""
    kl, kr = _complex_kraus_pair(seed=83)
    chan = Kraus((kl, kr))
    adj = chan.adjoint()
    choi_adj = Choi(chan).adjoint()
    np.testing.assert_allclose(Choi(adj).data, choi_adj.data, rtol=1e-10, atol=1e-10)

def test_qsc_r2_conjugate_equivariance_choi_s5_2():
    """Conjugate of Kraus matches conjugate of Choi representation."""
    kl, kr = _complex_kraus_pair(seed=89)
    chan = Kraus((kl, kr))
    conj = chan.conjugate()
    choi_conj = Choi(chan).conjugate()
    np.testing.assert_allclose(Choi(conj).data, choi_conj.data, rtol=1e-10, atol=1e-10)

def test_qsc_r2_transpose_equivariance_choi_s5_3():
    """Transpose of Kraus matches transpose of Choi representation."""
    kl, kr = _complex_kraus_pair(seed=97)
    chan = Kraus((kl, kr))
    tr = chan.transpose()
    choi_tr = Choi(chan).transpose()
    np.testing.assert_allclose(Choi(tr).data, choi_tr.data, rtol=1e-10, atol=1e-10)

def test_qsc_r2_multiply_invalid_raises_s5_4():
    """_multiply with non-number raises QiskitError."""
    kl = _complex_kraus_single(seed=151)
    chan = Kraus(kl)
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r2_is_cptp_false_for_non_cptp_s5_5():
    """is_cptp returns False for a non-trace-preserving Kraus set."""
    rng = np.random.default_rng(157)
    kl = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))]
    chan = Kraus(kl)
    assert chan.is_cptp() is False

def test_qsc_r2_is_cptp_true_for_unitary_s5_6():
    """is_cptp returns True for a unitary channel."""
    rng = np.random.default_rng(163)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    chan = Kraus([U])
    assert chan.is_cptp() is True

def test_qsc_r2_evolve_matches_explicit_action_s5_7():
    """_evolve on DensityMatrix matches explicit Kraus sum."""
    rng = np.random.default_rng(167)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    dm = DensityMatrix(rho)
    kl = _complex_kraus_single(seed=173)
    chan = Kraus(kl)
    out = chan._evolve(dm)
    expected = sum((k @ rho @ k.conj().T for k in kl))
    np.testing.assert_allclose(out.data, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_init_single_matrix_ndarray_s5_8():
    """__init__ with a single 2D ndarray wraps as one Kraus operator."""
    rng = np.random.default_rng(179)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    chan = Kraus(M)
    assert len(chan.data) == 1
    np.testing.assert_allclose(chan.data[0], M, rtol=1e-12, atol=1e-12)

def test_qsc_r2_init_list_dimension_mismatch_raises_s5_9():
    """__init__ with list of mismatched shapes raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([np.eye(2, dtype=complex), np.eye(3, dtype=complex)])

def test_qsc_r2_init_invalid_input_raises_s5_10():
    """__init__ with invalid input type raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('invalid')

def test_qsc_r2_compose_front_flag_swaps_order_s5_11():
    """compose with front=True swaps composition order."""
    kl_a = _complex_kraus_single(seed=181)
    kl_b = _complex_kraus_single(seed=191)
    a = Kraus(kl_a)
    b = Kraus(kl_b)
    res_back = a.compose(b, front=False)
    res_front = a.compose(b, front=True)
    res_swapped = b.compose(a, front=False)
    for got, exp in zip(res_front.data, res_swapped.data):
        np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10)
    assert not np.allclose(res_back.data[0], res_front.data[0])

def test_qsc_r2_add_choi_consistency_s5_12():
    """__add__ matches Choi addition."""
    kl_a = _complex_kraus_single(seed=193)
    kl_b = _complex_kraus_single(seed=197)
    a = Kraus(kl_a)
    b = Kraus(kl_b)
    res = a + b
    expected = Choi(a)._add(Choi(b))
    np.testing.assert_allclose(Choi(res).data, expected.data, rtol=1e-10, atol=1e-10)

def test_qsc_r2_sub_choi_consistency_s5_13():
    """__sub__ matches Choi subtraction."""
    kl_a = _complex_kraus_single(seed=199)
    kl_b = _complex_kraus_single(seed=211)
    a = Kraus(kl_a)
    b = Kraus(kl_b)
    res = a - b
    expected = Choi(a)._add(Choi(b)._multiply(-1))
    np.testing.assert_allclose(Choi(res).data, expected.data, rtol=1e-10, atol=1e-10)

def test_qsc_r2_is_matrix_helper_s5_14():
    """_is_matrix returns True for 2D arrays, False otherwise."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix(np.array([1.0, 2.0])) is False

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _complex_kraus_pair_s6(seed=42, d=2):
    """Return (kraus_l, kraus_r) with generic complex non-degenerate entries."""
    rng = np.random.default_rng(seed)
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kr = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    return (kl, kr)

def _complex_kraus_single_s6(seed=7, d=2):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]

def test_qsc_r2_init_right_dimension_mismatch_raises_s6_1():
    """L134: error when right Kraus operators have different dimensions.

    The implementation may raise QiskitError or ValueError depending on
    how numpy handles the inhomogeneous array; accept either.
    """
    kl = [np.eye(2, dtype=complex), np.eye(2, dtype=complex)]
    kr_bad = [np.eye(2, dtype=complex), np.eye(3, dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((kl, kr_bad))
