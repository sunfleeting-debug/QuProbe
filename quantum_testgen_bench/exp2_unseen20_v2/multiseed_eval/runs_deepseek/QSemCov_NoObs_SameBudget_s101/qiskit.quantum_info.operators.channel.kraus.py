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
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_general(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _channel_action(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus(kraus_ops):
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        v = K.reshape(-1, order='F')
        choi += np.outer(v, v.conj())
    return choi

def test_qsc_noobs_r1_is_matrix_true_2d_s3_1():
    A = _rand_general(2, seed=1)
    assert _is_matrix(A) is True
    assert _is_matrix(A.tolist()) is True

def test_qsc_noobs_r1_is_matrix_false_1d_and_3d_s3_2():
    v = np.array([1.0, 2.0, 3.0])
    assert _is_matrix(v) is False
    stack = np.stack([_rand_general(2, seed=2), _rand_general(2, seed=3)])
    assert _is_matrix(stack) is False

def test_qsc_noobs_r1_init_single_matrix_and_data_s3_3():
    K = _rand_general(2, seed=4)
    ch = Kraus(K)
    assert isinstance(ch.data, list)
    assert len(ch.data) == 1
    np.testing.assert_allclose(ch.data[0], K, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_init_list_of_kraus_and_action_s3_4():
    K0 = _rand_general(2, seed=5)
    K1 = _rand_general(2, seed=6)
    ch = Kraus([K0, K1])
    assert len(ch.data) == 2
    np.testing.assert_allclose(ch.data[0], K0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ch.data[1], K1, rtol=1e-12, atol=1e-12)
    rho = _rand_density(2, seed=7)
    out = ch._evolve(DensityMatrix(rho))
    expected = _channel_action([K0, K1], rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_tuple_left_right_s3_5():
    K0 = _rand_general(2, seed=8)
    K1 = _rand_general(2, seed=9)
    L0 = _rand_general(2, seed=10)
    L1 = _rand_general(2, seed=11)
    ch = Kraus(([K0, K1], [L0, L1]))
    assert isinstance(ch.data, tuple)
    assert len(ch.data) == 2
    np.testing.assert_allclose(ch.data[0][0], K0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ch.data[1][1], L1, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_init_tuple_right_none_s3_6():
    K0 = _rand_general(2, seed=12)
    K1 = _rand_general(2, seed=13)
    ch = Kraus(([K0, K1], None))
    assert isinstance(ch.data, list)
    assert len(ch.data) == 2

def test_qsc_noobs_r1_init_mismatched_kraus_dims_raises_s3_7():
    K0 = _rand_general(2, seed=14)
    K1 = _rand_general(3, seed=15)
    with pytest.raises(QiskitError):
        Kraus([K0, K1])

def test_qsc_noobs_r1_init_invalid_input_raises_s3_8():
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_qsc_noobs_r1_init_from_operator_s3_9():
    U = _rand_unitary(2, seed=16)
    ch = Kraus(Operator(U))
    assert len(ch.data) == 1
    np.testing.assert_allclose(ch.data[0], U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_from_choi_roundtrip_s3_10():
    K0 = _rand_general(2, seed=17)
    K1 = _rand_general(2, seed=18)
    ch = Kraus([K0, K1])
    choi = Choi(ch)
    ch2 = Kraus(choi)
    rho = _rand_density(2, seed=19)
    out1 = ch._evolve(DensityMatrix(rho))
    out2 = ch2._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(out1.data, out2.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_from_superop_roundtrip_s3_11():
    K0 = _rand_general(2, seed=20)
    K1 = _rand_general(2, seed=21)
    ch = Kraus([K0, K1])
    sop = SuperOp(ch)
    ch2 = Kraus(sop)
    rho = _rand_density(2, seed=22)
    out1 = ch._evolve(DensityMatrix(rho))
    out2 = ch2._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(out1.data, out2.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_is_cptp_true_unitary_s3_12():
    U = _rand_unitary(2, seed=23)
    ch = Kraus([U])
    assert ch.is_cptp() is True

def test_qsc_noobs_r1_is_cptp_true_amplitude_damping_s3_13():
    gamma = 0.3
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    ch = Kraus([K0, K1])
    assert ch.is_cptp() is True

def test_qsc_noobs_r1_is_cptp_false_non_tp_s3_14():
    K0 = _rand_general(2, seed=24)
    ch = Kraus([K0])
    assert ch.is_cptp() is False

def test_qsc_noobs_r1_is_cptp_false_left_right_s3_15():
    K0 = _rand_unitary(2, seed=25)
    L0 = _rand_unitary(2, seed=26)
    ch = Kraus(([K0], [L0]))
    assert ch.is_cptp() is False

def test_qsc_noobs_r1_compose_left_right_s3_16():
    K0 = _rand_general(2, seed=53)
    L0 = _rand_general(2, seed=54)
    ch1 = Kraus(([K0], [L0]))
    ch2 = Kraus([_rand_unitary(2, seed=55)])
    comp = ch1.compose(ch2)
    assert isinstance(comp.data, tuple)
    assert len(comp.data) == 2

def test_qsc_noobs_r1_tensor_exact_action_s3_17():
    K0 = _rand_general(2, seed=56)
    K1 = _rand_general(2, seed=57)
    L0 = _rand_general(2, seed=58)
    L1 = _rand_general(2, seed=59)
    ch1 = Kraus([K0, K1])
    ch2 = Kraus([L0, L1])
    ten = ch1.tensor(ch2)
    rho1 = _rand_density(2, seed=60)
    rho2 = _rand_density(2, seed=61)
    rho = np.kron(rho1, rho2)
    out = ten._evolve(DensityMatrix(rho))
    expected = np.kron(_channel_action([K0, K1], rho1), _channel_action([L0, L1], rho2))
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_expand_exact_action_s3_18():
    K0 = _rand_general(2, seed=62)
    K1 = _rand_general(2, seed=63)
    L0 = _rand_general(2, seed=64)
    L1 = _rand_general(2, seed=65)
    ch1 = Kraus([K0, K1])
    ch2 = Kraus([L0, L1])
    exp = ch1.expand(ch2)
    rho1 = _rand_density(2, seed=66)
    rho2 = _rand_density(2, seed=67)
    rho = np.kron(rho1, rho2)
    out = exp._evolve(DensityMatrix(rho))
    expected = np.kron(_channel_action([L0, L1], rho1), _channel_action([K0, K1], rho2))
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_with_operator_s3_19():
    K0 = _rand_general(2, seed=68)
    K1 = _rand_general(2, seed=69)
    U = _rand_unitary(2, seed=70)
    ch = Kraus([K0, K1])
    ten = ch.tensor(Operator(U))
    rho1 = _rand_density(2, seed=71)
    rho2 = _rand_density(2, seed=72)
    rho = np.kron(rho1, rho2)
    out = ten._evolve(DensityMatrix(rho))
    expected = np.kron(_channel_action([K0, K1], rho1), U @ rho2 @ U.conj().T)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_left_right_s3_20():
    K0 = _rand_general(2, seed=73)
    L0 = _rand_general(2, seed=74)
    ch1 = Kraus(([K0], [L0]))
    ch2 = Kraus([_rand_unitary(2, seed=75)])
    ten = ch1.tensor(ch2)
    assert isinstance(ten.data, tuple)
    assert len(ten.data) == 2

def test_qsc_noobs_r1_add_exact_choi_s3_21():
    K0 = _rand_general(2, seed=76)
    K1 = _rand_general(2, seed=77)
    L0 = _rand_general(2, seed=78)
    L1 = _rand_general(2, seed=79)
    ch1 = Kraus([K0, K1])
    ch2 = Kraus([L0, L1])
    added = ch1 + ch2
    expected_choi = Choi(ch1).data + Choi(ch2).data
    np.testing.assert_allclose(Choi(added).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sub_exact_choi_s3_22():
    K0 = _rand_general(2, seed=80)
    K1 = _rand_general(2, seed=81)
    L0 = _rand_general(2, seed=82)
    L1 = _rand_general(2, seed=83)
    ch1 = Kraus([K0, K1])
    ch2 = Kraus([L0, L1])
    subbed = ch1 - ch2
    expected_choi = Choi(ch1).data - Choi(ch2).data
    np.testing.assert_allclose(Choi(subbed).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_with_operator_s3_23():
    K0 = _rand_general(2, seed=84)
    K1 = _rand_general(2, seed=85)
    U = _rand_unitary(2, seed=86)
    ch = Kraus([K0, K1])
    added = ch + Operator(U)
    expected_choi = Choi(ch).data + Choi(Operator(U)).data
    np.testing.assert_allclose(Choi(added).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_negative_scalar_s3_24():
    K0 = _rand_general(2, seed=89)
    K1 = _rand_general(2, seed=90)
    ch = Kraus([K0, K1])
    scaled = ch._multiply(-1.0)
    expected_choi = Choi(ch).data * -1.0
    np.testing.assert_allclose(Choi(scaled).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_complex_scalar_s3_25():
    K0 = _rand_general(2, seed=91)
    K1 = _rand_general(2, seed=92)
    ch = Kraus([K0, K1])
    z = 1j
    scaled = ch._multiply(z)
    expected_choi = Choi(ch).data * z
    np.testing.assert_allclose(Choi(scaled).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_invalid_raises_s3_26():
    K0 = _rand_general(2, seed=95)
    ch = Kraus([K0])
    with pytest.raises(QiskitError):
        ch._multiply('not a number')

def test_qsc_noobs_r1_evolve_density_matrix_exact_s3_27():
    K0 = _rand_general(2, seed=96)
    K1 = _rand_general(2, seed=97)
    ch = Kraus([K0, K1])
    rho = _rand_density(2, seed=98)
    out = ch._evolve(DensityMatrix(rho))
    expected = _channel_action([K0, K1], rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_amplitude_damping_ground_state_s3_28():
    gamma = 0.4
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    ch = Kraus([K0, K1])
    rho = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    out = ch._evolve(DensityMatrix(rho))
    expected = np.array([[gamma, 0.0], [0.0, 1 - gamma]], dtype=complex)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_preserves_trace_s3_29():
    K0 = _rand_unitary(2, seed=99)
    K1 = _rand_unitary(2, seed=100)
    ch = Kraus([K0 / np.sqrt(2), K1 / np.sqrt(2)])
    rho = _rand_density(2, seed=101)
    out = ch._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_roundtrip_kraus_choi_superop_s3_30():
    K0 = _rand_general(2, seed=102)
    K1 = _rand_general(2, seed=103)
    ch = Kraus([K0, K1])
    choi = Choi(ch)
    sop = SuperOp(choi)
    ch2 = Kraus(sop)
    rho = _rand_density(2, seed=104)
    out1 = ch._evolve(DensityMatrix(rho))
    out2 = ch2._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(out1.data, out2.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_choi_matches_kraus_choi_formula_s3_31():
    K0 = _rand_general(2, seed=105)
    K1 = _rand_general(2, seed=106)
    ch = Kraus([K0, K1])
    choi = Choi(ch)
    expected = _choi_from_kraus([K0, K1])
    np.testing.assert_allclose(choi.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_qubit_tensor_channel_action_s3_32():
    U1 = _rand_unitary(2, seed=107)
    U2 = _rand_unitary(2, seed=108)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    ten = ch1.tensor(ch2)
    rho1 = _rand_density(2, seed=109)
    rho2 = _rand_density(2, seed=110)
    rho = np.kron(rho1, rho2)
    out = ten._evolve(DensityMatrix(rho))
    expected = np.kron(U1 @ rho1 @ U1.conj().T, U2 @ rho2 @ U2.conj().T)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_complex_phase_kraus_action_s3_33():
    K0 = np.array([[1.0, 0.0], [0.0, np.exp(1j * np.pi / 3)]], dtype=complex)
    K1 = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=complex)
    ch = Kraus([K0, K1])
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    out = ch._evolve(DensityMatrix(rho))
    expected = K0 @ rho @ K0.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(out.data))) > 0.001

def test_qsc_noobs_r1_is_cptp_tolerance_s3_34():
    K0 = _rand_unitary(2, seed=114)
    ch = Kraus([K0])
    assert ch.is_cptp(atol=1e-08, rtol=1e-08) is True
    K_pert = K0 * (1.0 + 0.001)
    ch_pert = Kraus([K_pert])
    assert ch_pert.is_cptp(atol=1e-08, rtol=1e-08) is False

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_density_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_general_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _channel_action_s4(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus_s4(kraus_ops):
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        v = K.reshape(-1, order='F')
        choi += np.outer(v, v.conj())
    return choi

def test_qsc_noobs_r1_conjugate_exact_s4_1():
    K0 = _rand_general_s4(2, seed=27)
    K1 = _rand_general_s4(2, seed=28)
    ch = Kraus([K0, K1])
    cch = ch.conjugate()
    expected_choi = _choi_from_kraus_s4([np.conj(K0), np.conj(K1)])
    np.testing.assert_allclose(Choi(cch).data, expected_choi, rtol=1e-06, atol=1e-07)
    rho = _rand_density_s4(2, seed=31)
    out = cch._evolve(DensityMatrix(rho))
    expected = _channel_action_s4([np.conj(K0), np.conj(K1)], rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(Choi(cch).data, Choi(ch).data)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_unitary_s5(d, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s5(d, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rand_general_s5(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _channel_action_s5(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def _choi_from_kraus_s5(kraus_ops):
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for k in kraus_ops:
        vec = k.reshape(-1, order='F')
        choi += np.outer(vec, vec.conj())
    return choi

def test_qsc_noobs_r2_init_tuple_left_mismatch_raises_s5_1():
    """Line 125: tuple (left_list, None) with mismatched left Kraus shapes."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([k0, k1], None))

def test_qsc_noobs_r2_init_tuple_valid_left_right_roundtrip_s5_2():
    """Valid tuple (left, right) with matching shapes stores both sides."""
    k0 = _rand_general_s5(2, 11)
    k1 = _rand_general_s5(2, 12)
    r0 = _rand_general_s5(2, 13)
    r1 = _rand_general_s5(2, 14)
    chan = Kraus(([k0, k1], [r0, r1]))
    left, right = chan.data
    np.testing.assert_allclose(left[0], k0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(left[1], k1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(right[0], r0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(right[1], r1, rtol=1e-06, atol=1e-07)
    assert chan.is_cptp() is False

def test_qsc_noobs_r2_compose_choi_matches_kraus_s5_3():
    """Choi of composed Kraus channel equals Choi of composed SuperOp."""
    u1 = _rand_unitary_s5(2, 111)
    u2 = _rand_unitary_s5(2, 112)
    chan_a = Kraus([u1])
    chan_b = Kraus([u2])
    comp = chan_a.compose(chan_b, front=False)
    choi_kraus = Choi(comp).data
    choi_super = Choi(SuperOp(chan_a).compose(SuperOp(chan_b), front=False)).data
    np.testing.assert_allclose(choi_kraus, choi_super, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_negative_scalar_uses_choi_path_s5_4():
    """Negative scalar multiply goes through Choi and yields valid Kraus."""
    k0 = _rand_general_s5(2, 151)
    k1 = _rand_general_s5(2, 152)
    chan = Kraus([k0, k1])
    scaled = chan._multiply(-1.0)
    choi_scaled = Choi(scaled).data
    choi_expected = Choi(chan).data * -1.0
    np.testing.assert_allclose(choi_scaled, choi_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_non_number_raises_s5_5():
    """Non-number multiply raises QiskitError."""
    chan = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError, match='other is not a number'):
        chan._multiply('not a number')

def test_qsc_noobs_r2_is_cptp_identity_and_non_tp_s5_6():
    """is_cptp True for identity Kraus, False for non-trace-preserving."""
    ident = Kraus([np.eye(2, dtype=complex)])
    assert ident.is_cptp() is True
    non_tp = Kraus([2.0 * np.eye(2, dtype=complex)])
    assert non_tp.is_cptp() is False

def test_qsc_noobs_r2_evolve_matches_explicit_channel_action_s5_7():
    """Kraus._evolve on a complex density matrix matches explicit sum."""
    u = _rand_unitary_s5(2, 161)
    chan = Kraus([u])
    rho = _rand_density_s5(2, 162)
    out = chan._evolve(DensityMatrix(rho))
    expected = u @ rho @ u.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_tensor_and_expand_choi_consistency_s5_8():
    """Tensor/expand Kraus channels match Choi tensor/expand."""
    u1 = _rand_unitary_s5(2, 171)
    u2 = _rand_unitary_s5(2, 172)
    chan_a = Kraus([u1])
    chan_b = Kraus([u2])
    tens = chan_a.tensor(chan_b)
    choi_tens = Choi(tens).data
    choi_expected = Choi(chan_a).tensor(Choi(chan_b)).data
    np.testing.assert_allclose(choi_tens, choi_expected, rtol=1e-06, atol=1e-07)
    exp = chan_a.expand(chan_b)
    choi_exp = Choi(exp).data
    choi_exp_expected = Choi(chan_a).expand(Choi(chan_b)).data
    np.testing.assert_allclose(choi_exp, choi_exp_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_add_and_sub_choi_consistency_s5_9():
    """Kraus __add__/__sub__ match Choi addition/subtraction."""
    u1 = _rand_unitary_s5(2, 181)
    u2 = _rand_unitary_s5(2, 182)
    chan_a = Kraus([u1])
    chan_b = Kraus([u2])
    added = chan_a + chan_b
    choi_added = Choi(added).data
    choi_expected = Choi(chan_a).data + Choi(chan_b).data
    np.testing.assert_allclose(choi_added, choi_expected, rtol=1e-06, atol=1e-07)
    subbed = chan_a - chan_b
    choi_subbed = Choi(subbed).data
    choi_sub_expected = Choi(chan_a).data - Choi(chan_b).data
    np.testing.assert_allclose(choi_subbed, choi_sub_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_qargs_path_matches_superop_s5_10():
    """compose with qargs routes through SuperOp and matches SuperOp.compose."""
    u1 = _rand_unitary_s5(2, 201)
    u2 = _rand_unitary_s5(2, 202)
    chan_a = Kraus([u1])
    chan_b = Kraus([u2])
    comp = chan_a.compose(chan_b, qargs=[0], front=False)
    super_comp = SuperOp(chan_a).compose(SuperOp(chan_b), qargs=[0], front=False)
    np.testing.assert_allclose(Choi(comp).data, Choi(super_comp).data, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_unitary_s6(d, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s6(d, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rand_general_s6(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _channel_action_s6(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def _choi_from_kraus_s6(kraus_ops):
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for k in kraus_ops:
        vec = k.reshape(-1, order='F')
        choi += np.outer(vec, vec.conj())
    return choi

def _kraus_list(chan):
    """Return the left Kraus list from a Kraus channel's data."""
    data = chan.data
    if isinstance(data, tuple):
        return data[0]
    return data

def test_qsc_noobs_r2_init_tuple_left_right_equal_collapses_to_none_s6_1():
    """When left and right Kraus lists are equal, right side is dropped."""
    k0 = _rand_general_s6(2, 21)
    k1 = _rand_general_s6(2, 22)
    chan = Kraus(([k0, k1], [k0.copy(), k1.copy()]))
    data = chan.data
    if isinstance(data, tuple):
        left, right = data
        assert right is None
    else:
        left = data
    np.testing.assert_allclose(left[0], k0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(left[1], k1, rtol=1e-06, atol=1e-07)
