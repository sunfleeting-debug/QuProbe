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

def _choi_from_kraus(ops):
    d = ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for k in ops:
        v = k.reshape(-1, order='F')
        choi += np.outer(v, v.conj())
    return choi

def test_qsc_r1_conjugate_complex_non_degenerate_s3_1():
    """[AIC-UNREACHED] L202: k.conj() on kraus_r with complex non-degenerate input."""
    ops = _complex_kraus_ops(seed=1, d=2, n=2)
    left = ops
    right = [op + 0.3j * np.eye(2) for op in ops]
    ch = Kraus((left, right))
    assert ch._data[1] is not None
    conj = ch.conjugate()
    for k, kc in zip(ch._data[0], conj._data[0]):
        np.testing.assert_allclose(kc, np.conj(k), rtol=1e-12, atol=1e-12)
    for k, kc in zip(ch._data[1], conj._data[1]):
        np.testing.assert_allclose(kc, np.conj(k), rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(np.imag(conj._data[0][0]))) > 0.001
    back = conj.conjugate()
    for k, kb in zip(ch._data[0], back._data[0]):
        np.testing.assert_allclose(kb, k, rtol=1e-12, atol=1e-12)

def test_qsc_r1_transpose_complex_non_degenerate_s3_2():
    """[AIC-UNREACHED] L212: np.transpose on kraus_r with complex non-degenerate input."""
    ops = _complex_kraus_ops(seed=2, d=2, n=2)
    left = ops
    right = [op + 0.5j * np.eye(2) for op in ops]
    ch = Kraus((left, right))
    tr = ch.transpose()
    for k, kt in zip(ch._data[0], tr._data[0]):
        np.testing.assert_allclose(kt, np.transpose(k), rtol=1e-12, atol=1e-12)
    for k, kt in zip(ch._data[1], tr._data[1]):
        np.testing.assert_allclose(kt, np.transpose(k), rtol=1e-12, atol=1e-12)
    assert not np.allclose(tr._data[0][0], ch._data[0][0])
    back = tr.transpose()
    for k, kb in zip(ch._data[0], back._data[0]):
        np.testing.assert_allclose(kb, k, rtol=1e-12, atol=1e-12)

def test_qsc_r1_adjoint_complex_non_degenerate_s3_3():
    """[AIC-UNREACHED] L222: np.conj(np.transpose(k)) on kraus_r with complex input."""
    ops = _complex_kraus_ops(seed=3, d=2, n=2)
    left = ops
    right = [op + 0.7j * np.eye(2) for op in ops]
    ch = Kraus((left, right))
    adj = ch.adjoint()
    for k, ka in zip(ch._data[0], adj._data[0]):
        np.testing.assert_allclose(ka, np.conj(np.transpose(k)), rtol=1e-12, atol=1e-12)
    for k, ka in zip(ch._data[1], adj._data[1]):
        np.testing.assert_allclose(ka, np.conj(np.transpose(k)), rtol=1e-12, atol=1e-12)
    assert not np.allclose(adj._data[0][0], ch._data[0][0])
    back = adj.adjoint()
    for k, kb in zip(ch._data[0], back._data[0]):
        np.testing.assert_allclose(kb, k, rtol=1e-12, atol=1e-12)

def test_qsc_r1_adjoint_collapsed_distinguishing_input_s3_4():
    """[AIC-COLLAPSED] L220: np.conj(np.transpose(k)) must not collapse to identity.

    Use a complex non-Hermitian, non-symmetric Kraus operator so that
    adjoint strictly changes the matrix.
    """
    rng = np.random.default_rng(7)
    K = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ch = Kraus([K])
    adj = ch.adjoint()
    expected = np.conj(np.transpose(K))
    np.testing.assert_allclose(adj._data[0][0], expected, rtol=1e-12, atol=1e-12)
    assert not np.allclose(adj._data[0][0], K)
    assert not np.allclose(adj._data[0][0], np.conj(K))
    assert np.max(np.abs(np.imag(adj._data[0][0]))) > 0.001

def test_qsc_r1_init_single_matrix_and_list_s3_5():
    rng = np.random.default_rng(11)
    K = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ch = Kraus(K)
    assert len(ch.data) == 1
    np.testing.assert_allclose(ch.data[0], K, rtol=1e-12, atol=1e-12)
    K2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ch2 = Kraus([K, K2])
    assert len(ch2.data) == 2
    np.testing.assert_allclose(ch2.data[0], K, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ch2.data[1], K2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_dimension_mismatch_raises_s3_6():
    K = np.eye(2, dtype=complex)
    Kbad = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([K, Kbad])

def test_qsc_r1_init_invalid_input_raises_s3_7():
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_qsc_r1_is_cptp_true_and_false_s3_8():
    U = Operator([[0, 1], [1, 0]]).data
    ch = Kraus([U])
    assert ch.is_cptp() is True
    K = np.eye(2, dtype=complex)
    ch2 = Kraus(([K], [2 * K]))
    assert ch2.is_cptp() is False
    ch3 = Kraus([0.5 * np.eye(2, dtype=complex)])
    assert ch3.is_cptp() is False

def test_qsc_r1_compose_matches_choi_s3_9():
    rng = np.random.default_rng(31)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T + B @ B.conj().T)
    A, B = (A / np.sqrt(s), B / np.sqrt(s))
    ch1 = Kraus([A, B])
    C = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    D = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s2 = np.trace(C @ C.conj().T + D @ D.conj().T)
    C, D = (C / np.sqrt(s2), D / np.sqrt(s2))
    ch2 = Kraus([C, D])
    composed = ch1.compose(ch2)
    np.testing.assert_allclose(Choi(composed).data, Choi(ch1).compose(Choi(ch2)).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_tensor_and_expand_s3_10():
    rng = np.random.default_rng(41)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch1 = Kraus([A])
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s2 = np.trace(B @ B.conj().T)
    B = B / np.sqrt(s2)
    ch2 = Kraus([B])
    t = ch1.tensor(ch2)
    np.testing.assert_allclose(t.data[0], np.kron(A, B), rtol=1e-12, atol=1e-12)
    e = ch1.expand(ch2)
    np.testing.assert_allclose(e.data[0], np.kron(B, A), rtol=1e-12, atol=1e-12)

def test_qsc_r1_add_and_sub_s3_11():
    rng = np.random.default_rng(51)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch1 = Kraus([A])
    ch2 = Kraus([A])
    added = ch1 + ch2
    np.testing.assert_allclose(Choi(added).data, Choi(ch1).data + Choi(ch2).data, rtol=1e-09, atol=1e-10)
    subbed = ch1 - ch2
    np.testing.assert_allclose(Choi(subbed).data, Choi(ch1).data - Choi(ch2).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_multiply_positive_scalar_s3_12():
    rng = np.random.default_rng(61)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    scaled = ch._multiply(4.0)
    np.testing.assert_allclose(scaled.data[0], 2.0 * A, rtol=1e-12, atol=1e-12)

def test_qsc_r1_multiply_negative_scalar_s3_13():
    rng = np.random.default_rng(71)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    scaled = ch._multiply(-1.0)
    np.testing.assert_allclose(Choi(scaled).data, Choi(ch)._multiply(-1.0).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_multiply_complex_scalar_s3_14():
    rng = np.random.default_rng(81)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    scaled = ch._multiply(1j)
    np.testing.assert_allclose(Choi(scaled).data, Choi(ch)._multiply(1j).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_multiply_invalid_raises_s3_15():
    ch = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError):
        ch._multiply('not a number')

def test_qsc_r1_is_matrix_helper_s3_16():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.zeros((2, 3))) is True
    assert _is_matrix(np.zeros(3)) is False
    assert _is_matrix([[1, 0], [0, 1]]) is True

def test_qsc_r1_data_property_left_right_s3_17():
    rng = np.random.default_rng(91)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ch = Kraus(([A], [B]))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], A, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data[1][0], B, rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_from_operator_s3_18():
    U = Operator([[0, 1], [1, 0]])
    ch = Kraus(U)
    assert ch.is_cptp()
    rho = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
    out = ch._evolve(DensityMatrix(rho))
    expected = U.data @ rho @ U.data.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r1_init_from_choi_s3_19():
    rng = np.random.default_rng(101)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    choi = Choi(ch)
    ch2 = Kraus(choi)
    np.testing.assert_allclose(Choi(ch2).data, choi.data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_init_from_superop_s3_20():
    rng = np.random.default_rng(111)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    so = SuperOp(ch)
    ch2 = Kraus(so)
    np.testing.assert_allclose(Choi(ch2).data, Choi(ch).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_conjugate_choi_consistency_s3_21():
    rng = np.random.default_rng(121)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    conj = ch.conjugate()
    np.testing.assert_allclose(Choi(conj).data, Choi(ch).conjugate().data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_transpose_choi_consistency_s3_22():
    rng = np.random.default_rng(131)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    tr = ch.transpose()
    np.testing.assert_allclose(Choi(tr).data, Choi(ch).transpose().data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_adjoint_choi_consistency_s3_23():
    rng = np.random.default_rng(141)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    adj = ch.adjoint()
    np.testing.assert_allclose(Choi(adj).data, Choi(ch).adjoint().data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_compose_front_s3_24():
    rng = np.random.default_rng(151)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch1 = Kraus([A])
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s2 = np.trace(B @ B.conj().T)
    B = B / np.sqrt(s2)
    ch2 = Kraus([B])
    front = ch1.compose(ch2, front=True)
    back = ch1.compose(ch2, front=False)
    np.testing.assert_allclose(Choi(front).data, Choi(ch1).compose(Choi(ch2), front=True).data, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(Choi(back).data, Choi(ch1).compose(Choi(ch2), front=False).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_tensor_with_non_kraus_s3_25():
    rng = np.random.default_rng(161)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    U = Operator([[0, 1], [1, 0]])
    t = ch.tensor(U)
    np.testing.assert_allclose(t.data[0], np.kron(A, U.data), rtol=1e-12, atol=1e-12)

def test_qsc_r1_expand_with_non_kraus_s3_26():
    rng = np.random.default_rng(171)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    U = Operator([[0, 1], [1, 0]])
    e = ch.expand(U)
    np.testing.assert_allclose(e.data[0], np.kron(U.data, A), rtol=1e-12, atol=1e-12)

def test_qsc_r1_add_with_non_channel_s3_27():
    rng = np.random.default_rng(181)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    U = Operator([[0, 1], [1, 0]])
    added = ch + U
    np.testing.assert_allclose(Choi(added).data, Choi(ch).data + Choi(U).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_sub_with_non_channel_s3_28():
    rng = np.random.default_rng(191)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    U = Operator([[0, 1], [1, 0]])
    subbed = ch - U
    np.testing.assert_allclose(Choi(subbed).data, Choi(ch).data - Choi(U).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_adjoint_roundtrip_choi_s3_29():
    rng = np.random.default_rng(211)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    adj = ch.adjoint()
    back = adj.adjoint()
    np.testing.assert_allclose(Choi(back).data, Choi(ch).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_conjugate_roundtrip_choi_s3_30():
    rng = np.random.default_rng(221)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    conj = ch.conjugate()
    back = conj.conjugate()
    np.testing.assert_allclose(Choi(back).data, Choi(ch).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_transpose_roundtrip_choi_s3_31():
    rng = np.random.default_rng(231)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s = np.trace(A @ A.conj().T)
    A = A / np.sqrt(s)
    ch = Kraus([A])
    tr = ch.transpose()
    back = tr.transpose()
    np.testing.assert_allclose(Choi(back).data, Choi(ch).data, rtol=1e-09, atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _random_unitary(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    diag = np.diagonal(r)
    ph = diag / np.abs(diag)
    return q * ph

def test_qsc_r1_evolve_matches_choi_action_s4_1():
    rng = np.random.default_rng(21)
    U = _random_unitary(rng, 2)
    V = _random_unitary(rng, 2)
    p = 0.3
    A = np.sqrt(p) * U
    B = np.sqrt(1.0 - p) * V
    ch = Kraus([A, B])
    assert ch.is_cptp()
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    dm = DensityMatrix(rho)
    out = ch._evolve(dm)
    expected = sum((K @ rho @ K.conj().T for K in [A, B]))
    np.testing.assert_allclose(out.data, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r1_evolve_with_qargs_s4_2():
    rng = np.random.default_rng(201)
    U = _random_unitary(rng, 2)
    ch = Kraus([U])
    rho = np.eye(4, dtype=complex) / 4
    out = ch._evolve(DensityMatrix(rho), qargs=[0])
    assert out.dims() == (2, 2)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-09, atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _non_cptp_kraus():
    """Build a Kraus channel with distinct left/right Kraus lists (non-CPTP)."""
    rng = np.random.default_rng(42)
    k0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    k1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    r0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    r1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    return Kraus(([k0, k1], [r0, r1]))

def _cptp_kraus(seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    M = A.conj().T @ A + B.conj().T @ B
    w, V = np.linalg.eigh(M)
    S = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    return Kraus([A @ S, B @ S])

def test_qsc_r2_init_left_mismatch_raises_s5_1():
    """Line 125: left Kraus list with mismatched shapes raises QiskitError."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([k0, k1], None))

def test_qsc_r2_compose_both_r_present_s5_2():
    """Line 253: both ka_r and kb_r present -> kab_r = [a @ b for a in ka_r for b in kb_r]."""
    ka = _non_cptp_kraus()
    kb = _non_cptp_kraus()
    assert ka._data[1] is not None
    assert kb._data[1] is not None
    res = ka.compose(kb)
    assert res._data[1] is not None
    ka_r = ka._data[1]
    kb_r = kb._data[1]
    expected_r = [np.dot(a, b) for a in ka_r for b in kb_r]
    got_r = res._data[1]
    assert len(got_r) == len(expected_r)
    for g, e in zip(got_r, expected_r):
        np.testing.assert_allclose(g, e, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_front_both_r_present_s5_3():
    """Line 253 with front=True: swap roles of self/other."""
    ka = _non_cptp_kraus()
    kb = _non_cptp_kraus()
    res = ka.compose(kb, front=True)
    assert res._data[1] is not None
    ka_r = ka._data[1]
    kb_r = kb._data[1]
    expected_r = [np.dot(a, b) for a in ka_r for b in kb_r]
    for g, e in zip(res._data[1], expected_r):
        np.testing.assert_allclose(g, e, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_ka_r_none_kb_r_present_s5_4():
    """Lines 280-284: ka_r None, kb_r present -> ka_r = ka_l, then kron."""
    ka = _cptp_kraus(seed=5)
    kb = _non_cptp_kraus()
    assert ka._data[1] is None
    assert kb._data[1] is not None
    res = ka.tensor(kb)
    assert res._data[1] is not None
    ka_l = ka._data[0]
    kb_r = kb._data[1]
    expected_r = [np.kron(a, b) for a in ka_l for b in kb_r]
    got_r = res._data[1]
    assert len(got_r) == len(expected_r)
    for g, e in zip(got_r, expected_r):
        np.testing.assert_allclose(g, e, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_kb_r_none_ka_r_present_s5_5():
    """Lines 280-284: kb_r None, ka_r present -> kb_r = kb_l, then kron."""
    ka = _non_cptp_kraus()
    kb = _cptp_kraus(seed=6)
    assert ka._data[1] is not None
    assert kb._data[1] is None
    res = ka.tensor(kb)
    assert res._data[1] is not None
    ka_r = ka._data[1]
    kb_l = kb._data[0]
    expected_r = [np.kron(a, b) for a in ka_r for b in kb_l]
    got_r = res._data[1]
    assert len(got_r) == len(expected_r)
    for g, e in zip(got_r, expected_r):
        np.testing.assert_allclose(g, e, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_both_r_present_s5_6():
    """Lines 280-284: both ka_r and kb_r present -> kron of right lists."""
    ka = _non_cptp_kraus()
    kb = _non_cptp_kraus()
    assert ka._data[1] is not None and kb._data[1] is not None
    res = ka.tensor(kb)
    assert res._data[1] is not None
    ka_r = ka._data[1]
    kb_r = kb._data[1]
    expected_r = [np.kron(a, b) for a in ka_r for b in kb_r]
    got_r = res._data[1]
    assert len(got_r) == len(expected_r)
    for g, e in zip(got_r, expected_r):
        np.testing.assert_allclose(g, e, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_both_none_r_s5_7():
    """Line 277-278: both None -> kab_r = None."""
    ka = _cptp_kraus(seed=8)
    kb = _cptp_kraus(seed=9)
    res = ka.tensor(kb)
    assert res._data[1] is None
    expected_l = [np.kron(a, b) for a in ka._data[0] for b in kb._data[0]]
    for g, e in zip(res._data[0], expected_l):
        np.testing.assert_allclose(g, e, rtol=1e-06, atol=1e-07)

def test_qsc_r2_expand_both_r_present_s5_8():
    """expand uses _tensor(other, self); exercise right-branch with non-CPTP."""
    ka = _non_cptp_kraus()
    kb = _non_cptp_kraus()
    res = ka.expand(kb)
    assert res._data[1] is not None
    kb_r = kb._data[1]
    ka_r = ka._data[1]
    expected_r = [np.kron(a, b) for a in kb_r for b in ka_r]
    for g, e in zip(res._data[1], expected_r):
        np.testing.assert_allclose(g, e, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_choi_roundtrip_s5_9():
    """Differential: Kraus.compose Choi equals Choi of composed Kraus."""
    ka = _non_cptp_kraus()
    kb = _non_cptp_kraus()
    res = ka.compose(kb)
    choi_res = Choi(res)
    choi_direct = Choi(ka).compose(Choi(kb))
    np.testing.assert_allclose(choi_res.data, choi_direct.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_choi_roundtrip_s5_10():
    """Differential: Kraus.tensor Choi equals Choi tensor of Kraus."""
    ka = _non_cptp_kraus()
    kb = _non_cptp_kraus()
    res = ka.tensor(kb)
    choi_res = Choi(res)
    choi_direct = Choi(ka).tensor(Choi(kb))
    np.testing.assert_allclose(choi_res.data, choi_direct.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_non_number_raises_s5_11():
    """Boundary: _multiply with non-number raises QiskitError."""
    ka = _cptp_kraus(seed=10)
    with pytest.raises(QiskitError, match='other is not a number'):
        ka._multiply('not a number')

def test_qsc_r2_init_list_mismatch_raises_s5_12():
    """Boundary: list of Kraus ops with mismatched shapes raises QiskitError."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([k0, k1])

def test_qsc_r2_is_cptp_non_cptp_false_s5_13():
    """Boundary: non-CPTP Kraus returns False for is_cptp."""
    ka = _non_cptp_kraus()
    assert ka.is_cptp() is False

def test_qsc_r2_is_cptp_cptp_true_s5_14():
    """Boundary: CPTP Kraus returns True for is_cptp."""
    ka = _cptp_kraus(seed=13)
    assert ka.is_cptp() is True

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _non_cptp_kraus_s6(seed=42):
    rng = np.random.default_rng(seed)
    k0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    k1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    r0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    r1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    return Kraus(([k0, k1], [r0, r1]))

def _cptp_kraus_s6(seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    M = A.conj().T @ A + B.conj().T @ B
    w, V = np.linalg.eigh(M)
    S = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    return Kraus([A @ S, B @ S])

def test_qsc_r2_init_right_mismatch_raises_s6_1():
    """Right Kraus list with mismatched shapes raises (ValueError or QiskitError)."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(2, dtype=complex)
    r0 = np.eye(2, dtype=complex)
    r1 = np.eye(3, dtype=complex)
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([k0, k1], [r0, r1]))

def test_qsc_r2_init_right_mismatch_against_left_shape_s6_2():
    """Right op shape must match left shape (2x2 vs 4x4)."""
    k0 = np.eye(2, dtype=complex)
    r0 = np.eye(4, dtype=complex)
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([k0], [r0]))
