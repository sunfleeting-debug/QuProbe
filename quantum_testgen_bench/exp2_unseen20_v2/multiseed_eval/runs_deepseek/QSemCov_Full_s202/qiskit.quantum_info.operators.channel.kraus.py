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

def _complex_generic_matrix(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _complex_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_density(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _kraus_from_ops(ops):
    return Kraus([np.asarray(op, dtype=complex) for op in ops])

def _channel_action(kraus_obj, rho):
    """Apply a Kraus channel to a density matrix via explicit sum."""
    ks = kraus_obj.data
    if isinstance(ks, tuple):
        ks = ks[0]
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out += k @ rho @ k.conj().T
    return out

def test_qsc_r1_adjoint_involution_roundtrip_s3_1():
    """[O3] adjoint(adjoint(K)) == K for a complex non-Hermitian Kraus operator."""
    K = _complex_generic_matrix(2, seed=707)
    kraus = Kraus([K])
    twice = kraus.adjoint().adjoint()
    np.testing.assert_allclose(twice.data[0], K, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_involution_roundtrip_s3_2():
    """[O3] conjugate(conjugate(K)) == K for complex Kraus."""
    K = _complex_generic_matrix(2, seed=808)
    kraus = Kraus([K])
    twice = kraus.conjugate().conjugate()
    np.testing.assert_allclose(twice.data[0], K, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_channel_action_dual_s3_3():
    """[O1] Adjoint channel action matches explicit sum with K^dagger."""
    K1 = _complex_generic_matrix(2, seed=121)
    K2 = _complex_generic_matrix(2, seed=122)
    kraus = Kraus([K1, K2])
    rho = _complex_density(2, seed=123)
    adj = kraus.adjoint()
    got = _channel_action(adj, rho)
    expected = np.zeros_like(rho)
    for K in (K1, K2):
        Kd = K.conj().T
        expected += Kd @ rho @ Kd.conj().T
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_channel_action_s3_4():
    """[O1] Conjugate channel action matches explicit sum with K*."""
    K1 = _complex_generic_matrix(2, seed=131)
    K2 = _complex_generic_matrix(2, seed=132)
    kraus = Kraus([K1, K2])
    rho = _complex_density(2, seed=133)
    conj = kraus.conjugate()
    got = _channel_action(conj, rho)
    expected = np.zeros_like(rho)
    for K in (K1, K2):
        Kc = K.conj()
        expected += Kc @ rho @ Kc.conj().T
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpose_channel_action_s3_5():
    """[O1] Transpose channel action matches explicit sum with K^T."""
    K1 = _complex_generic_matrix(2, seed=141)
    K2 = _complex_generic_matrix(2, seed=142)
    kraus = Kraus([K1, K2])
    rho = _complex_density(2, seed=143)
    tr = kraus.transpose()
    got = _channel_action(tr, rho)
    expected = np.zeros_like(rho)
    for K in (K1, K2):
        Kt = K.T
        expected += Kt @ rho @ Kt.conj().T
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_cptp_true_and_false_s3_6():
    """[O1] is_cptp detects CPTP vs non-CPTP Kraus channels."""
    U = _complex_unitary(2, seed=151)
    assert Kraus([U]).is_cptp() is True
    assert Kraus([2.0 * U]).is_cptp() is False
    K1 = _complex_generic_matrix(2, seed=152)
    K2 = _complex_generic_matrix(2, seed=153)
    assert Kraus([K1, K2]).is_cptp() is False

def test_qsc_r1_evolve_density_matrix_complex_s3_7():
    """[O1] Kraus._evolve on a complex mixed density matrix matches explicit sum."""
    U = _complex_unitary(2, seed=161)
    kraus = Kraus([U])
    rho = _complex_density(2, seed=162)
    evolved = kraus._evolve(DensityMatrix(rho))
    got = evolved.data
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(got), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_add_and_sub_channels_s3_8():
    """[O1] Kraus addition/subtraction via Choi matches explicit Choi arithmetic."""
    U1 = _complex_unitary(2, seed=201)
    U2 = _complex_unitary(2, seed=202)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    added = k1 + k2
    expected_choi = Choi(k1).data + Choi(k2).data
    np.testing.assert_allclose(Choi(added).data, expected_choi, rtol=1e-06, atol=1e-07)
    subbed = k1 - k2
    expected_sub = Choi(k1).data - Choi(k2).data
    np.testing.assert_allclose(Choi(subbed).data, expected_sub, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiply_negative_and_complex_s3_9():
    """[O1] Kraus._multiply by negative/complex scalar goes through Choi path."""
    K = _complex_generic_matrix(2, seed=221)
    kraus = Kraus([K])
    neg = kraus._multiply(-1.0)
    expected_neg = Choi(kraus)._multiply(-1.0)
    np.testing.assert_allclose(Choi(neg).data, expected_neg.data, rtol=1e-06, atol=1e-07)
    cplx = kraus._multiply(1j)
    expected_cplx = Choi(kraus)._multiply(1j)
    np.testing.assert_allclose(Choi(cplx).data, expected_cplx.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiply_invalid_raises_s3_10():
    """[O4] Kraus._multiply with non-number raises QiskitError."""
    K = _complex_generic_matrix(2, seed=231)
    kraus = Kraus([K])
    with pytest.raises(QiskitError, match='other is not a number'):
        kraus._multiply('not a number')

def test_qsc_r1_init_from_operator_and_choi_roundtrip_s3_11():
    """[O3] Kraus(Operator(U)) and Kraus(Choi(Kraus)) recover the same channel."""
    U = _complex_unitary(2, seed=241)
    k_from_op = Kraus(Operator(U))
    np.testing.assert_allclose(k_from_op.data[0], U, rtol=1e-06, atol=1e-07)
    K = _complex_generic_matrix(2, seed=242)
    original = Kraus([K])
    roundtrip = Kraus(Choi(original))
    np.testing.assert_allclose(Choi(roundtrip).data, Choi(original).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_from_superop_s3_12():
    """[O3] Kraus(SuperOp(Kraus)) recovers the same channel."""
    U = _complex_unitary(2, seed=251)
    original = Kraus([U])
    roundtrip = Kraus(SuperOp(original))
    np.testing.assert_allclose(Choi(roundtrip).data, Choi(original).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_mismatched_kraus_dims_raises_s3_13():
    """[O4] Kraus init with mismatched Kraus operator shapes raises QiskitError."""
    K1 = _complex_generic_matrix(2, seed=261)
    K2 = _complex_generic_matrix(3, seed=262)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([K1, K2])

def test_qsc_r1_init_invalid_input_raises_s3_14():
    """[O4] Kraus init with invalid input raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('invalid')

def test_qsc_r1_is_matrix_helper_s3_15():
    """[O1] _is_matrix returns True for 2D arrays and False for 1D/3D."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.array([1.0, 2.0])) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False

def test_qsc_r1_data_property_single_and_tuple_s3_16():
    """[O1] Kraus.data returns list for single-sided and tuple for two-sided."""
    K = _complex_generic_matrix(2, seed=281)
    single = Kraus([K])
    assert isinstance(single.data, list)
    np.testing.assert_allclose(single.data[0], K, rtol=1e-06, atol=1e-07)
    K_r = _complex_generic_matrix(2, seed=282)
    two_sided = Kraus(([K], [K_r]))
    assert isinstance(two_sided.data, tuple)
    np.testing.assert_allclose(two_sided.data[0][0], K, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(two_sided.data[1][0], K_r, rtol=1e-06, atol=1e-07)

def test_qsc_r1_add_with_non_channel_input_s3_17():
    """[O1] Kraus.__add__ accepts a raw Operator via Choi conversion."""
    U1 = _complex_unitary(2, seed=321)
    U2 = _complex_unitary(2, seed=322)
    k1 = Kraus([U1])
    added = k1 + Operator(U2)
    expected = Choi(k1).data + Choi(Operator(U2)).data
    np.testing.assert_allclose(Choi(added).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sub_with_non_channel_input_s3_18():
    """[O1] Kraus.__sub__ accepts a raw Operator via Choi conversion."""
    U1 = _complex_unitary(2, seed=331)
    U2 = _complex_unitary(2, seed=332)
    k1 = Kraus([U1])
    subbed = k1 - Operator(U2)
    expected = Choi(k1).data - Choi(Operator(U2)).data
    np.testing.assert_allclose(Choi(subbed).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_compose_with_qargs_s3_19():
    """[O1] Kraus.compose with explicit qargs routes through SuperOp."""
    U1 = _complex_unitary(2, seed=341)
    U2 = _complex_unitary(2, seed=342)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    composed = k1.compose(k2, qargs=[0])
    expected = Kraus(SuperOp(k1).compose(k2, qargs=[0]))
    np.testing.assert_allclose(Choi(composed).data, Choi(expected).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_two_sided_involution_s3_20():
    """[O3] adjoint(adjoint(two-sided Kraus)) == original."""
    K_l = _complex_generic_matrix(2, seed=381)
    K_r = _complex_generic_matrix(2, seed=382)
    kraus = Kraus(([K_l], [K_r]))
    twice = kraus.adjoint().adjoint()
    got_l, got_r = twice.data
    np.testing.assert_allclose(got_l[0], K_l, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(got_r[0], K_r, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _complex_generic_matrix_s4(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _complex_unitary_s4(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_density_s4(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s4(kraus_obj, rho):
    """Apply a Kraus channel to a density matrix via explicit sum."""
    ks = kraus_obj.data
    if isinstance(ks, tuple):
        ks = ks[0]
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out += k @ rho @ k.conj().T
    return out

def test_qsc_r1_adjoint_left_complex_non_symmetric_s4_1():
    """[AIC-COLLAPSED] L220: Kraus.adjoint left branch must actually conjugate-transpose.

    Use a general complex non-Hermitian, non-symmetric Kraus operator so that
    np.conj and np.transpose are both non-trivial. Compare via Choi (gauge-invariant).
    """
    K = _complex_generic_matrix_s4(2, seed=101)
    assert not np.allclose(K, K.conj().T)
    assert not np.allclose(K, K.T)
    assert np.max(np.abs(K.imag)) > 0.001
    kraus = Kraus([K])
    adj = kraus.adjoint()
    expected = K.conj().T
    np.testing.assert_allclose(Choi(adj).data, Choi(Kraus([expected])).data, rtol=1e-06, atol=1e-07)
    rho = _complex_density_s4(2, seed=102)
    np.testing.assert_allclose(_channel_action_s4(adj, rho), expected @ rho @ expected.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_left_complex_non_real_s4_2():
    """[AIC-UNREACHED] L200: Kraus.conjugate left branch must conjugate complex entries.

    Compare via Choi (gauge-invariant) rather than raw Kraus matrices.
    """
    K = _complex_generic_matrix_s4(2, seed=202)
    assert np.max(np.abs(K.imag)) > 0.001
    kraus = Kraus([K])
    conj = kraus.conjugate()
    expected = K.conj()
    np.testing.assert_allclose(Choi(conj).data, Choi(Kraus([expected])).data, rtol=1e-06, atol=1e-07)
    rho = _complex_density_s4(2, seed=203)
    np.testing.assert_allclose(_channel_action_s4(conj, rho), expected @ rho @ expected.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_complex_matrix(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density(rng, d):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _channel_action_s5(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def _make_kraus_pair(d=2, seed=42):
    """Build a Kraus channel with distinct left/right data (non-CPTP)."""
    rng = np.random.default_rng(seed)
    left = [_rand_complex_matrix(rng, d) for _ in range(2)]
    right = [_rand_complex_matrix(rng, d) for _ in range(2)]
    return Kraus((left, right))

def test_qsc_r2_init_tuple_left_dimension_mismatch_s5_1():
    """L125: tuple input with mismatched left Kraus operator dimensions raises."""
    rng = np.random.default_rng(17)
    a = _rand_complex_matrix(rng, 2)
    b = _rand_complex_matrix(rng, 3)
    with pytest.raises(QiskitError):
        Kraus(([a, b], None))

def test_qsc_r2_init_tuple_right_dimension_mismatch_s5_2():
    """L134: tuple input with mismatched right Kraus operator dimensions raises."""
    rng = np.random.default_rng(19)
    a = _rand_complex_matrix(rng, 2)
    b = _rand_complex_matrix(rng, 3)
    with pytest.raises(QiskitError):
        Kraus(([a], [a, b]))

def test_qsc_r2_init_list_dimension_mismatch_s5_3():
    """List input with mismatched Kraus operator dimensions raises."""
    rng = np.random.default_rng(23)
    a = _rand_complex_matrix(rng, 2)
    b = _rand_complex_matrix(rng, 3)
    with pytest.raises(QiskitError):
        Kraus([a, b])

def test_qsc_r2_evolve_complex_density_matrix_s5_4():
    """Evolve a complex non-diagonal density matrix and verify channel action."""
    rng = np.random.default_rng(47)
    d = 2
    u = _rand_unitary(rng, d)
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7) * np.exp(1j * np.pi / 5)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(0.3) * np.exp(1j * np.pi / 7)], [0.0, 0.0]], dtype=complex)
    chan = Kraus([k0, k1])
    assert chan.is_cptp()
    rho = _rand_density(rng, d)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action_s5([k0, k1], rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_unitary_channel_matches_operator_s5_5():
    """Unitary Kraus channel evolution equals U rho U†."""
    rng = np.random.default_rng(53)
    d = 3
    u = _rand_unitary(rng, d)
    chan = Kraus([u])
    rho = _rand_density(rng, d)
    out = chan._evolve(DensityMatrix(rho))
    expected = u @ rho @ u.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_cptp_false_for_non_cptp_s5_6():
    """is_cptp returns False when right Kraus data is present or not TP."""
    rng = np.random.default_rng(59)
    d = 2
    left = [_rand_complex_matrix(rng, d) for _ in range(2)]
    right = [_rand_complex_matrix(rng, d) for _ in range(2)]
    chan = Kraus((left, right))
    assert chan.is_cptp() is False
    k = _rand_complex_matrix(rng, d)
    chan2 = Kraus([k])
    assert chan2.is_cptp() is False

def test_qsc_r2_multiply_negative_and_complex_s5_7():
    """_multiply with negative and complex scalars uses Choi path."""
    rng = np.random.default_rng(61)
    d = 2
    u = _rand_unitary(rng, d)
    chan = Kraus([u])
    neg = chan._multiply(-1)
    choi_ref = Choi(chan)._multiply(-1)
    choi_got = Choi(neg)
    np.testing.assert_allclose(choi_got.data, choi_ref.data, rtol=1e-06, atol=1e-07)
    cplx = chan._multiply(1j)
    choi_ref2 = Choi(chan)._multiply(1j)
    choi_got2 = Choi(cplx)
    np.testing.assert_allclose(choi_got2.data, choi_ref2.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_invalid_raises_s5_8():
    """_multiply with non-number raises QiskitError."""
    rng = np.random.default_rng(71)
    u = _rand_unitary(rng, 2)
    chan = Kraus([u])
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r2_add_and_sub_channels_s5_9():
    """__add__ and __sub__ produce Choi-consistent channels."""
    rng = np.random.default_rng(73)
    d = 2
    u1 = _rand_unitary(rng, d)
    u2 = _rand_unitary(rng, d)
    c1 = Kraus([u1])
    c2 = Kraus([u2])
    added = c1 + c2
    choi_ref = Choi(c1)._add(Choi(c2))
    np.testing.assert_allclose(Choi(added).data, choi_ref.data, rtol=1e-06, atol=1e-07)
    subbed = c1 - c2
    choi_ref_sub = Choi(c1)._add(Choi(c2)._multiply(-1))
    np.testing.assert_allclose(Choi(subbed).data, choi_ref_sub.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_choi_roundtrip_s5_10():
    """Kraus -> Choi -> Kraus round-trip preserves channel action."""
    rng = np.random.default_rng(89)
    d = 2
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.6) * np.exp(1j * np.pi / 3)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(0.4) * np.exp(1j * np.pi / 5)], [0.0, 0.0]], dtype=complex)
    chan = Kraus([k0, k1])
    choi = Choi(chan)
    back = Kraus(choi)
    rho = _rand_density(rng, d)
    np.testing.assert_allclose(_channel_action_s5(back.data, rho), _channel_action_s5([k0, k1], rho), rtol=1e-06, atol=1e-07)

def test_qsc_r2_superop_roundtrip_s5_11():
    """Kraus -> SuperOp -> Kraus round-trip preserves channel action."""
    rng = np.random.default_rng(97)
    d = 2
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.8) * np.exp(1j * np.pi / 4)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(0.2) * np.exp(1j * np.pi / 6)], [0.0, 0.0]], dtype=complex)
    chan = Kraus([k0, k1])
    so = SuperOp(chan)
    back = Kraus(so)
    rho = _rand_density(rng, d)
    np.testing.assert_allclose(_channel_action_s5(back.data, rho), _channel_action_s5([k0, k1], rho), rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_matrix_helper_s5_12():
    """_is_matrix distinguishes 2D arrays from lists of matrices."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    rng = np.random.default_rng(101)
    m = _rand_complex_matrix(rng, 2)
    assert _is_matrix(m) is True
    assert _is_matrix([m, m]) is False
    assert _is_matrix(np.array([1.0, 2.0])) is False

def test_qsc_r2_data_property_single_vs_pair_s5_13():
    """data property returns list for CPTP and tuple for non-CPTP."""
    rng = np.random.default_rng(103)
    d = 2
    u = _rand_unitary(rng, d)
    chan_single = Kraus([u])
    assert isinstance(chan_single.data, list)
    assert len(chan_single.data) == 1
    left = [_rand_complex_matrix(rng, d) for _ in range(2)]
    right = [_rand_complex_matrix(rng, d) for _ in range(2)]
    chan_pair = Kraus((left, right))
    assert isinstance(chan_pair.data, tuple)
    assert len(chan_pair.data) == 2

def test_qsc_r2_compose_qargs_path_s5_14():
    """compose with qargs uses SuperOp path and preserves action."""
    rng = np.random.default_rng(109)
    d = 2
    u1 = _rand_unitary(rng, d)
    u2 = _rand_unitary(rng, d)
    c1 = Kraus([u1])
    c2 = Kraus([u2])
    comp = c1.compose(c2, qargs=[0])
    rho = _rand_density(rng, d)
    expected = u2 @ u1 @ rho @ u1.conj().T @ u2.conj().T
    np.testing.assert_allclose(_channel_action_s5(comp.data, rho), expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_complex_matrix_s6(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary_s6(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s6(rng, d):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _channel_action_s6(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def _choi_data(chan):
    return Choi(chan).data

def test_qsc_r2_init_from_operator_and_circuit_s6_1():
    """Kraus from Operator/QuantumCircuit: compare via Choi (gauge invariant)."""
    from qiskit import QuantumCircuit
    rng = np.random.default_rng(107)
    d = 2
    u = _rand_unitary_s6(rng, d)
    chan_op = Kraus(Operator(u))
    np.testing.assert_allclose(_choi_data(chan_op), _choi_data(Kraus(u)), rtol=1e-06, atol=1e-07)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    chan_qc = Kraus(qc)
    u_qc = Operator(qc).data
    np.testing.assert_allclose(_choi_data(chan_qc), _choi_data(Kraus(u_qc)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_right_kraus_branch_s6_2():
    """AIC-UNREACHED L202: Kraus.conjugate with non-None right Kraus operators."""
    rng = np.random.default_rng(7)
    d = 2
    left = [_rand_complex_matrix_s6(rng, d) for _ in range(2)]
    right = [_rand_complex_matrix_s6(rng, d) for _ in range(2)]
    chan = Kraus((left, right))
    assert chan._data[1] is not None
    conj = chan.conjugate()
    assert conj._data[1] is not None
    np.testing.assert_allclose(_choi_data(conj), _choi_data(Kraus(([np.conj(k) for k in left], [np.conj(k) for k in right]))), rtol=1e-06, atol=1e-07)
    assert not np.allclose(_choi_data(conj), _choi_data(chan))
    back = conj.conjugate()
    np.testing.assert_allclose(_choi_data(back), _choi_data(chan), rtol=1e-06, atol=1e-07)

def test_qsc_r2_transpose_right_kraus_branch_s6_3():
    """AIC-UNREACHED L212: Kraus.transpose with non-None right Kraus operators."""
    rng = np.random.default_rng(11)
    d = 2
    left = [_rand_complex_matrix_s6(rng, d) for _ in range(2)]
    right = [_rand_complex_matrix_s6(rng, d) for _ in range(2)]
    chan = Kraus((left, right))
    tr = chan.transpose()
    assert tr._data[1] is not None
    np.testing.assert_allclose(_choi_data(tr), _choi_data(Kraus(([np.transpose(k) for k in left], [np.transpose(k) for k in right]))), rtol=1e-06, atol=1e-07)
    assert not np.allclose(_choi_data(tr), _choi_data(chan))
    back = tr.transpose()
    np.testing.assert_allclose(_choi_data(back), _choi_data(chan), rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_right_kraus_branch_s6_4():
    """Adjoint with non-None right Kraus operators: conj(transpose)."""
    rng = np.random.default_rng(13)
    d = 2
    left = [_rand_complex_matrix_s6(rng, d) for _ in range(2)]
    right = [_rand_complex_matrix_s6(rng, d) for _ in range(2)]
    chan = Kraus((left, right))
    adj = chan.adjoint()
    assert adj._data[1] is not None
    np.testing.assert_allclose(_choi_data(adj), _choi_data(Kraus(([np.conj(np.transpose(k)) for k in left], [np.conj(np.transpose(k)) for k in right]))), rtol=1e-06, atol=1e-07)
    back = adj.adjoint()
    np.testing.assert_allclose(_choi_data(back), _choi_data(chan), rtol=1e-06, atol=1e-07)
