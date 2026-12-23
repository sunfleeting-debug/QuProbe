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

def _generic_complex_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generic_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_density_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus(kraus_ops):
    """Explicit Choi matrix J = sum_ij |i><j| (x) sum_k K_k |i><j| K_k^dag."""
    d = kraus_ops[0].shape[0]
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            block = _channel_action(kraus_ops, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = block
    return J

def test_qsc_r1_init_from_single_matrix_and_list_s3_1():
    """Kraus init from a single 2x2 matrix and from a list of matrices."""
    U = _generic_unitary(2, seed=71)
    chan_single = Kraus(U)
    assert len(chan_single.data) == 1
    np.testing.assert_allclose(chan_single.data[0], U, rtol=1e-09, atol=1e-10)
    K1 = _generic_complex_matrix(2, seed=73)
    K2 = _generic_complex_matrix(2, seed=79)
    chan_list = Kraus([K1, K2])
    assert len(chan_list.data) == 2
    np.testing.assert_allclose(chan_list.data[0], K1, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(chan_list.data[1], K2, rtol=1e-09, atol=1e-10)

def test_qsc_r1_init_dimension_mismatch_raises_s3_2():
    """Kraus init with mismatched Kraus operator shapes raises QiskitError."""
    K1 = _generic_complex_matrix(2, seed=83)
    K2 = _generic_complex_matrix(3, seed=89)
    with pytest.raises(QiskitError):
        Kraus([K1, K2])

def test_qsc_r1_init_invalid_input_raises_s3_3():
    """Kraus init with invalid input type raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not a valid kraus input')

def test_qsc_r1_is_cptp_complex_channel_s3_4():
    """is_cptp must be True for a valid complex CPTP channel and False for a
    non-trace-preserving one."""
    U = _generic_unitary(2, seed=97)
    chan = Kraus(U)
    assert chan.is_cptp()
    chan_bad = Kraus(2.0 * U)
    assert not chan_bad.is_cptp()
    K1 = _generic_complex_matrix(2, seed=101)
    R1 = _generic_complex_matrix(2, seed=103)
    chan_lr = Kraus(([K1], [R1]))
    assert not chan_lr.is_cptp()

def test_qsc_r1_evolve_complex_density_matrix_s3_5():
    """Kraus._evolve must match explicit channel action on a complex density
    matrix."""
    U = _generic_unitary(2, seed=107)
    chan = Kraus(U)
    rho = _complex_density_matrix(2, seed=109)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_evolve_multi_kraus_channel_s3_6():
    """Kraus._evolve with multiple Kraus operators matches sum K rho K^dag."""
    K1 = _generic_complex_matrix(2, seed=113)
    K2 = _generic_complex_matrix(2, seed=127)
    chan = Kraus([K1, K2])
    rho = _complex_density_matrix(2, seed=131)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action([K1, K2], rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_add_and_sub_s3_7():
    """Kraus.__add__ and __sub__ must match Choi-based addition."""
    U1 = _generic_unitary(2, seed=167)
    U2 = _generic_unitary(2, seed=173)
    c1 = Kraus(U1)
    c2 = Kraus(U2)
    added = c1 + c2
    expected_choi = Choi(c1) + Choi(c2)
    np.testing.assert_allclose(Choi(added).data, expected_choi.data, rtol=1e-07, atol=1e-08)
    subbed = c1 - c2
    expected_sub = Choi(c1) - Choi(c2)
    np.testing.assert_allclose(Choi(subbed).data, expected_sub.data, rtol=1e-07, atol=1e-08)

def test_qsc_r1_multiply_negative_and_complex_s3_8():
    """Kraus._multiply with negative or complex scalar routes through Choi."""
    U = _generic_unitary(2, seed=181)
    chan = Kraus(U)
    neg = chan._multiply(-1.0)
    expected_choi = Choi(chan)._multiply(-1.0)
    np.testing.assert_allclose(Choi(neg).data, expected_choi.data, rtol=1e-07, atol=1e-08)
    comp = chan._multiply(1j)
    expected_comp = Choi(chan)._multiply(1j)
    np.testing.assert_allclose(Choi(comp).data, expected_comp.data, rtol=1e-07, atol=1e-08)

def test_qsc_r1_multiply_invalid_raises_s3_9():
    """Kraus._multiply with a non-number raises QiskitError."""
    U = _generic_unitary(2, seed=191)
    chan = Kraus(U)
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r1_is_matrix_helper_s3_10():
    """_is_matrix must return True for 2D arrays and False for 1D/3D."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2))
    assert _is_matrix(np.zeros((3, 3)))
    assert not _is_matrix(np.array([1.0, 2.0, 3.0]))
    assert not _is_matrix(np.zeros((2, 2, 2)))

def test_qsc_r1_choi_roundtrip_s3_11():
    """Kraus -> Choi -> Kraus round-trip must preserve channel action."""
    K1 = _generic_complex_matrix(2, seed=193)
    K2 = _generic_complex_matrix(2, seed=197)
    chan = Kraus([K1, K2])
    choi = Choi(chan)
    back = Kraus(choi)
    rho = _complex_density_matrix(2, seed=199)
    out_orig = _channel_action(chan.data, rho)
    out_back = _channel_action(back.data, rho)
    np.testing.assert_allclose(out_back, out_orig, rtol=1e-07, atol=1e-08)

def test_qsc_r1_superop_roundtrip_s3_12():
    """Kraus -> SuperOp -> Kraus round-trip must preserve channel action."""
    U = _generic_unitary(2, seed=211)
    chan = Kraus(U)
    so = SuperOp(chan)
    back = Kraus(so)
    rho = _complex_density_matrix(2, seed=223)
    out_orig = U @ rho @ U.conj().T
    out_back = _channel_action(back.data, rho)
    np.testing.assert_allclose(out_back, out_orig, rtol=1e-07, atol=1e-08)

def test_qsc_r1_operator_init_s3_13():
    """Kraus initialized from an Operator must match the operator's action."""
    U = _generic_unitary(2, seed=227)
    op = Operator(U)
    chan = Kraus(op)
    rho = _complex_density_matrix(2, seed=229)
    out = _channel_action(chan.data, rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_choi_matrix_matches_explicit_s3_14():
    """Choi(Kraus) must match the explicit Choi matrix construction."""
    K1 = _generic_complex_matrix(2, seed=233)
    K2 = _generic_complex_matrix(2, seed=239)
    chan = Kraus([K1, K2])
    choi = Choi(chan)
    expected = _choi_from_kraus([K1, K2])
    np.testing.assert_allclose(choi.data, expected, rtol=1e-07, atol=1e-08)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _generic_complex_matrix_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generic_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_density_matrix_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s4(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus_s4(kraus_ops):
    """Explicit Choi matrix J = sum_ij |i><j| (x) sum_k K_k |i><j| K_k^dag."""
    d = kraus_ops[0].shape[0]
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            block = _channel_action_s4(kraus_ops, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = block
    return J

def _choi_data(channel):
    """Gauge-invariant Choi matrix of a Kraus channel."""
    return Choi(channel).data

def _assert_choi_close(chan_a, chan_b, rtol=1e-07, atol=1e-08):
    np.testing.assert_allclose(_choi_data(chan_a), _choi_data(chan_b), rtol=rtol, atol=atol)

def test_qsc_r1_adjoint_involution_on_complex_kraus_s4_1():
    """Adjoint applied twice must recover the original channel (Choi-equal)."""
    K1 = _generic_complex_matrix_s4(2, seed=53)
    K2 = _generic_complex_matrix_s4(2, seed=59)
    chan = Kraus([K1, K2])
    adj2 = chan.adjoint().adjoint()
    np.testing.assert_allclose(_choi_data(adj2), _choi_data(chan), rtol=1e-07, atol=1e-08)
    rho = _complex_density_matrix_s4(2, seed=307)
    np.testing.assert_allclose(_channel_action_s4(adj2.data, rho), _channel_action_s4(chan.data, rho), rtol=1e-07, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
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

def _make_cptp_kraus(rng, d=2, n=2):
    """Build a CPTP Kraus channel from random isometry-like operators."""
    u = _rand_unitary(rng, d * d)
    ks = [u[i * d:(i + 1) * d, :d] for i in range(d)]
    return ks

def _make_non_cptp_kraus(rng, d=2, n=2):
    """Build a general (non-CPTP) Kraus channel with complex non-degenerate ops."""
    return [_rand_complex_matrix(rng, d) for _ in range(n)]

def test_qsc_r2_compose_with_qargs_s5_1():
    """Compose with qargs routes through SuperOp path."""
    rng = np.random.default_rng(50)
    u = _rand_unitary(rng, 4)
    chan_a = Kraus([u])
    v = _rand_unitary(rng, 2)
    chan_b = Kraus([v])
    composed = chan_a.compose(chan_b, qargs=[0])
    assert composed._op_shape.num_qubits == 2
    super_composed = SuperOp(chan_a).compose(SuperOp(chan_b), qargs=[0])
    np.testing.assert_allclose(SuperOp(composed).data, super_composed.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_tuple_left_dimension_mismatch_s5_2():
    """Exercise line 125: tuple input with mismatched left Kraus shapes."""
    rng = np.random.default_rng(51)
    k1 = _rand_complex_matrix(rng, 2)
    k2 = _rand_complex_matrix(rng, 3)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([k1, k2], None))

def test_qsc_r2_init_list_dimension_mismatch_s5_3():
    """List input with mismatched Kraus shapes raises QiskitError."""
    rng = np.random.default_rng(53)
    k1 = _rand_complex_matrix(rng, 2)
    k2 = _rand_complex_matrix(rng, 3)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([k1, k2])

def test_qsc_r2_init_invalid_input_s5_4():
    """Invalid input type raises QiskitError."""
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus('not a valid input')

def test_qsc_r2_init_single_matrix_s5_5():
    """Single 2D matrix is treated as a single Kraus operator."""
    rng = np.random.default_rng(54)
    k = _rand_complex_matrix(rng, 2)
    chan = Kraus(k)
    assert len(chan._data[0]) == 1
    np.testing.assert_allclose(chan._data[0][0], k, rtol=1e-06, atol=1e-07)
    assert chan._data[1] is None

def test_qsc_r2_init_tuple_equal_left_right_collapses_s5_6():
    """When left and right Kraus are equal, _data[1] collapses to None."""
    rng = np.random.default_rng(55)
    k1 = _rand_complex_matrix(rng, 2)
    k2 = _rand_complex_matrix(rng, 2)
    chan = Kraus(([k1, k2], [k1.copy(), k2.copy()]))
    assert chan._data[1] is None
    assert len(chan._data[0]) == 2

def test_qsc_r2_evolve_density_matrix_s5_7():
    """Kraus._evolve on a complex mixed density matrix matches explicit action."""
    rng = np.random.default_rng(62)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    rho = _rand_density(rng, 2)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action_s5(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_statevector_s5_8():
    """Kraus._evolve on a complex statevector matches explicit action."""
    rng = np.random.default_rng(63)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = chan._evolve(psi)
    expected = _channel_action_s5(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_cptp_true_and_false_s5_9():
    """is_cptp returns True for CPTP channel and False for non-CPTP."""
    rng = np.random.default_rng(64)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    assert chan.is_cptp() is True
    ks_bad = [2.0 * k for k in ks]
    chan_bad = Kraus(ks_bad)
    assert chan_bad.is_cptp() is False
    kl = _make_non_cptp_kraus(rng, d=2, n=2)
    kr = _make_non_cptp_kraus(rng, d=2, n=2)
    chan_r = Kraus((kl, kr))
    assert chan_r.is_cptp() is False

def test_qsc_r2_multiply_negative_scalar_s5_10():
    """Multiply by negative scalar routes through Choi."""
    rng = np.random.default_rng(66)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    scaled = chan._multiply(-1.0)
    expected_choi = Choi(chan)._multiply(-1.0)
    np.testing.assert_allclose(Choi(scaled).data, expected_choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_complex_scalar_s5_11():
    """Multiply by complex scalar routes through Choi."""
    rng = np.random.default_rng(67)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    scaled = chan._multiply(1j)
    expected_choi = Choi(chan)._multiply(1j)
    np.testing.assert_allclose(Choi(scaled).data, expected_choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_invalid_raises_s5_12():
    """Multiply by non-number raises QiskitError."""
    rng = np.random.default_rng(68)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    with pytest.raises(QiskitError, match='not a number'):
        chan._multiply('not a number')

def test_qsc_r2_add_and_sub_s5_13():
    """Addition and subtraction of Kraus channels via Choi."""
    rng = np.random.default_rng(69)
    ks_a = _make_cptp_kraus(rng, d=2, n=2)
    ks_b = _make_cptp_kraus(rng, d=2, n=2)
    chan_a = Kraus(ks_a)
    chan_b = Kraus(ks_b)
    added = chan_a._add(chan_b)
    expected_choi = Choi(chan_a)._add(chan_b)
    np.testing.assert_allclose(Choi(added).data, expected_choi.data, rtol=1e-06, atol=1e-07)
    subbed = chan_a.__sub__(chan_b)
    expected_sub = Choi(chan_a)._add(-chan_b)
    np.testing.assert_allclose(Choi(subbed).data, expected_sub.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_matrix_helper_s5_14():
    """_is_matrix returns True for 2D arrays, False for 1D/3D."""
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.array([1.0, 2.0])) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix([np.eye(2), np.eye(2)]) is False

def test_qsc_r2_choi_superop_roundtrip_s5_15():
    """Kraus -> Choi -> Kraus and Kraus -> SuperOp -> Kraus round-trips."""
    rng = np.random.default_rng(71)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    choi = Choi(chan)
    back_from_choi = Kraus(choi)
    rho = _rand_density(rng, 2)
    np.testing.assert_allclose(_channel_action_s5(back_from_choi._data[0], rho), _channel_action_s5(ks, rho), rtol=1e-06, atol=1e-07)
    superop = SuperOp(chan)
    back_from_superop = Kraus(superop)
    np.testing.assert_allclose(_channel_action_s5(back_from_superop._data[0], rho), _channel_action_s5(ks, rho), rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_non_commuting_asymmetry_s5_16():
    """Compose is non-commutative for non-commuting channels."""
    rng = np.random.default_rng(73)
    ks_a = _make_cptp_kraus(rng, d=2, n=2)
    ks_b = _make_cptp_kraus(rng, d=2, n=2)
    chan_a = Kraus(ks_a)
    chan_b = Kraus(ks_b)
    ab = chan_a.compose(chan_b)
    ba = chan_b.compose(chan_a)
    rho = _rand_density(rng, 2)
    act_ab = _channel_action_s5(ab._data[0], rho)
    act_ba = _channel_action_s5(ba._data[0], rho)
    assert not np.allclose(act_ab, act_ba)

def test_qsc_r2_data_property_left_only_s5_17():
    """data property returns list when right Kraus is None."""
    rng = np.random.default_rng(74)
    ks = _make_cptp_kraus(rng, d=2, n=2)
    chan = Kraus(ks)
    data = chan.data
    assert isinstance(data, list)
    assert len(data) == 2
    for orig, got in zip(ks, data):
        np.testing.assert_allclose(got, orig, rtol=1e-06, atol=1e-07)

def test_qsc_r2_data_property_with_right_s5_18():
    """data property returns tuple when right Kraus is present."""
    rng = np.random.default_rng(75)
    kl = _make_non_cptp_kraus(rng, d=2, n=2)
    kr = _make_non_cptp_kraus(rng, d=2, n=2)
    chan = Kraus((kl, kr))
    data = chan.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    for orig, got in zip(kl, data[0]):
        np.testing.assert_allclose(got, orig, rtol=1e-06, atol=1e-07)
    for orig, got in zip(kr, data[1]):
        np.testing.assert_allclose(got, orig, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_2qubit_channel_s5_19():
    """Kraus._evolve on 2-qubit channel with complex density matrix."""
    rng = np.random.default_rng(76)
    u = _rand_unitary(rng, 4)
    chan = Kraus([u])
    rho = _rand_density(rng, 4)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = u @ rho @ u.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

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

def _make_cptp_kraus_s6(rng, d=2, n=2):
    """Build a CPTP Kraus channel from random isometry-like operators."""
    u = _rand_unitary_s6(rng, d * d)
    ks = [u[i * d:(i + 1) * d, :d] for i in range(d)]
    return ks

def _make_non_cptp_kraus_s6(rng, d=2, n=2):
    """Build a general (non-CPTP) Kraus channel with complex non-degenerate ops."""
    return [_rand_complex_matrix_s6(rng, d) for _ in range(n)]

def _choi_from_kraus_s6(ks):
    """Build Choi matrix from a list of Kraus operators (gauge-invariant)."""
    return Choi(Kraus(ks)).data

def test_qsc_r2_init_tuple_right_dimension_mismatch_s6_1():
    """Exercise line 134: tuple input with mismatched right Kraus shapes."""
    rng = np.random.default_rng(52)
    k1 = _rand_complex_matrix_s6(rng, 2)
    k2 = _rand_complex_matrix_s6(rng, 2)
    r1 = _rand_complex_matrix_s6(rng, 2)
    r2 = _rand_complex_matrix_s6(rng, 3)
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([k1, k2], [r1, r2]))
