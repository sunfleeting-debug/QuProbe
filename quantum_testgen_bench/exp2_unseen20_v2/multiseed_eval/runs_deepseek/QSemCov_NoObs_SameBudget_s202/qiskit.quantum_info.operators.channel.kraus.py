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

def _rand_complex_matrix(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density(rng, d):
    a = _rand_complex_matrix(rng, d)
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _channel_action(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def _choi_from_kraus(kraus_ops, d):
    """Explicit Choi matrix (input x output convention used by qiskit)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            eij = np.zeros((d, d), dtype=complex)
            eij[i, j] = 1.0
            block = _channel_action(kraus_ops, eij)
            choi[i * d:(i + 1) * d, j * d:(j + 1) * d] = block
    return choi

def _make_cptp_kraus(rng, d=2, n_ops=2):
    """Build a CPTP Kraus channel with n_ops generic complex operators."""
    z = rng.normal(size=(d * n_ops, d)) + 1j * rng.normal(size=(d * n_ops, d))
    q, _ = np.linalg.qr(z)
    v = q[:, :d]
    ops = [v[i * d:(i + 1) * d, :] for i in range(n_ops)]
    return ops

def test_qsc_noobs_r1_is_matrix_true_for_2d_arrays_s3_1():
    rng = np.random.default_rng(42)
    m = _rand_complex_matrix(rng, 3)
    assert _is_matrix(m) is True
    assert _is_matrix(np.eye(2, dtype=complex)) is True
    assert _is_matrix(np.array([[1.0 + 2j]])) is True

def test_qsc_noobs_r1_is_matrix_false_for_non_2d_s3_2():
    rng = np.random.default_rng(43)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    assert _is_matrix(v) is False
    assert _is_matrix(np.zeros((2, 2, 2), dtype=complex)) is False
    mats = [_rand_complex_matrix(rng, 2) for _ in range(3)]
    assert _is_matrix(mats) is False

def test_qsc_noobs_r1_init_single_matrix_and_list_s3_3():
    rng = np.random.default_rng(44)
    k0 = _rand_complex_matrix(rng, 2)
    k1 = _rand_complex_matrix(rng, 2)
    ch_single = Kraus(k0)
    assert len(ch_single.data) == 1
    np.testing.assert_allclose(ch_single.data[0], k0, rtol=1e-12, atol=1e-12)
    ch_list = Kraus([k0, k1])
    assert len(ch_list.data) == 2
    np.testing.assert_allclose(ch_list.data[0], k0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ch_list.data[1], k1, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_init_tuple_left_right_s3_4():
    rng = np.random.default_rng(45)
    kl = [_rand_complex_matrix(rng, 2), _rand_complex_matrix(rng, 2)]
    kr = [_rand_complex_matrix(rng, 2), _rand_complex_matrix(rng, 2)]
    ch = Kraus((kl, kr))
    assert isinstance(ch.data, tuple)
    left, right = ch.data
    np.testing.assert_allclose(left[0], kl[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(right[1], kr[1], rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_init_tuple_equal_left_right_collapses_s3_5():
    rng = np.random.default_rng(46)
    kl = [_rand_complex_matrix(rng, 2), _rand_complex_matrix(rng, 2)]
    kr = [k.copy() for k in kl]
    ch = Kraus((kl, kr))
    assert isinstance(ch.data, list)
    assert len(ch.data) == 2

def test_qsc_noobs_r1_init_from_operator_and_choi_roundtrip_s3_6():
    rng = np.random.default_rng(47)
    u = _rand_unitary(rng, 2)
    ch = Kraus(Operator(u))
    assert len(ch.data) == 1
    k = ch.data[0]
    choi_ref = _choi_from_kraus([u], 2)
    choi_got = Choi(ch).data
    np.testing.assert_allclose(choi_got, choi_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_invalid_inputs_raise_s3_7():
    with pytest.raises(QiskitError):
        Kraus([])
    with pytest.raises(QiskitError):
        Kraus(())
    with pytest.raises(QiskitError):
        Kraus('not a channel')
    rng = np.random.default_rng(48)
    with pytest.raises(QiskitError):
        Kraus([_rand_complex_matrix(rng, 2), _rand_complex_matrix(rng, 3)])

def test_qsc_noobs_r1_is_cptp_true_for_generic_cptp_channel_s3_8():
    rng = np.random.default_rng(50)
    ops = _make_cptp_kraus(rng, d=2, n_ops=3)
    ch = Kraus(ops)
    assert ch.is_cptp() is True
    accum = sum((k.conj().T @ k for k in ops))
    np.testing.assert_allclose(accum, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_is_cptp_false_for_non_tp_and_non_cp_s3_9():
    rng = np.random.default_rng(51)
    ops = _make_cptp_kraus(rng, d=2, n_ops=2)
    scaled = [0.5 * k for k in ops]
    ch_ntp = Kraus(scaled)
    assert ch_ntp.is_cptp() is False
    kl = [_rand_complex_matrix(rng, 2)]
    kr = [_rand_complex_matrix(rng, 2)]
    ch_lr = Kraus((kl, kr))
    assert ch_lr.is_cptp() is False

def test_qsc_noobs_r1_tensor_and_expand_kron_order_s3_10():
    rng = np.random.default_rng(59)
    ops_a = _make_cptp_kraus(rng, d=2, n_ops=2)
    ops_b = _make_cptp_kraus(rng, d=2, n_ops=2)
    ch_a = Kraus(ops_a)
    ch_b = Kraus(ops_b)
    t = ch_a.tensor(ch_b)
    expected_t = [np.kron(a, b) for a in ops_a for b in ops_b]
    np.testing.assert_allclose(Choi(t).data, _choi_from_kraus(expected_t, 4), rtol=1e-06, atol=1e-07)
    e = ch_a.expand(ch_b)
    expected_e = [np.kron(b, a) for a in ops_a for b in ops_b]
    np.testing.assert_allclose(Choi(e).data, _choi_from_kraus(expected_e, 4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_with_operator_other_s3_11():
    rng = np.random.default_rng(60)
    ops_a = _make_cptp_kraus(rng, d=2, n_ops=2)
    u = _rand_unitary(rng, 2)
    ch_a = Kraus(ops_a)
    t = ch_a.tensor(Operator(u))
    expected = [np.kron(a, u) for a in ops_a]
    np.testing.assert_allclose(Choi(t).data, _choi_from_kraus(expected, 4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_and_sub_channels_s3_12():
    rng = np.random.default_rng(61)
    ops_a = _make_cptp_kraus(rng, d=2, n_ops=2)
    ops_b = _make_cptp_kraus(rng, d=2, n_ops=2)
    ch_a = Kraus(ops_a)
    ch_b = Kraus(ops_b)
    added = ch_a + ch_b
    choi_expected = Choi(ch_a).data + Choi(ch_b).data
    np.testing.assert_allclose(Choi(added).data, choi_expected, rtol=1e-06, atol=1e-07)
    subbed = ch_a - ch_b
    choi_expected_sub = Choi(ch_a).data - Choi(ch_b).data
    np.testing.assert_allclose(Choi(subbed).data, choi_expected_sub, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_with_operator_other_s3_13():
    rng = np.random.default_rng(62)
    ops_a = _make_cptp_kraus(rng, d=2, n_ops=2)
    u = _rand_unitary(rng, 2)
    ch_a = Kraus(ops_a)
    added = ch_a + Operator(u)
    choi_expected = Choi(ch_a).data + Choi(Operator(u)).data
    np.testing.assert_allclose(Choi(added).data, choi_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_negative_and_complex_scalar_s3_14():
    rng = np.random.default_rng(64)
    ops = _make_cptp_kraus(rng, d=2, n_ops=2)
    ch = Kraus(ops)
    neg = ch._multiply(-1.0)
    np.testing.assert_allclose(Choi(neg).data, -Choi(ch).data, rtol=1e-06, atol=1e-07)
    cplx = ch._multiply(1j)
    np.testing.assert_allclose(Choi(cplx).data, 1j * Choi(ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_non_number_raises_s3_15():
    rng = np.random.default_rng(65)
    ch = Kraus(_make_cptp_kraus(rng, d=2, n_ops=2))
    with pytest.raises(QiskitError):
        ch._multiply('not a number')

def test_qsc_noobs_r1_evolve_density_matrix_matches_explicit_action_s3_16():
    rng = np.random.default_rng(66)
    ops = _make_cptp_kraus(rng, d=2, n_ops=2)
    ch = Kraus(ops)
    rho = _rand_density(rng, 2)
    dm = DensityMatrix(rho)
    out = ch._evolve(dm)
    expected = _channel_action(ops, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_statevector_matches_explicit_action_s3_17():
    rng = np.random.default_rng(67)
    ops = _make_cptp_kraus(rng, d=2, n_ops=2)
    ch = Kraus(ops)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    out = ch._evolve(psi)
    expected = _channel_action(ops, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_data_property_returns_list_or_tuple_s3_18():
    rng = np.random.default_rng(68)
    ops = _make_cptp_kraus(rng, d=2, n_ops=2)
    ch = Kraus(ops)
    assert isinstance(ch.data, list)
    assert len(ch.data) == 2
    kl = [_rand_complex_matrix(rng, 2)]
    kr = [_rand_complex_matrix(rng, 2)]
    ch_lr = Kraus((kl, kr))
    assert isinstance(ch_lr.data, tuple)
    assert len(ch_lr.data) == 2

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_complex_matrix_s4(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary_s4(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s4(rng, d):
    a = _rand_complex_matrix_s4(rng, d)
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _channel_action_s4(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def _choi_from_kraus_s4(kraus_ops, d):
    """Explicit Choi matrix (input x output convention used by qiskit)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            eij = np.zeros((d, d), dtype=complex)
            eij[i, j] = 1.0
            block = _channel_action_s4(kraus_ops, eij)
            choi[i * d:(i + 1) * d, j * d:(j + 1) * d] = block
    return choi

def _make_cptp_kraus_s4(rng, d=2, n_ops=2):
    """Build a CPTP Kraus channel with n_ops generic complex operators."""
    z = rng.normal(size=(d * n_ops, d)) + 1j * rng.normal(size=(d * n_ops, d))
    q, _ = np.linalg.qr(z)
    v = q[:, :d]
    ops = [v[i * d:(i + 1) * d, :] for i in range(n_ops)]
    return ops

def test_qsc_noobs_r1_init_tuple_mismatched_dims_raise_s4_1():
    rng = np.random.default_rng(49)
    kl = [_rand_complex_matrix_s4(rng, 2)]
    kr = [_rand_complex_matrix_s4(rng, 3)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((kl, kr))

def test_qsc_noobs_r1_conjugate_changes_complex_kraus_s4_2():
    rng = np.random.default_rng(52)
    ops = _make_cptp_kraus_s4(rng, d=2, n_ops=2)
    ch = Kraus(ops)
    ch_c = ch.conjugate()
    expected_ops = [np.conj(k) for k in ops]
    choi_expected = _choi_from_kraus_s4(expected_ops, 2)
    np.testing.assert_allclose(Choi(ch_c).data, choi_expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(Choi(ch).data, Choi(ch_c).data)

def test_qsc_noobs_r1_transpose_changes_non_symmetric_kraus_s4_3():
    rng = np.random.default_rng(53)
    k = _rand_complex_matrix_s4(rng, 3)
    ch = Kraus(k)
    ch_t = ch.transpose()
    choi_expected = _choi_from_kraus_s4([k.T], 3)
    np.testing.assert_allclose(Choi(ch_t).data, choi_expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(k, k.T)
    assert ch_t.input_dims() == ch.output_dims()
    assert ch_t.output_dims() == ch.input_dims()

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.exceptions import QiskitError

def _rand_complex_matrix_s5(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary_s5(rng, d):
    z = _rand_complex_matrix_s5(rng, d)
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s5(rng, d):
    a = _rand_complex_matrix_s5(rng, d)
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _channel_action_s5(kraus_ops, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        out += k @ rho @ k.conj().T
    return out

def _kraus_ops(channel):
    data = channel.data
    if isinstance(data, tuple):
        return data[0]
    return data

def test_qsc_noobs_r2_init_tuple_left_dim_mismatch_s5_1():
    """Line 125: tuple input with mismatched left Kraus operator shapes."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([a, b], None))

def test_qsc_noobs_r2_init_tuple_valid_left_right_s5_2():
    """Tuple (left, right) with matching shapes is accepted and stored."""
    rng = np.random.default_rng(42)
    kl = [_rand_complex_matrix_s5(rng, 2), _rand_complex_matrix_s5(rng, 2)]
    kr = [_rand_complex_matrix_s5(rng, 2), _rand_complex_matrix_s5(rng, 2)]
    ch = Kraus((kl, kr))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data[0]) == 2 and len(data[1]) == 2
    for got, ref in zip(data[0], kl):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    for got, ref in zip(data[1], kr):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_multi_kraus_choi_consistency_s5_3():
    """Compose of multi-Kraus channels matches Choi representation composition."""
    rng = np.random.default_rng(37)
    u = _rand_unitary_s5(rng, 2)
    p = 0.3
    ks = [np.sqrt(1 - p) * np.eye(2, dtype=complex), np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex), np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex), np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)]
    ch1 = Kraus([u])
    ch2 = Kraus(ks)
    composed = ch1.compose(ch2)
    rho = _rand_density_s5(rng, 2)
    expected = _channel_action_s5(_kraus_ops(ch1), _channel_action_s5(_kraus_ops(ch2), rho))
    got = _channel_action_s5(_kraus_ops(composed), rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    choi_comp = Choi(composed)
    choi_seq = Choi(ch1).compose(Choi(ch2))
    np.testing.assert_allclose(choi_comp.data, choi_seq.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_identity_roundtrip_s5_4():
    """Composing with identity channel returns the original channel action."""
    rng = np.random.default_rng(47)
    u = _rand_unitary_s5(rng, 2)
    ch = Kraus([u])
    ident = Kraus([np.eye(2, dtype=complex)])
    rho = _rand_density_s5(rng, 2)
    res = ch.compose(ident)
    np.testing.assert_allclose(_channel_action_s5(_kraus_ops(res), rho), _channel_action_s5(_kraus_ops(ch), rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_adjoint_identity_s5_5():
    """compose(U, U†) yields identity channel action."""
    rng = np.random.default_rng(53)
    u = _rand_unitary_s5(rng, 2)
    ch = Kraus([u])
    ch_adj = ch.adjoint()
    res = ch.compose(ch_adj)
    rho = _rand_density_s5(rng, 2)
    np.testing.assert_allclose(_channel_action_s5(_kraus_ops(res), rho), rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_expand_preserves_cptp_s5_6():
    """expand of two CPTP channels is CPTP."""
    rng = np.random.default_rng(67)
    u = _rand_unitary_s5(rng, 2)
    v = _rand_unitary_s5(rng, 2)
    ch_u = Kraus([u])
    ch_v = Kraus([v])
    assert ch_u.is_cptp()
    assert ch_v.is_cptp()
    expanded = ch_u.expand(ch_v)
    assert expanded.is_cptp()

def test_qsc_noobs_r2_compose_preserves_cptp_s5_7():
    """compose of two CPTP channels is CPTP."""
    rng = np.random.default_rng(71)
    u = _rand_unitary_s5(rng, 2)
    v = _rand_unitary_s5(rng, 2)
    ch_u = Kraus([u])
    ch_v = Kraus([v])
    composed = ch_u.compose(ch_v)
    assert composed.is_cptp()

def test_qsc_noobs_r2_init_tuple_right_none_stored_s5_8():
    """Tuple (left, None) stores right as None and data returns list."""
    rng = np.random.default_rng(79)
    k = _rand_complex_matrix_s5(rng, 2)
    ch = Kraus(([k], None))
    data = ch.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], k, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_tuple_equal_left_right_collapses_s5_9():
    """When left and right Kraus lists are equal, right is collapsed to None."""
    rng = np.random.default_rng(83)
    k = _rand_complex_matrix_s5(rng, 2)
    ch = Kraus(([k], [k]))
    data = ch.data
    assert isinstance(data, list)
    np.testing.assert_allclose(data[0], k, rtol=1e-06, atol=1e-07)
