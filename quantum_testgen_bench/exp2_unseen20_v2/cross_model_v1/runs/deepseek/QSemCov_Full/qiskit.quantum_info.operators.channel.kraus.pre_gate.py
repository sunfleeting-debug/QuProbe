# === Segment 0 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

def _rand_unitary(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _rand_kraus(dim, n_ops, seed):
    """Return a random CPTP Kraus list of n_ops operators on `dim`."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        ops.append(m)
    s = sum((k.conj().T @ k for k in ops))
    w, v = np.linalg.eigh(s)
    inv_sqrt = v @ np.diag(1.0 / np.sqrt(w)) @ v.conj().T
    return [k @ inv_sqrt for k in ops]

def _depolarizing_kraus(p, dim=2):
    """Depolarizing channel Kraus operators."""
    eye = np.eye(dim, dtype=complex)
    ops = [np.sqrt(1 - p) * eye]
    for i in range(dim):
        for j in range(dim):
            if i == j:
                continue
            e = np.zeros((dim, dim), dtype=complex)
            e[i, j] = 1.0
            ops.append(np.sqrt(p / (dim * dim - 1)) * e)
    return ops

def test_init_single_matrix_s0_1():
    u = _rand_unitary(2, 1)
    k = Kraus(u)
    assert len(k.data) == 1
    assert np.allclose(k.data[0], u)
    assert k.input_dims() == (2,)
    assert k.output_dims() == (2,)
    assert k.is_cptp()

def test_init_list_of_matrices_s0_2():
    ops = _rand_kraus(2, 3, 2)
    k = Kraus(ops)
    assert len(k.data) == 3
    for a, b in zip(k.data, ops):
        assert np.allclose(a, b)
    assert k.is_cptp()

def test_init_tuple_left_right_s0_3():
    ops_l = _rand_kraus(2, 2, 3)
    ops_r = _rand_kraus(2, 2, 4)
    k = Kraus((ops_l, ops_r))
    assert isinstance(k.data, tuple)
    assert len(k.data[0]) == 2
    assert len(k.data[1]) == 2
    assert not k.is_cptp()

def test_init_tuple_equal_left_right_collapses_s0_4():
    ops = _rand_kraus(2, 2, 5)
    k = Kraus((ops, ops))
    assert isinstance(k.data, list)
    assert len(k.data) == 2

def test_init_tuple_right_none_s0_5():
    ops = _rand_kraus(2, 2, 6)
    k = Kraus((ops, None))
    assert isinstance(k.data, list)
    assert k.is_cptp()

def test_init_mismatched_dimensions_raises_s0_6():
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([a, b])

def test_init_invalid_input_raises_s0_7():
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_init_from_choi_s0_8():
    ops = _rand_kraus(2, 2, 7)
    k = Kraus(ops)
    c = Choi(k)
    k2 = Kraus(c)
    assert k2.is_cptp()
    assert np.allclose(Choi(k2).data, c.data)

def test_init_from_superop_s0_9():
    ops = _rand_kraus(2, 2, 8)
    k = Kraus(ops)
    s = SuperOp(k)
    k2 = Kraus(s)
    assert k2.is_cptp()
    assert np.allclose(SuperOp(k2).data, s.data)

def test_init_from_operator_s0_10():
    u = _rand_unitary(2, 9)
    op = Operator(u)
    k = Kraus(op)
    assert len(k.data) == 1
    assert np.allclose(k.data[0], u)

def test_init_with_dims_s0_11():
    ops = _rand_kraus(4, 2, 10)
    k = Kraus(ops, input_dims=(2, 2), output_dims=(2, 2))
    assert k.input_dims() == (2, 2)
    assert k.output_dims() == (2, 2)

def test_is_cptp_true_s0_12():
    ops = _rand_kraus(2, 3, 11)
    k = Kraus(ops)
    assert k.is_cptp()

def test_is_cptp_false_not_trace_preserving_s0_13():
    ops = [np.eye(2, dtype=complex) * 0.5]
    k = Kraus(ops)
    assert not k.is_cptp()

def test_is_cptp_tolerance_s0_14():
    ops = _rand_kraus(2, 2, 13)
    ops2 = [ops[0] * (1 + 1e-10), ops[1]]
    k = Kraus(ops2)
    assert k.is_cptp(atol=1e-06, rtol=1e-06)
    assert not k.is_cptp(atol=1e-14, rtol=1e-14)

def test_conjugate_s0_15():
    ops = _rand_kraus(2, 2, 14)
    k = Kraus(ops)
    kc = k.conjugate()
    for a, b in zip(kc.data, ops):
        assert np.allclose(a, np.conj(b))

def test_conjugate_with_right_s0_16():
    ops_l = _rand_kraus(2, 2, 15)
    ops_r = _rand_kraus(2, 2, 16)
    k = Kraus((ops_l, ops_r))
    kc = k.conjugate()
    assert isinstance(kc.data, tuple)
    for a, b in zip(kc.data[0], ops_l):
        assert np.allclose(a, np.conj(b))
    for a, b in zip(kc.data[1], ops_r):
        assert np.allclose(a, np.conj(b))

def test_transpose_s0_17():
    ops = _rand_kraus(2, 2, 17)
    k = Kraus(ops)
    kt = k.transpose()
    for a, b in zip(kt.data, ops):
        assert np.allclose(a, np.transpose(b))
    assert kt.input_dims() == k.output_dims()
    assert kt.output_dims() == k.input_dims()

def test_adjoint_s0_18():
    ops = _rand_kraus(2, 2, 18)
    k = Kraus(ops)
    ka = k.adjoint()
    for a, b in zip(ka.data, ops):
        assert np.allclose(a, np.conj(np.transpose(b)))
    assert ka.input_dims() == k.output_dims()
    assert ka.output_dims() == k.input_dims()

def test_adjoint_involution_s0_19():
    ops = _rand_kraus(2, 2, 19)
    k = Kraus(ops)
    kaa = k.adjoint().adjoint()
    for a, b in zip(kaa.data, ops):
        assert np.allclose(a, b)

def test_compose_basic_s0_20():
    ops_a = _rand_kraus(2, 2, 20)
    ops_b = _rand_kraus(2, 2, 21)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    kc = ka.compose(kb)
    expected = SuperOp(ka).compose(SuperOp(kb))
    assert np.allclose(SuperOp(kc).data, expected.data)

def test_compose_front_s0_21():
    ops_a = _rand_kraus(2, 2, 22)
    ops_b = _rand_kraus(2, 2, 23)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    kc = ka.compose(kb, front=True)
    expected = SuperOp(ka).compose(SuperOp(kb), front=True)
    assert np.allclose(SuperOp(kc).data, expected.data)

def test_compose_with_operator_s0_22():
    ops = _rand_kraus(2, 2, 24)
    u = _rand_unitary(2, 25)
    k = Kraus(ops)
    kc = k.compose(Operator(u))
    expected = SuperOp(k).compose(SuperOp(Operator(u)))
    assert np.allclose(SuperOp(kc).data, expected.data)

def test_compose_with_qargs_s0_23():
    ops_a = _rand_kraus(4, 2, 26)
    ops_b = _rand_kraus(2, 2, 27)
    ka = Kraus(ops_a, input_dims=(2, 2), output_dims=(2, 2))
    kb = Kraus(ops_b)
    kc = ka.compose(kb, qargs=[0])
    expected = SuperOp(ka).compose(SuperOp(kb), qargs=[0])
    assert np.allclose(SuperOp(kc).data, expected.data)

def test_compose_with_right_operators_s0_24():
    ops_al = _rand_kraus(2, 2, 28)
    ops_ar = _rand_kraus(2, 2, 29)
    ops_bl = _rand_kraus(2, 2, 30)
    ops_br = _rand_kraus(2, 2, 31)
    ka = Kraus((ops_al, ops_ar))
    kb = Kraus((ops_bl, ops_br))
    kc = ka.compose(kb)
    assert isinstance(kc.data, tuple)
    assert len(kc.data[0]) == 4
    assert len(kc.data[1]) == 4

def test_tensor_s0_25():
    ops_a = _rand_kraus(2, 2, 32)
    ops_b = _rand_kraus(2, 2, 33)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    kt = ka.tensor(kb)
    assert kt.input_dims() == (2, 2)
    assert kt.output_dims() == (2, 2)
    assert len(kt.data) == 4
    assert np.allclose(kt.data[0], np.kron(ops_a[0], ops_b[0]))
    assert np.allclose(kt.data[1], np.kron(ops_a[0], ops_b[1]))
    assert np.allclose(kt.data[2], np.kron(ops_a[1], ops_b[0]))
    assert np.allclose(kt.data[3], np.kron(ops_a[1], ops_b[1]))
    assert kt.is_cptp()

def test_expand_s0_26():
    ops_a = _rand_kraus(2, 2, 34)
    ops_b = _rand_kraus(2, 2, 35)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    ke = ka.expand(kb)
    assert np.allclose(ke.data[0], np.kron(ops_b[0], ops_a[0]))
    assert ke.is_cptp()

def test_tensor_with_right_s0_27():
    ops_al = _rand_kraus(2, 2, 36)
    ops_ar = _rand_kraus(2, 2, 37)
    ops_bl = _rand_kraus(2, 2, 38)
    ops_br = _rand_kraus(2, 2, 39)
    ka = Kraus((ops_al, ops_ar))
    kb = Kraus((ops_bl, ops_br))
    kt = ka.tensor(kb)
    assert isinstance(kt.data, tuple)
    assert len(kt.data[0]) == 4
    assert len(kt.data[1]) == 4

def test_tensor_with_operator_s0_28():
    ops = _rand_kraus(2, 2, 40)
    u = _rand_unitary(2, 41)
    k = Kraus(ops)
    kt = k.tensor(Operator(u))
    assert kt.input_dims() == (2, 2)
    assert kt.output_dims() == (2, 2)

def test_add_s0_29():
    ops_a = _rand_kraus(2, 2, 42)
    ops_b = _rand_kraus(2, 2, 43)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    ks = ka + kb
    expected = Choi(ka) + Choi(kb)
    assert np.allclose(Choi(ks).data, expected.data)

def test_sub_s0_30():
    ops_a = _rand_kraus(2, 2, 44)
    ops_b = _rand_kraus(2, 2, 45)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    kd = ka - kb
    expected = Choi(ka) - Choi(kb)
    assert np.allclose(Choi(kd).data, expected.data)

def test_add_with_operator_s0_31():
    ops = _rand_kraus(2, 2, 46)
    u = _rand_unitary(2, 47)
    k = Kraus(ops)
    ks = k + Operator(u)
    expected = Choi(k) + Choi(Operator(u))
    assert np.allclose(Choi(ks).data, expected.data)

def test_multiply_positive_real_s0_32():
    ops = _rand_kraus(2, 2, 48)
    k = Kraus(ops)
    km = k * 4.0
    for a, b in zip(km.data, ops):
        assert np.allclose(a, 2.0 * b)

def test_multiply_negative_real_s0_33():
    ops = _rand_kraus(2, 2, 49)
    k = Kraus(ops)
    km = k * -1.0
    expected = Choi(k) * -1.0
    assert np.allclose(Choi(km).data, expected.data)

def test_multiply_complex_s0_34():
    ops = _rand_kraus(2, 2, 50)
    k = Kraus(ops)
    km = k * 1j
    expected = Choi(k) * 1j
    assert np.allclose(Choi(km).data, expected.data)

def test_multiply_invalid_raises_s0_35():
    ops = _rand_kraus(2, 2, 51)
    k = Kraus(ops)
    with pytest.raises(QiskitError):
        k._multiply('not a number')

def test_multiply_with_right_s0_36():
    ops_l = _rand_kraus(2, 2, 52)
    ops_r = _rand_kraus(2, 2, 53)
    k = Kraus((ops_l, ops_r))
    km = k * 4.0
    assert isinstance(km.data, tuple)
    for a, b in zip(km.data[0], ops_l):
        assert np.allclose(a, 2.0 * b)
    for a, b in zip(km.data[1], ops_r):
        assert np.allclose(a, 2.0 * b)

def test_evolve_statevector_s0_37():
    ops = _rand_kraus(2, 2, 54)
    k = Kraus(ops)
    sv = np.array([1.0, 0.0], dtype=complex)
    out = k._evolve(sv)
    expected = SuperOp(k)._evolve(sv)
    assert np.allclose(out.data, expected.data)

def test_evolve_density_matrix_s0_38():
    ops = _rand_kraus(2, 2, 55)
    k = Kraus(ops)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    out = k._evolve(rho)
    expected = SuperOp(k)._evolve(rho)
    assert np.allclose(out.data, expected.data)

def test_data_property_list_s0_39():
    ops = _rand_kraus(2, 2, 56)
    k = Kraus(ops)
    assert isinstance(k.data, list)
    assert len(k.data) == 2

def test_data_property_tuple_s0_40():
    ops_l = _rand_kraus(2, 2, 57)
    ops_r = _rand_kraus(2, 2, 58)
    k = Kraus((ops_l, ops_r))
    assert isinstance(k.data, tuple)
    assert len(k.data) == 2

def test_is_matrix_ndarray_s0_41():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2))
    assert not _is_matrix(np.array([1, 2, 3]))
    assert not _is_matrix(np.zeros((2, 2, 2)))

def test_is_matrix_list_s0_42():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix([[1, 0], [0, 1]])
    assert not _is_matrix([1, 2, 3])

def test_two_qubit_kraus_s0_43():
    ops = _rand_kraus(4, 3, 59)
    k = Kraus(ops, input_dims=(2, 2), output_dims=(2, 2))
    assert k.is_cptp()
    assert k.input_dims() == (2, 2)
    assert k.output_dims() == (2, 2)
    s = sum((op.conj().T @ op for op in k.data))
    assert np.allclose(s, np.eye(4))

def test_two_qubit_tensor_cptp_s0_44():
    ops_a = _rand_kraus(2, 2, 60)
    ops_b = _rand_kraus(2, 2, 61)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    kt = ka.tensor(kb)
    assert kt.is_cptp()
    s = sum((op.conj().T @ op for op in kt.data))
    assert np.allclose(s, np.eye(4))

def test_compose_identity_s0_45():
    ops = _rand_kraus(2, 2, 62)
    k = Kraus(ops)
    ident = Kraus(np.eye(2, dtype=complex))
    kc = k.compose(ident)
    assert np.allclose(SuperOp(kc).data, SuperOp(k).data)

def test_tensor_identity_s0_46():
    ops = _rand_kraus(2, 2, 63)
    k = Kraus(ops)
    ident = Kraus(np.eye(2, dtype=complex))
    kt = k.tensor(ident)
    expected = SuperOp(k).tensor(SuperOp(ident))
    assert np.allclose(SuperOp(kt).data, expected.data)

def test_conjugate_does_not_mutate_original_s0_47():
    ops = _rand_kraus(2, 2, 64)
    k = Kraus(ops)
    original = [op.copy() for op in k.data]
    _ = k.conjugate()
    for a, b in zip(k.data, original):
        assert np.allclose(a, b)

def test_transpose_does_not_mutate_original_s0_48():
    ops = _rand_kraus(2, 2, 65)
    k = Kraus(ops)
    original = [op.copy() for op in k.data]
    _ = k.transpose()
    for a, b in zip(k.data, original):
        assert np.allclose(a, b)

def test_adjoint_does_not_mutate_original_s0_49():
    ops = _rand_kraus(2, 2, 66)
    k = Kraus(ops)
    original = [op.copy() for op in k.data]
    _ = k.adjoint()
    for a, b in zip(k.data, original):
        assert np.allclose(a, b)

def test_choi_roundtrip_s0_50():
    ops = _rand_kraus(2, 3, 67)
    k = Kraus(ops)
    c = Choi(k)
    k2 = Kraus(c)
    assert k2.is_cptp()
    assert np.allclose(Choi(k2).data, c.data)

def test_superop_roundtrip_s0_51():
    ops = _rand_kraus(2, 3, 68)
    k = Kraus(ops)
    s = SuperOp(k)
    k2 = Kraus(s)
    assert k2.is_cptp()
    assert np.allclose(SuperOp(k2).data, s.data)

def test_single_identity_kraus_s0_52():
    k = Kraus(np.eye(2, dtype=complex))
    assert k.is_cptp()
    assert len(k.data) == 1
    assert np.allclose(k.data[0], np.eye(2))

def test_zero_kraus_not_cptp_s0_53():
    k = Kraus(np.zeros((2, 2), dtype=complex))
    assert not k.is_cptp()

def test_three_qubit_kraus_s0_54():
    ops = _rand_kraus(8, 2, 69)
    k = Kraus(ops, input_dims=(2, 2, 2), output_dims=(2, 2, 2))
    assert k.is_cptp()
    assert k.input_dims() == (2, 2, 2)
    assert k.output_dims() == (2, 2, 2)
    s = sum((op.conj().T @ op for op in k.data))
    assert np.allclose(s, np.eye(8))

# === Segment 1 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

def _rand_unitary_s1(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _rand_kraus_s1(dim, n_ops, seed):
    """Return a random CPTP Kraus list of n_ops operators on `dim`."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        ops.append(m)
    s = sum((k.conj().T @ k for k in ops))
    w, v = np.linalg.eigh(s)
    inv_sqrt = v @ np.diag(1.0 / np.sqrt(w)) @ v.conj().T
    return [k @ inv_sqrt for k in ops]

def _depolarizing_kraus_s1(p, dim=2):
    """Depolarizing channel Kraus operators."""
    eye = np.eye(dim, dtype=complex)
    ops = [np.sqrt(1 - p) * eye]
    for i in range(dim):
        for j in range(dim):
            if i == j:
                continue
            e = np.zeros((dim, dim), dtype=complex)
            e[i, j] = 1.0
            ops.append(np.sqrt(p / (dim * dim - 1)) * e)
    return ops

def test_is_cptp_false_with_right_s1_1():
    ops = _rand_kraus_s1(2, 2, 12)
    right = [0.5 * op for op in ops]
    k = Kraus((ops, right))
    assert not k.is_cptp()

# === Segment 2 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

def _rand_unitary_s2(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _rand_kraus_s2(dim, n_ops, seed):
    """Return a random CPTP Kraus list of n_ops operators on `dim`."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        ops.append(m)
    s = sum((k.conj().T @ k for k in ops))
    w, v = np.linalg.eigh(s)
    inv_sqrt = v @ np.diag(1.0 / np.sqrt(w)) @ v.conj().T
    return [k @ inv_sqrt for k in ops]

def _depolarizing_kraus_s2(p, dim=2):
    """Kraus operators for the depolarizing channel on `dim`."""
    eye = np.eye(dim, dtype=complex)
    ops = [np.sqrt(1.0 - p) * eye]
    for i in range(dim):
        for j in range(dim):
            if i == j:
                continue
            e = np.zeros((dim, dim), dtype=complex)
            e[i, j] = 1.0
            ops.append(np.sqrt(p / (dim * dim)) * e)
    return ops

def _assert_kraus_close(k1, k2, atol=1e-08):
    """Compare two Kraus channels by their Choi matrices (basis independent)."""
    c1 = Choi(k1).data
    c2 = Choi(k2).data
    assert c1.shape == c2.shape
    assert np.allclose(c1, c2, atol=atol)

def test_init_from_single_matrix_ndarray_s2_1():
    """A single 2x2 ndarray is treated as a single Kraus operator."""
    u = _rand_unitary_s2(2, seed=7)
    kraus = Kraus(u)
    assert kraus.dim == (2, 2)
    assert len(kraus.data) == 1
    assert np.allclose(kraus.data[0], u)
    rho = np.array([[0.7, 0.2 - 0.1j], [0.2 + 0.1j, 0.3]], dtype=complex)
    expected = u @ rho @ u.conj().T
    out = kraus._evolve(rho)
    assert np.allclose(out.data, expected, atol=1e-10)

def test_init_from_list_of_kraus_operators_s2_2():
    """A list of Kraus matrices is accepted and preserved."""
    ops = _rand_kraus_s2(2, 3, seed=11)
    kraus = Kraus(ops)
    assert kraus.dim == (2, 2)
    assert len(kraus.data) == 3
    for got, exp in zip(kraus.data, ops):
        assert np.allclose(got, exp)
    assert kraus.is_cptp()

def test_init_from_choi_and_superop_s2_3():
    """Choi and SuperOp inputs are converted to Kraus form."""
    ops = _rand_kraus_s2(2, 3, seed=19)
    kraus = Kraus(ops)
    choi = Choi(kraus)
    superop = SuperOp(kraus)
    from_choi = Kraus(choi)
    from_superop = Kraus(superop)
    assert from_choi.dim == (2, 2)
    assert from_superop.dim == (2, 2)
    _assert_kraus_close(from_choi, kraus)
    _assert_kraus_close(from_superop, kraus)

def test_init_from_operator_s2_4():
    """An Operator input is converted to a Kraus channel."""
    u = _rand_unitary_s2(2, seed=23)
    op = Operator(u)
    kraus = Kraus(op)
    assert kraus.dim == (2, 2)
    assert len(kraus.data) == 1
    assert np.allclose(kraus.data[0], u)

def test_init_with_explicit_dims_s2_5():
    """Explicit input_dims/output_dims are respected."""
    ops = _rand_kraus_s2(4, 2, seed=29)
    kraus = Kraus(ops, input_dims=(2, 2), output_dims=(2, 2))
    assert kraus.input_dims() == (2, 2)
    assert kraus.output_dims() == (2, 2)
    assert kraus.dim == (4, 4)

def test_init_invalid_data_raises_s2_6():
    """Invalid data types raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not a valid channel')
    with pytest.raises(QiskitError):
        Kraus(12345)

def test_init_empty_list_raises_s2_7():
    """An empty list cannot define a Kraus channel."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_init_ragged_list_raises_s2_8():
    """A list of mismatched-shape Kraus operators raises QiskitError."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([a, b])

def test_transpose_kraus_operators_s2_9():
    """transpose() transposes each Kraus operator and preserves dims."""
    ops = _rand_kraus_s2(2, 3, seed=31)
    kraus = Kraus(ops)
    trans = kraus.transpose()
    assert isinstance(trans, Kraus)
    assert trans.dim == kraus.dim
    assert len(trans.data) == len(kraus.data)
    for got, exp in zip(trans.data, ops):
        assert np.allclose(got, exp.T)
    back = trans.transpose()
    for got, exp in zip(back.data, ops):
        assert np.allclose(got, exp)

def test_transpose_matches_choi_transpose_s2_10():
    """Kraus.transpose agrees with Choi.transpose."""
    ops = _rand_kraus_s2(2, 2, seed=37)
    kraus = Kraus(ops)
    _assert_kraus_close(kraus.transpose(), Choi(kraus).transpose())

def test_transpose_non_symmetric_operator_s2_11():
    """Transpose of a non-symmetric single Kraus operator is exact."""
    a = np.array([[1.0, 2j], [3.0, 4.0]], dtype=complex)
    kraus = Kraus(a)
    trans = kraus.transpose()
    assert np.allclose(trans.data[0], a.T)
    assert not np.allclose(trans.data[0], a)

def test_compose_basic_s2_12():
    """compose() of two Kraus channels produces the composed channel."""
    k1 = Kraus(_rand_kraus_s2(2, 2, seed=41))
    k2 = Kraus(_rand_kraus_s2(2, 3, seed=43))
    composed = k1.compose(k2)
    assert isinstance(composed, Kraus)
    assert composed.dim == (2, 2)
    assert len(composed.data) == len(k1.data) * len(k2.data)
    expected = Choi(k1).compose(Choi(k2))
    assert np.allclose(Choi(composed).data, expected.data, atol=1e-08)

def test_compose_front_s2_13():
    """compose(front=True) reverses the composition order."""
    k1 = Kraus(_rand_kraus_s2(2, 2, seed=47))
    k2 = Kraus(_rand_kraus_s2(2, 2, seed=53))
    front = k1.compose(k2, front=True)
    back = k2.compose(k1)
    _assert_kraus_close(front, back)

def test_compose_with_qargs_s2_14():
    """compose() with qargs composes on a subsystem of a 2-qubit channel."""
    k1 = Kraus(_rand_kraus_s2(4, 2, seed=59), input_dims=(2, 2), output_dims=(2, 2))
    k2 = Kraus(_rand_kraus_s2(2, 2, seed=61))
    composed = k1.compose(k2, qargs=[0])
    assert isinstance(composed, Kraus)
    assert composed.dim == (4, 4)
    expected = Choi(k1).compose(Choi(k2), qargs=[0])
    assert np.allclose(Choi(composed).data, expected.data, atol=1e-08)

def test_compose_with_operator_s2_15():
    """compose() accepts an Operator as the other channel."""
    k1 = Kraus(_rand_kraus_s2(2, 2, seed=67))
    u = _rand_unitary_s2(2, seed=71)
    composed = k1.compose(Operator(u))
    assert isinstance(composed, Kraus)
    assert composed.dim == (2, 2)
    expected = Choi(k1).compose(Choi(Operator(u)))
    assert np.allclose(Choi(composed).data, expected.data, atol=1e-08)

def test_compose_identity_is_noop_s2_16():
    """Composing with the identity channel leaves the channel unchanged."""
    k = Kraus(_rand_kraus_s2(2, 3, seed=73))
    ident = Kraus(np.eye(2, dtype=complex))
    _assert_kraus_close(k.compose(ident), k)
    _assert_kraus_close(ident.compose(k), k)

def test_compose_dimension_mismatch_raises_s2_17():
    """Composing channels with incompatible dimensions raises QiskitError."""
    k1 = Kraus(_rand_kraus_s2(2, 2, seed=79))
    k2 = Kraus(_rand_kraus_s2(3, 2, seed=83))
    with pytest.raises(QiskitError):
        k1.compose(k2)

def test_conjugate_and_adjoint_relations_s2_18():
    """conjugate and adjoint act elementwise on Kraus operators."""
    ops = _rand_kraus_s2(2, 3, seed=89)
    kraus = Kraus(ops)
    conj = kraus.conjugate()
    adj = kraus.adjoint()
    for got, exp in zip(conj.data, ops):
        assert np.allclose(got, exp.conj())
    for got, exp in zip(adj.data, ops):
        assert np.allclose(got, exp.conj().T)
    _assert_kraus_close(adj, conj.transpose())

def test_tensor_and_expand_s2_19():
    """tensor and expand produce 4x4 channels with correct ordering."""
    k1 = Kraus(_rand_kraus_s2(2, 2, seed=97))
    k2 = Kraus(_rand_kraus_s2(2, 2, seed=101))
    t = k1.tensor(k2)
    e = k1.expand(k2)
    assert t.dim == (4, 4)
    assert e.dim == (4, 4)
    assert len(t.data) == len(k1.data) * len(k2.data)
    assert len(e.data) == len(k1.data) * len(k2.data)
    assert np.allclose(Choi(t).data, Choi(k1).tensor(Choi(k2)).data, atol=1e-08)
    assert np.allclose(Choi(e).data, Choi(k1).expand(Choi(k2)).data, atol=1e-08)

def test_is_cptp_true_and_false_s2_20():
    """is_cptp distinguishes valid CPTP channels from invalid ones."""
    good = Kraus(_rand_kraus_s2(2, 3, seed=103))
    assert good.is_cptp()
    bad = Kraus([2.0 * np.eye(2, dtype=complex)])
    assert not bad.is_cptp()
    choi = np.zeros((4, 4), dtype=complex)
    choi[0, 0] = 1.0
    choi[3, 3] = -0.5
    choi[0, 3] = 0.0
    choi[3, 0] = 0.0
    superop = SuperOp(Choi(choi))
    non_cp = Kraus(superop)
    assert not non_cp.is_cptp()

# === Segment 3 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

def _rand_unitary_s3(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _rand_kraus_s3(dim, n_ops, seed):
    """Return a random CPTP Kraus list of n_ops operators on `dim`."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        ops.append(m)
    s = sum((k.conj().T @ k for k in ops))
    w, v = np.linalg.eigh(s)
    inv_sqrt = v @ np.diag(1.0 / np.sqrt(w)) @ v.conj().T
    return [k @ inv_sqrt for k in ops]

def _depolarizing_kraus_s3(p, dim=2):
    """Kraus operators for the depolarizing channel on `dim`."""
    eye = np.eye(dim, dtype=complex)
    ops = [np.sqrt(1.0 - p) * eye]
    for i in range(dim):
        for j in range(dim):
            if i == j:
                continue
            e = np.zeros((dim, dim), dtype=complex)
            e[i, j] = 1.0
            ops.append(np.sqrt(p / (dim * dim)) * e)
    return ops

def _channel_action(kraus, rho):
    return sum((k @ rho @ k.conj().T for k in kraus.data))

def test_init_from_instruction_s3_1():
    """Line 125: Kraus initialized from a circuit Instruction."""
    qc = QuantumCircuit(1)
    qc.h(0)
    instr = qc.data[0][0]
    kraus = Kraus(instr)
    assert kraus.dim == (2, 2)
    assert len(kraus.data) == 1
    rho = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]], dtype=complex)
    expected = Operator(qc).data @ rho @ Operator(qc).data.conj().T
    actual = _channel_action(kraus, rho)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert kraus.is_cptp()

def test_init_from_operator_s3_2():
    """Line 134: Kraus initialized from a BaseOperator (Operator)."""
    u = _rand_unitary_s3(2, seed=3)
    op = Operator(u)
    kraus = Kraus(op)
    assert kraus.dim == (2, 2)
    assert len(kraus.data) == 1
    rho = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]], dtype=complex)
    expected = u @ rho @ u.conj().T
    actual = _channel_action(kraus, rho)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert kraus.is_cptp()

def test_init_from_single_matrix_ndarray_s3_3():
    """Line 146: Kraus initialized from a single 2D numpy matrix."""
    u = _rand_unitary_s3(2, seed=5)
    kraus = Kraus(u)
    assert kraus.dim == (2, 2)
    assert len(kraus.data) == 1
    rho = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]], dtype=complex)
    expected = u @ rho @ u.conj().T
    actual = _channel_action(kraus, rho)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert kraus.is_cptp()

def test_init_from_list_of_kraus_matrices_s3_4():
    """Line 146: Kraus initialized from a list of Kraus matrices."""
    ops = _rand_kraus_s3(2, 3, seed=17)
    kraus = Kraus(ops)
    assert kraus.dim == (2, 2)
    assert len(kraus.data) == 3
    assert kraus.is_cptp()
    for k_new, k_old in zip(kraus.data, ops):
        np.testing.assert_allclose(k_new, k_old, atol=1e-12)

def test_init_with_explicit_dims_s3_5():
    """Line 146: Kraus initialized with explicit input/output dims."""
    ops = _rand_kraus_s3(2, 2, seed=29)
    kraus = Kraus(ops, input_dims=(2,), output_dims=(2,))
    assert kraus.dim == (2, 2)
    assert kraus.is_cptp()

def test_init_invalid_data_raises_s3_6():
    """Invalid data should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not a valid channel')

def test_transpose_involution_s3_7():
    """Transpose applied twice returns the original channel."""
    ops = _rand_kraus_s3(2, 3, seed=37)
    kraus = Kraus(ops)
    twice = kraus.transpose().transpose()
    np.testing.assert_allclose(Choi(twice).data, Choi(kraus).data, atol=1e-10)

def test_transpose_does_not_mutate_original_s3_8():
    """Transpose must not modify the original Kraus data."""
    ops = _rand_kraus_s3(2, 2, seed=41)
    kraus = Kraus(ops)
    original = copy.deepcopy(kraus.data)
    _ = kraus.transpose()
    for a, b in zip(kraus.data, original):
        np.testing.assert_allclose(a, b, atol=1e-12)

def test_compose_front_s3_9():
    """Lines 249, 251: compose with front=True reverses order."""
    ops1 = _rand_kraus_s3(2, 2, seed=53)
    ops2 = _rand_kraus_s3(2, 2, seed=59)
    k1 = Kraus(ops1)
    k2 = Kraus(ops2)
    composed_front = k1.compose(k2, front=True)
    composed_back = k1.compose(k2, front=False)
    expected = k2.compose(k1)
    np.testing.assert_allclose(Choi(composed_front).data, Choi(expected).data, atol=1e-10)
    assert not np.allclose(Choi(composed_front).data, Choi(composed_back).data, atol=1e-08)

def test_compose_dimension_mismatch_raises_s3_10():
    """Compose with mismatched dimensions raises QiskitError."""
    k1 = Kraus(_rand_kraus_s3(2, 2, seed=73))
    k2 = Kraus(_rand_kraus_s3(3, 2, seed=79))
    with pytest.raises(QiskitError):
        k1.compose(k2)

def test_compose_with_identity_s3_11():
    """Composing with the identity channel leaves the channel unchanged."""
    ops = _rand_kraus_s3(2, 3, seed=83)
    kraus = Kraus(ops)
    ident = Kraus(np.eye(2, dtype=complex))
    composed = kraus.compose(ident)
    np.testing.assert_allclose(Choi(composed).data, Choi(kraus).data, atol=1e-10)
    composed2 = ident.compose(kraus)
    np.testing.assert_allclose(Choi(composed2).data, Choi(kraus).data, atol=1e-10)

# === Segment 4 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

def _rand_complex_matrix(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary_s4(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_density(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s4(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _make_kraus_pair(seed=42, d=2):
    """Build a non-trivial CPTP Kraus channel with 2 complex Kraus ops."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2 * d, d)) + 1j * rng.normal(size=(2 * d, d))
    Q, _ = np.linalg.qr(Z)
    K0 = Q[:d, :]
    K1 = Q[d:, :]
    return [K0, K1]

def test_qsc_r1_transpose_right_kraus_branch_s4_1():
    """L212: Kraus.transpose must transpose the right Kraus list when present."""
    d = 2
    kl = _make_kraus_pair(seed=11, d=d)
    kr = _make_kraus_pair(seed=12, d=d)
    assert not np.allclose(kl, kr)
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    trans = chan.transpose()
    for orig, got in zip(kl, trans._data[0]):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-06, atol=1e-07)
    for orig, got in zip(kr, trans._data[1]):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-06, atol=1e-07)
    assert not np.allclose(trans._data[0][0], kl[0])
    assert not np.allclose(trans._data[1][0], kr[0])
    assert trans._op_shape == chan._op_shape.transpose()

def test_qsc_r1_adjoint_right_kraus_branch_s4_2():
    """L222: Kraus.adjoint must conjugate-transpose the right Kraus list."""
    d = 2
    kl = _make_kraus_pair(seed=21, d=d)
    kr = _make_kraus_pair(seed=22, d=d)
    assert not np.allclose(kl, kr)
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    adj = chan.adjoint()
    for orig, got in zip(kl, adj._data[0]):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-06, atol=1e-07)
    for orig, got in zip(kr, adj._data[1]):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-06, atol=1e-07)
    assert not np.allclose(adj._data[0][0], kl[0])
    assert not np.allclose(adj._data[1][0], kr[0])
    assert adj._op_shape == chan._op_shape.transpose()

def test_qsc_r1_adjoint_involution_and_conjugate_relation_s4_3():
    """Adjoint is an involution; adjoint == conjugate().transpose()."""
    d = 2
    kl = _make_kraus_pair(seed=31, d=d)
    kr = _make_kraus_pair(seed=32, d=d)
    chan = Kraus((kl, kr))
    adj = chan.adjoint()
    adj2 = adj.adjoint()
    for a, b in zip(chan._data[0], adj2._data[0]):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    for a, b in zip(chan._data[1], adj2._data[1]):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    conj_then_trans = chan.conjugate().transpose()
    for a, b in zip(adj._data[0], conj_then_trans._data[0]):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    for a, b in zip(adj._data[1], conj_then_trans._data[1]):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_right_kraus_branch_s4_4():
    """Kraus.conjugate must conjugate both left and right Kraus lists."""
    d = 2
    kl = _make_kraus_pair(seed=41, d=d)
    kr = _make_kraus_pair(seed=42, d=d)
    chan = Kraus((kl, kr))
    conj = chan.conjugate()
    for orig, got in zip(kl, conj._data[0]):
        np.testing.assert_allclose(got, np.conj(orig), rtol=1e-06, atol=1e-07)
    for orig, got in zip(kr, conj._data[1]):
        np.testing.assert_allclose(got, np.conj(orig), rtol=1e-06, atol=1e-07)
    assert not np.allclose(conj._data[0][0], kl[0])
    assert not np.allclose(conj._data[1][0], kr[0])

def test_qsc_r1_init_from_single_matrix_and_list_s4_5():
    """Kraus init from a single 2D matrix and from a list of matrices."""
    U = _rand_unitary_s4(2, seed=51)
    k_single = Kraus(U)
    assert len(k_single.data) == 1
    np.testing.assert_allclose(k_single.data[0], U, rtol=1e-06, atol=1e-07)
    ks = _make_kraus_pair(seed=52, d=2)
    k_list = Kraus(ks)
    assert len(k_list.data) == 2
    for a, b in zip(k_list.data, ks):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_from_tuple_left_right_s4_6():
    """Kraus init from (left, right) tuple preserves both lists."""
    kl = _make_kraus_pair(seed=61, d=2)
    kr = _make_kraus_pair(seed=62, d=2)
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    for a, b in zip(chan._data[0], kl):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    for a, b in zip(chan._data[1], kr):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_tuple_equal_left_right_collapses_s4_7():
    """When left == right, Kraus collapses to a single-sided representation."""
    kl = _make_kraus_pair(seed=71, d=2)
    chan = Kraus((kl, kl))
    assert chan._data[1] is None
    assert len(chan.data) == 2

def test_qsc_r1_is_cptp_true_and_false_s4_8():
    """is_cptp returns True for CPTP channels and False for non-CPTP."""
    ks = _make_kraus_pair(seed=81, d=2)
    chan = Kraus(ks)
    assert chan.is_cptp() is True
    bad = Kraus([0.5 * k for k in ks])
    assert bad.is_cptp() is False
    kl = _make_kraus_pair(seed=82, d=2)
    kr = _make_kraus_pair(seed=83, d=2)
    two_sided = Kraus((kl, kr))
    assert two_sided.is_cptp() is False

def test_qsc_r1_evolve_matches_explicit_action_s4_9():
    """Kraus._evolve matches explicit sum K rho K^dagger."""
    ks = _make_kraus_pair(seed=91, d=2)
    chan = Kraus(ks)
    rho = _rand_density(2, seed=92)
    out = chan._evolve(rho)
    expected = _channel_action_s4(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_compose_dimension_mismatch_raises_s4_10():
    """Compose with mismatched dimensions raises QiskitError."""
    A = Kraus(_make_kraus_pair(seed=121, d=2))
    B = Kraus(_make_kraus_pair(seed=122, d=3))
    with pytest.raises(QiskitError):
        A.compose(B)

def test_qsc_r1_add_and_sub_channels_s4_11():
    """__add__ and __sub__ produce channels matching Choi arithmetic."""
    ka = _make_kraus_pair(seed=141, d=2)
    kb = _make_kraus_pair(seed=142, d=2)
    A = Kraus(ka)
    B = Kraus(kb)
    added = A + B
    expected_choi = Choi(A)._add(Choi(B))
    np.testing.assert_allclose(Choi(added).data, expected_choi.data, rtol=1e-06, atol=1e-07)
    subbed = A - B
    expected_sub = Choi(A)._add(-Choi(B))
    np.testing.assert_allclose(Choi(subbed).data, expected_sub.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiply_positive_scalar_s4_12():
    """_multiply with positive scalar scales Kraus ops by sqrt."""
    ks = _make_kraus_pair(seed=151, d=2)
    chan = Kraus(ks)
    scaled = chan._multiply(4.0)
    for orig, got in zip(ks, scaled.data):
        np.testing.assert_allclose(got, 2.0 * orig, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiply_negative_and_complex_scalar_s4_13():
    """_multiply with negative/complex scalar routes through Choi."""
    ks = _make_kraus_pair(seed=161, d=2)
    chan = Kraus(ks)
    neg = chan._multiply(-1.0)
    expected = Kraus(Choi(chan)._multiply(-1.0))
    np.testing.assert_allclose(Choi(neg).data, Choi(expected).data, rtol=1e-06, atol=1e-07)
    comp = chan._multiply(1j)
    expected_c = Kraus(Choi(chan)._multiply(1j))
    np.testing.assert_allclose(Choi(comp).data, Choi(expected_c).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiply_non_number_raises_s4_14():
    """_multiply with non-number raises QiskitError."""
    chan = Kraus(_make_kraus_pair(seed=171, d=2))
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r1_multiply_right_kraus_branch_s4_15():
    """_multiply with positive scalar scales both left and right Kraus lists."""
    kl = _make_kraus_pair(seed=181, d=2)
    kr = _make_kraus_pair(seed=182, d=2)
    chan = Kraus((kl, kr))
    scaled = chan._multiply(9.0)
    for orig, got in zip(kl, scaled._data[0]):
        np.testing.assert_allclose(got, 3.0 * orig, rtol=1e-06, atol=1e-07)
    for orig, got in zip(kr, scaled._data[1]):
        np.testing.assert_allclose(got, 3.0 * orig, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_from_operator_and_circuit_s4_16():
    """Kraus init from Operator and QuantumCircuit matches Choi conversion."""
    U = _rand_unitary_s4(2, seed=191)
    op = Operator(U)
    chan_op = Kraus(op)
    expected = Kraus(Choi(op))
    np.testing.assert_allclose(Choi(chan_op).data, Choi(expected).data, rtol=1e-06, atol=1e-07)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.s(0)
    chan_qc = Kraus(qc)
    expected_qc = Kraus(Choi(qc))
    np.testing.assert_allclose(Choi(chan_qc).data, Choi(expected_qc).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_matrix_helper_s4_17():
    """_is_matrix distinguishes 2D arrays from higher-dim arrays."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix([np.eye(2), np.eye(2)]) is False

def test_qsc_r1_roundtrip_kraus_choi_superop_s4_18():
    """Kraus -> Choi -> Kraus and Kraus -> SuperOp -> Kraus round-trip."""
    ks = _make_kraus_pair(seed=201, d=2)
    chan = Kraus(ks)
    choi = Choi(chan)
    back = Kraus(choi)
    np.testing.assert_allclose(Choi(back).data, choi.data, rtol=1e-06, atol=1e-07)
    superop = SuperOp(chan)
    back2 = Kraus(superop)
    np.testing.assert_allclose(Choi(back2).data, choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolve_statevector_and_density_s4_19():
    """_evolve on a statevector and density matrix matches explicit action."""
    ks = _make_kraus_pair(seed=211, d=2)
    chan = Kraus(ks)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = chan._evolve(psi)
    expected = _channel_action_s4(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

def _rand_complex_matrix_s5(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary_s5(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_density_s5(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s5(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _make_kraus_pair_s5(seed=42, d=2):
    """Build a non-trivial CPTP Kraus channel with 2 complex Kraus ops."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2 * d, d)) + 1j * rng.normal(size=(2 * d, d))
    Q, _ = np.linalg.qr(Z)
    K0 = Q[:d, :]
    K1 = Q[d:, :]
    return [K0, K1]

def test_qsc_r1_transpose_right_kraus_branch_s5_1():
    """L212: Kraus.transpose must transpose the right Kraus list when present."""
    d = 2
    kl = _make_kraus_pair_s5(seed=11, d=d)
    kr = _make_kraus_pair_s5(seed=12, d=d)
    assert not np.allclose(kl, kr)
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    trans = chan.transpose()
    for orig, got in zip(kl, trans._data[0]):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-06, atol=1e-07)
    for orig, got in zip(kr, trans._data[1]):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-06, atol=1e-07)
    assert not np.allclose(trans._data[0][0], kl[0])
    assert not np.allclose(trans._data[1][0], kr[0])
    assert trans._op_shape == chan._op_shape.transpose()

def test_qsc_r1_adjoint_right_kraus_branch_s5_2():
    """L222: Kraus.adjoint must conjugate-transpose the right Kraus list."""
    d = 2
    kl = _make_kraus_pair_s5(seed=21, d=d)
    kr = _make_kraus_pair_s5(seed=22, d=d)
    assert not np.allclose(kl, kr)
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    adj = chan.adjoint()
    for orig, got in zip(kl, adj._data[0]):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-06, atol=1e-07)
    for orig, got in zip(kr, adj._data[1]):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-06, atol=1e-07)
    assert not np.allclose(adj._data[0][0], kl[0])
    assert not np.allclose(adj._data[1][0], kr[0])
    assert adj._op_shape == chan._op_shape.transpose()

# === Segment 6 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

def _rand_complex(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)

def _rand_unitary_s6(rng, d):
    z = _rand_complex(rng, (d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s6(rng, d):
    a = _rand_complex(rng, (d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rand_kraus_list(rng, d, n):
    """Return a list of n random complex dxd matrices (not necessarily CPTP)."""
    return [_rand_complex(rng, (d, d)) for _ in range(n)]

def _channel_action_s6(kraus_ops, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        out = out + k @ rho @ k.conj().T
    return out

def _kraus_left_ops(kr):
    """Extract the left Kraus list from a Kraus object (handles both data forms)."""
    data = kr.data
    if isinstance(data, tuple):
        return data[0]
    return data

def _kraus_right_ops(kr):
    data = kr.data
    if isinstance(data, tuple):
        return data[1]
    return None

def test_qsc_r2_transpose_right_kraus_branch_s6_1():
    """Reach L212: Kraus.transpose with a non-None right Kraus list."""
    rng = np.random.default_rng(42)
    d = 2
    left = _rand_kraus_list(rng, d, 2)
    right = _rand_kraus_list(rng, d, 2)
    assert not np.allclose(left, right)
    kr = Kraus((left, right))
    assert isinstance(kr.data, tuple)
    assert kr.data[1] is not None
    tr = kr.transpose()
    tr_left, tr_right = tr.data
    assert tr_right is not None
    for orig, got in zip(right, tr_right):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-06, atol=1e-07)
    for orig, got in zip(left, tr_left):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-06, atol=1e-07)
    assert not np.allclose(right[0], np.transpose(right[0]))
    assert tr._op_shape == kr._op_shape.transpose()

def test_qsc_r2_adjoint_right_kraus_branch_s6_2():
    """Reach L222: Kraus.adjoint with a non-None right Kraus list (conj+transpose)."""
    rng = np.random.default_rng(43)
    d = 2
    left = _rand_kraus_list(rng, d, 2)
    right = _rand_kraus_list(rng, d, 2)
    assert not np.allclose(left, right)
    kr = Kraus((left, right))
    adj = kr.adjoint()
    adj_left, adj_right = adj.data
    assert adj_right is not None
    for orig, got in zip(right, adj_right):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-06, atol=1e-07)
    for orig, got in zip(left, adj_left):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-06, atol=1e-07)
    assert not np.allclose(right[0], np.conj(np.transpose(right[0])))
    adj2 = adj.adjoint()
    for orig, got in zip(right, adj2.data[1]):
        np.testing.assert_allclose(got, orig, rtol=1e-06, atol=1e-07)
    assert adj._op_shape == kr._op_shape.transpose()

def test_qsc_r2_transpose_adjoint_roundtrip_right_branch_s6_3():
    """Round-trip: adjoint(transpose(kr)) == conjugate(kr) on right branch."""
    rng = np.random.default_rng(44)
    d = 2
    left = _rand_kraus_list(rng, d, 2)
    right = _rand_kraus_list(rng, d, 2)
    kr = Kraus((left, right))
    at = kr.transpose().adjoint()
    cj = kr.conjugate()
    for a, b in zip(at.data[0], cj.data[0]):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    for a, b in zip(at.data[1], cj.data[1]):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_tuple_left_dim_mismatch_raises_s6_4():
    """L125: tuple input with mismatched left Kraus shapes raises QiskitError."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([a, b], None))

def test_qsc_r2_init_tuple_right_dim_mismatch_raises_s6_5():
    """L134: tuple input with mismatched right Kraus shapes raises QiskitError."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([a], [a, b]))

def test_qsc_r2_init_list_dim_mismatch_raises_s6_6():
    """List input with mismatched Kraus shapes raises QiskitError."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([a, b])

def test_qsc_r2_expand_non_kraus_input_s6_7():
    """L265: expand with a non-Kraus input (Operator) converts via Kraus(other)."""
    rng = np.random.default_rng(48)
    d = 2
    u = _rand_unitary_s6(rng, d)
    kr = Kraus([u])
    op = Operator(u)
    expanded = kr.expand(op)
    assert expanded.dim == (4, 4)
    other_kr = Kraus(op)
    expected = [np.kron(k_other, k_self) for k_other in _kraus_left_ops(other_kr) for k_self in _kraus_left_ops(kr)]
    for got, exp in zip(_kraus_left_ops(expanded), expected):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)

def test_qsc_r2_expand_kraus_input_s6_8():
    """expand with a Kraus input: tensor(other, self) ordering."""
    rng = np.random.default_rng(49)
    d = 2
    u1 = _rand_unitary_s6(rng, d)
    u2 = _rand_unitary_s6(rng, d)
    kr1 = Kraus([u1])
    kr2 = Kraus([u2])
    expanded = kr1.expand(kr2)
    expected = [np.kron(u2, u1)]
    for got, exp in zip(_kraus_left_ops(expanded), expected):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_transpose_adjoint_identities_s6_9():
    """Algebraic identities on Kraus data: conj, transpose, adjoint."""
    rng = np.random.default_rng(53)
    d = 2
    ks = _rand_kraus_list(rng, d, 2)
    kr = Kraus(ks)
    cj = kr.conjugate()
    for orig, got in zip(ks, _kraus_left_ops(cj)):
        np.testing.assert_allclose(got, np.conj(orig), rtol=1e-06, atol=1e-07)
    tr = kr.transpose()
    for orig, got in zip(ks, _kraus_left_ops(tr)):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-06, atol=1e-07)
    adj = kr.adjoint()
    for orig, got in zip(ks, _kraus_left_ops(adj)):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-06, atol=1e-07)
    ct = kr.transpose().conjugate()
    for a, b in zip(_kraus_left_ops(adj), _kraus_left_ops(ct)):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_cptp_false_for_non_tp_s6_10():
    """is_cptp returns False when Kraus ops are not trace-preserving."""
    rng = np.random.default_rng(54)
    d = 2
    ks = _rand_kraus_list(rng, d, 2)
    kr = Kraus(ks)
    assert not kr.is_cptp()

def test_qsc_r2_is_cptp_false_for_right_kraus_s6_11():
    """is_cptp returns False when right Kraus list is present."""
    rng = np.random.default_rng(55)
    d = 2
    left = _rand_kraus_list(rng, d, 2)
    right = _rand_kraus_list(rng, d, 2)
    kr = Kraus((left, right))
    assert not kr.is_cptp()

def test_qsc_r2_multiply_negative_and_complex_s6_12():
    """_multiply with negative/complex scalar uses Choi path; positive uses sqrt."""
    rng = np.random.default_rng(56)
    d = 2
    u = _rand_unitary_s6(rng, d)
    kr = Kraus([u])
    scaled_pos = kr._multiply(4.0)
    for orig, got in zip([u], _kraus_left_ops(scaled_pos)):
        np.testing.assert_allclose(got, 2.0 * orig, rtol=1e-06, atol=1e-07)
    scaled_neg = kr._multiply(-1.0)
    choi_neg = Choi(kr)._multiply(-1.0)
    kr_from_choi = Kraus(choi_neg)
    for a, b in zip(_kraus_left_ops(scaled_neg), _kraus_left_ops(kr_from_choi)):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    scaled_cplx = kr._multiply(1j)
    choi_cplx = Choi(kr)._multiply(1j)
    kr_from_choi_cplx = Kraus(choi_cplx)
    for a, b in zip(_kraus_left_ops(scaled_cplx), _kraus_left_ops(kr_from_choi_cplx)):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_non_number_raises_s6_13():
    """_multiply with non-number raises QiskitError."""
    rng = np.random.default_rng(57)
    u = _rand_unitary_s6(rng, 2)
    kr = Kraus([u])
    with pytest.raises(QiskitError, match='other is not a number'):
        kr._multiply('not a number')

def test_qsc_r2_compose_dim_mismatch_raises_s6_14():
    """compose with mismatched dimensions raises QiskitError."""
    rng = np.random.default_rng(58)
    u2 = _rand_unitary_s6(rng, 2)
    u3 = _rand_unitary_s6(rng, 3)
    kr2 = Kraus([u2])
    kr3 = Kraus([u3])
    with pytest.raises(QiskitError, match="dimensions don't match"):
        kr2.compose(kr3)

def test_qsc_r2_add_sub_channels_s6_15():
    """__add__ and __sub__ produce Choi-backed Kraus channels."""
    rng = np.random.default_rng(59)
    d = 2
    u1 = _rand_unitary_s6(rng, d)
    u2 = _rand_unitary_s6(rng, d)
    kr1 = Kraus([u1])
    kr2 = Kraus([u2])
    added = kr1 + kr2
    assert isinstance(added, Kraus)
    choi_sum = Choi(kr1) + Choi(kr2)
    np.testing.assert_allclose(Choi(added).data, choi_sum.data, rtol=1e-06, atol=1e-07)
    subbed = kr1 - kr2
    choi_diff = Choi(kr1) - Choi(kr2)
    np.testing.assert_allclose(Choi(subbed).data, choi_diff.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_from_quantum_circuit_s6_16():
    """Kraus initialized from a QuantumCircuit matches Operator action."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.sx(0)
    kr = Kraus(qc)
    op = Operator(qc)
    rho = np.array([[0.6, 0.3 * np.exp(1j * np.pi / 3)], [0.3 * np.exp(-1j * np.pi / 3), 0.4]], dtype=complex)
    out_kr = kr._evolve(rho).data
    out_op = op.data @ rho @ op.data.conj().T
    np.testing.assert_allclose(out_kr, out_op, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_from_operator_s6_17():
    """Kraus initialized from an Operator matches its unitary action."""
    rng = np.random.default_rng(60)
    u = _rand_unitary_s6(rng, 2)
    kr = Kraus(Operator(u))
    rho = _rand_density_s6(rng, 2)
    out = kr._evolve(rho).data
    expected = u @ rho @ u.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_single_matrix_s6_18():
    """Kraus initialized from a single 2D matrix (L99-100)."""
    rng = np.random.default_rng(61)
    u = _rand_unitary_s6(rng, 2)
    kr = Kraus(u)
    assert len(_kraus_left_ops(kr)) == 1
    np.testing.assert_allclose(_kraus_left_ops(kr)[0], u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_invalid_input_raises_s6_19():
    """Invalid input (empty list) raises QiskitError."""
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus([])

def test_qsc_r2_evolve_statevector_s6_20():
    """_evolve on a statevector returns a DensityMatrix matching channel action."""
    rng = np.random.default_rng(62)
    d = 2
    u = _rand_unitary_s6(rng, d)
    kr = Kraus([u])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    out = kr._evolve(psi)
    expected = u @ np.outer(psi, psi.conj()) @ u.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_non_kraus_input_s6_21():
    """tensor with a non-Kraus input converts via Kraus(other)."""
    rng = np.random.default_rng(64)
    u1 = _rand_unitary_s6(rng, 2)
    u2 = _rand_unitary_s6(rng, 2)
    kr1 = Kraus([u1])
    op2 = Operator(u2)
    t = kr1.tensor(op2)
    expected = [np.kron(u1, u2)]
    for got, exp in zip(_kraus_left_ops(t), expected):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)

def test_qsc_r2_data_property_returns_list_when_no_right_s6_22():
    """data property returns a list (not tuple) when right Kraus is None."""
    rng = np.random.default_rng(65)
    u = _rand_unitary_s6(rng, 2)
    kr = Kraus([u])
    assert isinstance(kr.data, list)
    assert len(kr.data) == 1

def test_qsc_r2_data_property_returns_tuple_when_right_present_s6_23():
    """data property returns a tuple when right Kraus is present."""
    rng = np.random.default_rng(66)
    left = _rand_kraus_list(rng, 2, 2)
    right = _rand_kraus_list(rng, 2, 2)
    kr = Kraus((left, right))
    assert isinstance(kr.data, tuple)
    assert len(kr.data) == 2
