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
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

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

def _rand_general(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _channel_action_s4(kraus_ops, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        out += k @ rho @ k.conj().T
    return out

def _choi_from_kraus(kraus_ops, d_in, d_out):
    """Explicit Choi matrix J = sum_ij |i><j| (x) E(|i><j|)."""
    J = np.zeros((d_out * d_in, d_out * d_in), dtype=complex)
    for i in range(d_in):
        for j in range(d_in):
            eij = np.zeros((d_in, d_in), dtype=complex)
            eij[i, j] = 1.0
            block = _channel_action_s4(kraus_ops, eij)
            J[i * d_out:(i + 1) * d_out, j * d_out:(j + 1) * d_out] = block
    return J

def _make_cptp_kraus(d, seed, n_ops=2):
    """Build a CPTP Kraus channel from random isometry-like operators."""
    rng = np.random.default_rng(seed)
    U = _rand_unitary_s4(d * n_ops, seed)
    ops = []
    for k in range(n_ops):
        ops.append(U[k * d:(k + 1) * d, 0:d])
    s = sum((k.conj().T @ k for k in ops))
    return ops

def test_qsc_noobs_r1_is_matrix_true_and_false_s4_1():
    U = _rand_unitary_s4(2, 7)
    assert _is_matrix(U) is True
    assert _is_matrix(np.eye(3)) is True
    assert _is_matrix(np.array([1.0, 2.0])) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix([[1, 2], [3, 4]]) is True
    assert _is_matrix([[1, 2], [3]]) is False

def test_qsc_noobs_r1_init_single_matrix_and_list_s4_2():
    U = _rand_unitary_s4(2, 11)
    k1 = Kraus(U)
    assert len(k1.data) == 1
    np.testing.assert_allclose(k1.data[0], U, rtol=1e-06, atol=1e-07)
    ops = _make_cptp_kraus(2, 13, n_ops=2)
    k2 = Kraus(ops)
    assert len(k2.data) == 2
    for got, ref in zip(k2.data, ops):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_tuple_left_right_s4_3():
    A = _rand_general(2, 17)
    B = _rand_general(2, 19)
    k = Kraus(([A], [B]))
    assert isinstance(k.data, tuple)
    np.testing.assert_allclose(k.data[0][0], A, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(k.data[1][0], B, rtol=1e-06, atol=1e-07)
    k_same = Kraus(([A], [A]))
    assert not isinstance(k_same.data, tuple)
    np.testing.assert_allclose(k_same.data[0], A, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_from_operator_and_circuit_s4_4():
    U = _rand_unitary_s4(2, 23)
    op = Operator(U)
    k = Kraus(op)
    rho = _rand_density(2, 29)
    np.testing.assert_allclose(_channel_action_s4(k.data, rho), U @ rho @ U.conj().T, rtol=1e-06, atol=1e-07)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.ry(0.37, 0)
    kc = Kraus(qc)
    Uc = Operator(qc).data
    np.testing.assert_allclose(_channel_action_s4(kc.data, rho), Uc @ rho @ Uc.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_from_choi_and_superop_s4_5():
    ops = _make_cptp_kraus(2, 31, n_ops=2)
    k_ref = Kraus(ops)
    choi = Choi(k_ref)
    k_from_choi = Kraus(choi)
    rho = _rand_density(2, 37)
    np.testing.assert_allclose(_channel_action_s4(k_from_choi.data, rho), _channel_action_s4(ops, rho), rtol=1e-06, atol=1e-07)
    so = SuperOp(k_ref)
    k_from_so = Kraus(so)
    np.testing.assert_allclose(_channel_action_s4(k_from_so.data, rho), _channel_action_s4(ops, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_is_cptp_true_and_false_s4_6():
    ops = _make_cptp_kraus(2, 41, n_ops=2)
    k = Kraus(ops)
    assert k.is_cptp() is True
    bad = [ops[0] * 1.3, ops[1]]
    kb = Kraus(bad)
    assert kb.is_cptp() is False
    A = _rand_general(2, 43)
    B = _rand_general(2, 47)
    k2 = Kraus(([A], [B]))
    assert k2.is_cptp() is False

def test_qsc_noobs_r1_compose_dim_mismatch_raises_s4_7():
    ka = Kraus(_make_cptp_kraus(2, 107, n_ops=1))
    kb = Kraus(_make_cptp_kraus(3, 109, n_ops=1))
    with pytest.raises(QiskitError):
        ka.compose(kb)

def test_qsc_noobs_r1_tensor_exact_action_s4_8():
    ops_a = _make_cptp_kraus(2, 131, n_ops=2)
    ops_b = _make_cptp_kraus(2, 137, n_ops=2)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    kt = ka.tensor(kb)
    assert len(kt.data) == len(ops_a) * len(ops_b)
    rho_a = _rand_density(2, 139)
    rho_b = _rand_density(2, 149)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(_channel_action_s4(ops_a, rho_a), _channel_action_s4(ops_b, rho_b))
    got = _channel_action_s4(kt.data, rho_ab)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_expand_exact_action_s4_9():
    ops_a = _make_cptp_kraus(2, 151, n_ops=2)
    ops_b = _make_cptp_kraus(2, 157, n_ops=2)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    ke = ka.expand(kb)
    rho_a = _rand_density(2, 163)
    rho_b = _rand_density(2, 167)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(_channel_action_s4(ops_b, rho_a), _channel_action_s4(ops_a, rho_b))
    got = _channel_action_s4(ke.data, rho_ab)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_with_operator_input_s4_10():
    ops = _make_cptp_kraus(2, 173, n_ops=2)
    ka = Kraus(ops)
    U = _rand_unitary_s4(2, 179)
    kt = ka.tensor(U)
    assert len(kt.data) == len(ops)
    rho_a = _rand_density(2, 181)
    rho_b = _rand_density(2, 191)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(_channel_action_s4(ops, rho_a), U @ rho_b @ U.conj().T)
    got = _channel_action_s4(kt.data, rho_ab)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_and_sub_choi_semantics_s4_11():
    ops_a = _make_cptp_kraus(2, 193, n_ops=2)
    ops_b = _make_cptp_kraus(2, 197, n_ops=2)
    ka = Kraus(ops_a)
    kb = Kraus(ops_b)
    ksum = ka + kb
    choi_sum = Choi(ka) + Choi(kb)
    np.testing.assert_allclose(Choi(ksum).data, choi_sum.data, rtol=1e-06, atol=1e-07)
    kdiff = ka - kb
    choi_diff = Choi(ka) - Choi(kb)
    np.testing.assert_allclose(Choi(kdiff).data, choi_diff.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_negative_and_complex_s4_12():
    ops = _make_cptp_kraus(2, 227, n_ops=2)
    k = Kraus(ops)
    km_neg = k._multiply(-1.0)
    np.testing.assert_allclose(Choi(km_neg).data, -Choi(k).data, rtol=1e-06, atol=1e-07)
    km_cplx = k._multiply(1j)
    np.testing.assert_allclose(Choi(km_cplx).data, 1j * Choi(k).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_invalid_raises_s4_13():
    k = Kraus(_make_cptp_kraus(2, 229, n_ops=1))
    with pytest.raises(QiskitError):
        k._multiply('not a number')

def test_qsc_noobs_r1_evolve_statevector_s4_14():
    ops = _make_cptp_kraus(2, 241, n_ops=2)
    k = Kraus(ops)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = k._evolve(psi)
    rho = np.outer(psi, psi.conj())
    expected = _channel_action_s4(ops, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_density_matrix_s4_15():
    ops = _make_cptp_kraus(2, 251, n_ops=2)
    k = Kraus(ops)
    rho = _rand_density(2, 257)
    out = k._evolve(rho)
    expected = _channel_action_s4(ops, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_preserves_trace_s4_16():
    ops = _make_cptp_kraus(2, 263, n_ops=2)
    k = Kraus(ops)
    rho = _rand_density(2, 269)
    out = k._evolve(rho)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_choi_roundtrip_s4_17():
    ops = _make_cptp_kraus(2, 271, n_ops=2)
    k = Kraus(ops)
    choi = Choi(k)
    k2 = Kraus(choi)
    rho = _rand_density(2, 277)
    np.testing.assert_allclose(_channel_action_s4(k2.data, rho), _channel_action_s4(ops, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_choi_matches_explicit_formula_s4_18():
    ops = _make_cptp_kraus(2, 281, n_ops=2)
    k = Kraus(ops)
    choi = Choi(k)
    expected = _choi_from_kraus(ops, 2, 2)
    np.testing.assert_allclose(choi.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_qubit_asymmetric_channel_s4_19():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    qc.ry(0.73, 0)
    k = Kraus(qc)
    U = Operator(qc).data
    rho = _rand_density(4, 293)
    out = k._evolve(rho)
    np.testing.assert_allclose(out.data, U @ rho @ U.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import copy
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel
from qiskit.quantum_info.operators import Operator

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
    out = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        out += k @ rho @ k.conj().T
    return out

def _make_cptp_kraus_s5(d, seed, n_ops=2):
    """Build a CPTP Kraus channel from random isometry-like operators."""
    U = _rand_unitary_s5(d * n_ops, seed)
    ops = []
    for k in range(n_ops):
        ops.append(U[k * d:(k + 1) * d, 0:d])
    return ops

def test_qsc_noobs_r1_init_invalid_inputs_s5_1():
    with pytest.raises(QiskitError):
        Kraus([])
    with pytest.raises(QiskitError):
        Kraus(())
    with pytest.raises(QiskitError):
        Kraus('not a channel')
    with pytest.raises(QiskitError):
        Kraus([np.eye(2), np.eye(3)])
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([np.eye(2), np.eye(3)], None))
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([np.eye(2)], [np.eye(3)]))

def test_qsc_noobs_r1_add_with_operator_input_s5_2():
    ops = _make_cptp_kraus_s5(2, 199, n_ops=2)
    ka = Kraus(ops)
    U = _rand_unitary_s5(2, 211)
    with pytest.raises(QiskitError):
        ka + U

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

def _rand_kraus_ops(d, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(n)]

def _channel_action_s6(kraus_obj, rho):
    data = kraus_obj.data
    if isinstance(data, tuple):
        left, right = data
        ks = left
    else:
        ks = data
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out += k @ rho @ k.conj().T
    return out

def _choi_from_kraus_ops(ops):
    d = ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for k in ops:
        vec = k.reshape(-1, order='F')
        choi += np.outer(vec, vec.conj())
    return choi

def test_qsc_noobs_r2_init_tuple_valid_left_right_roundtrip_s6_1():
    u = _rand_unitary_s6(2, 7)
    left = [u]
    right = [u]
    k = Kraus((left, right))
    assert not isinstance(k.data, tuple)
    np.testing.assert_allclose(k.data[0], u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_tuple_distinct_left_right_preserved_s6_2():
    u = _rand_unitary_s6(2, 11)
    v = _rand_unitary_s6(2, 13)
    k = Kraus(([u], [v]))
    assert isinstance(k.data, tuple)
    left, right = k.data
    np.testing.assert_allclose(left[0], u, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(right[0], v, rtol=1e-06, atol=1e-07)
    assert k.is_cptp() is False

def test_qsc_noobs_r2_compose_dim_mismatch_raises_s6_3():
    a = Kraus([np.eye(2, dtype=complex)])
    b = Kraus([np.eye(3, dtype=complex)])
    with pytest.raises(QiskitError):
        a.compose(b)

def test_qsc_noobs_r2_is_cptp_true_for_unitary_kraus_s6_4():
    u = _rand_unitary_s6(2, 139)
    k = Kraus([u])
    assert k.is_cptp() is True

def test_qsc_noobs_r2_is_cptp_false_for_non_tp_kraus_s6_5():
    u = _rand_unitary_s6(2, 149)
    k = Kraus([0.5 * u])
    assert k.is_cptp() is False

def test_qsc_noobs_r2_evolve_matches_explicit_kraus_action_s6_6():
    ops = _rand_kraus_ops(2, 2, 151)
    k = Kraus(ops)
    rho = _rand_density_s6(2, 157)
    out = k._evolve(rho)
    expected = _channel_action_s6(k, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_non_number_raises_s6_7():
    k = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError, match='other is not a number'):
        k._multiply('not a number')

def test_qsc_noobs_r2_add_two_kraus_channels_action_s6_8():
    ops_a = _rand_kraus_ops(2, 2, 191)
    ops_b = _rand_kraus_ops(2, 2, 193)
    a = Kraus(ops_a)
    b = Kraus(ops_b)
    res = a._add(b)
    assert isinstance(res, Kraus)
    rho = _rand_density_s6(2, 197)
    expected = _channel_action_s6(a, rho) + _channel_action_s6(b, rho)
    got = _channel_action_s6(res, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_add_dim_mismatch_raises_s6_9():
    a = Kraus([np.eye(2, dtype=complex)])
    b = Kraus([np.eye(3, dtype=complex)])
    with pytest.raises(QiskitError):
        a._add(b)

def test_qsc_noobs_r2_choi_roundtrip_preserves_channel_action_s6_10():
    ops = _rand_kraus_ops(2, 2, 229)
    k = Kraus(ops)
    choi = Choi(k)
    k2 = Kraus(choi)
    rho = _rand_density_s6(2, 233)
    np.testing.assert_allclose(_channel_action_s6(k2, rho), _channel_action_s6(k, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_superop_roundtrip_preserves_channel_action_s6_11():
    ops = _rand_kraus_ops(2, 2, 239)
    k = Kraus(ops)
    so = SuperOp(k)
    k2 = Kraus(so)
    rho = _rand_density_s6(2, 241)
    np.testing.assert_allclose(_channel_action_s6(k2, rho), _channel_action_s6(k, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_choi_data_matches_explicit_kraus_choi_s6_12():
    ops = _rand_kraus_ops(2, 2, 251)
    k = Kraus(ops)
    choi = Choi(k)
    expected = _choi_from_kraus_ops(ops)
    np.testing.assert_allclose(choi.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_single_matrix_ndarray_s6_13():
    u = _rand_unitary_s6(2, 257)
    k = Kraus(u)
    assert not isinstance(k.data, tuple)
    assert len(k.data) == 1
    np.testing.assert_allclose(k.data[0], u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_list_of_matrices_s6_14():
    ops = _rand_kraus_ops(2, 3, 263)
    k = Kraus(ops)
    assert len(k.data) == 3
    for got, exp in zip(k.data, ops):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_list_dim_mismatch_raises_s6_15():
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([np.eye(2, dtype=complex), np.eye(3, dtype=complex)])

def test_qsc_noobs_r2_init_from_quantum_circuit_s6_16():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    k = Kraus(qc)
    assert isinstance(k, Kraus)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    u = Operator(qc).data
    expected = u @ rho @ u.conj().T
    got = _channel_action_s6(k, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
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

def _rand_unitary_s7(d, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s7(d, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rand_kraus_ops_s7(d, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(n)]

def _channel_action_s7(kraus_obj, rho):
    data = kraus_obj.data
    if isinstance(data, tuple):
        left, right = data
        ks = left
    else:
        ks = data
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out += k @ rho @ k.conj().T
    return out

def _choi_from_kraus_ops_s7(ops):
    d = ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for k in ops:
        vec = k.reshape(-1, order='F')
        choi += np.outer(vec, vec.conj())
    return choi

def test_qsc_noobs_r2_init_tuple_right_dim_mismatch_raises_s7_1():
    left = [np.eye(2, dtype=complex)]
    right = [np.eye(3, dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((left, right))

def test_qsc_noobs_r2_init_tuple_right_dim_mismatch_second_op_raises_s7_2():
    left = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)]
    right = [np.eye(2, dtype=complex), np.eye(3, dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((left, right))
