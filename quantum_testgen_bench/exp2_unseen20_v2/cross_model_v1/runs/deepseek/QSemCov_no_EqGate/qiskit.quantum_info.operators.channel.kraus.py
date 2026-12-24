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

def _choi_from_kraus(kraus_ops):
    """Explicit Choi matrix (input x output convention used by Qiskit)."""
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        vec = K.reshape(-1)
        for i in range(d):
            for j in range(d):
                e_i = np.zeros(d, dtype=complex)
                e_i[i] = 1.0
                e_j = np.zeros(d, dtype=complex)
                e_j[j] = 1.0
                choi += np.kron(np.outer(e_i, e_j.conj()), K @ np.outer(e_i, e_j.conj()) @ K.conj().T)
    return choi

def _make_cptp_kraus(d, seed, n_ops=2):
    """Build a valid CPTP Kraus channel from random isometry-like operators."""
    rng = np.random.default_rng(seed)
    U = _rand_unitary_s4(d * n_ops, seed)
    ops = []
    for k in range(n_ops):
        ops.append(U[k * d:(k + 1) * d, 0:d])
    return ops

def test_qsc_r1_transpose_right_kraus_branch_s4_1():
    """L212: Kraus.transpose must transpose the right (kraus_r) operators too."""
    d = 2
    kl = [_rand_complex_matrix(d, 11), _rand_complex_matrix(d, 12)]
    kr = [_rand_complex_matrix(d, 13), _rand_complex_matrix(d, 14)]
    assert not np.allclose(kl, kr)
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    trans = chan.transpose()
    assert trans._op_shape == chan._op_shape.transpose()
    for orig, got in zip(kl, trans._data[0]):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-12, atol=1e-12)
    assert trans._data[1] is not None
    for orig, got in zip(kr, trans._data[1]):
        np.testing.assert_allclose(got, np.transpose(orig), rtol=1e-12, atol=1e-12)
    assert not np.allclose(trans._data[0][0], kl[0])
    assert not np.allclose(trans._data[1][0], kr[0])

def test_qsc_r1_adjoint_right_kraus_branch_s4_2():
    """L222: Kraus.adjoint must conjugate-transpose the right (kraus_r) operators."""
    d = 2
    kl = [_rand_complex_matrix(d, 21), _rand_complex_matrix(d, 22)]
    kr = [_rand_complex_matrix(d, 23), _rand_complex_matrix(d, 24)]
    assert not np.allclose(kl, kr)
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    adj = chan.adjoint()
    assert adj._op_shape == chan._op_shape.transpose()
    for orig, got in zip(kl, adj._data[0]):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-12, atol=1e-12)
    assert adj._data[1] is not None
    for orig, got in zip(kr, adj._data[1]):
        np.testing.assert_allclose(got, np.conj(np.transpose(orig)), rtol=1e-12, atol=1e-12)
    assert not np.allclose(adj._data[1][0], kr[0])

def test_qsc_r1_adjoint_involution_and_conjugate_relation_s4_3():
    """Adjoint is an involution; adjoint == conjugate().transpose() on complex data."""
    d = 3
    kl = [_rand_complex_matrix(d, 31), _rand_complex_matrix(d, 32)]
    kr = [_rand_complex_matrix(d, 33), _rand_complex_matrix(d, 34)]
    chan = Kraus((kl, kr))
    adj = chan.adjoint()
    adj2 = adj.adjoint()
    for orig, got in zip(kl, adj2._data[0]):
        np.testing.assert_allclose(got, orig, rtol=1e-12, atol=1e-12)
    for orig, got in zip(kr, adj2._data[1]):
        np.testing.assert_allclose(got, orig, rtol=1e-12, atol=1e-12)
    ct = chan.conjugate().transpose()
    for a, b in zip(adj._data[0], ct._data[0]):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    for a, b in zip(adj._data[1], ct._data[1]):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

def test_qsc_r1_conjugate_complex_phase_changes_data_s4_4():
    """conjugate must actually conjugate complex entries (not identity)."""
    d = 2
    kl = [_rand_complex_matrix(d, 41)]
    kr = [_rand_complex_matrix(d, 42)]
    chan = Kraus((kl, kr))
    conj = chan.conjugate()
    np.testing.assert_allclose(conj._data[0][0], np.conj(kl[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(conj._data[1][0], np.conj(kr[0]), rtol=1e-12, atol=1e-12)
    assert not np.allclose(conj._data[0][0], kl[0])

def test_qsc_r1_init_single_matrix_and_list_s4_5():
    """Single matrix -> one Kraus op; list -> multiple ops; exact data preserved."""
    K = _rand_complex_matrix(2, 51)
    chan = Kraus(K)
    assert len(chan.data) == 1
    np.testing.assert_allclose(chan.data[0], K, rtol=1e-12, atol=1e-12)
    K2 = _rand_complex_matrix(2, 52)
    chan2 = Kraus([K, K2])
    assert len(chan2.data) == 2
    np.testing.assert_allclose(chan2.data[0], K, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(chan2.data[1], K2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_dimension_mismatch_raises_s4_6():
    """Kraus operators of differing shapes must raise QiskitError."""
    K1 = _rand_complex_matrix(2, 53)
    K2 = _rand_complex_matrix(3, 54)
    with pytest.raises(QiskitError):
        Kraus([K1, K2])

def test_qsc_r1_init_invalid_input_raises_s4_7():
    """Invalid input (empty list) must raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_qsc_r1_init_from_operator_and_circuit_s4_8():
    """Kraus from Operator and QuantumCircuit matches unitary channel action."""
    U = _rand_unitary_s4(2, 61)
    chan_op = Kraus(Operator(U))
    rho = _rand_density(2, 62)
    expected = U @ rho @ U.conj().T
    got = _channel_action_s4(chan_op.data, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.s(0)
    chan_qc = Kraus(qc)
    U_qc = Operator(qc).data
    got_qc = _channel_action_s4(chan_qc.data, rho)
    np.testing.assert_allclose(got_qc, U_qc @ rho @ U_qc.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_cptp_true_and_false_s4_9():
    """is_cptp returns True for valid CPTP and False for non-CPTP / non-TP."""
    ops = _make_cptp_kraus(2, 71, n_ops=2)
    chan = Kraus(ops)
    assert chan.is_cptp() is True
    bad = [ops[0] * 1.5, ops[1]]
    assert Kraus(bad).is_cptp() is False
    kl = [_rand_complex_matrix(2, 72)]
    kr = [_rand_complex_matrix(2, 73)]
    assert Kraus((kl, kr)).is_cptp() is False

def test_qsc_r1_evolve_statevector_and_density_s4_10():
    """_evolve applies channel to statevector and density matrix correctly."""
    ops = _make_cptp_kraus(2, 81, n_ops=2)
    chan = Kraus(ops)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    expected = _channel_action_s4(ops, rho)
    out_rho = chan._evolve(rho)
    np.testing.assert_allclose(out_rho.data, expected, rtol=1e-06, atol=1e-07)
    out_psi = chan._evolve(psi)
    np.testing.assert_allclose(out_psi.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_compose_dimension_mismatch_raises_s4_11():
    """Composing channels with mismatched dimensions raises QiskitError."""
    A = Kraus(_rand_complex_matrix(2, 111))
    B = Kraus(_rand_complex_matrix(3, 112))
    with pytest.raises(QiskitError):
        A.compose(B)

def test_qsc_r1_add_and_sub_channels_s4_12():
    """__add__ / __sub__ produce Choi-based sums; verify via Choi data."""
    ops_a = _make_cptp_kraus(2, 131, n_ops=2)
    ops_b = _make_cptp_kraus(2, 132, n_ops=2)
    A = Kraus(ops_a)
    B = Kraus(ops_b)
    added = A + B
    choi_sum = Choi(A).data + Choi(B).data
    np.testing.assert_allclose(Choi(added).data, choi_sum, rtol=1e-06, atol=1e-07)
    subbed = A - B
    choi_diff = Choi(A).data - Choi(B).data
    np.testing.assert_allclose(Choi(subbed).data, choi_diff, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiply_positive_scalar_s4_13():
    """_multiply by positive scalar scales Kraus ops by sqrt(scalar)."""
    ops = _make_cptp_kraus(2, 141, n_ops=2)
    chan = Kraus(ops)
    scaled = chan._multiply(4.0)
    for orig, got in zip(ops, scaled.data):
        np.testing.assert_allclose(got, 2.0 * orig, rtol=1e-12, atol=1e-12)

def test_qsc_r1_multiply_non_number_raises_s4_14():
    """_multiply with non-number raises QiskitError."""
    chan = Kraus(_rand_complex_matrix(2, 161))
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r1_multiply_right_kraus_branch_s4_15():
    """_multiply positive scalar must also scale right Kraus operators."""
    kl = [_rand_complex_matrix(2, 171)]
    kr = [_rand_complex_matrix(2, 172)]
    chan = Kraus((kl, kr))
    scaled = chan._multiply(9.0)
    np.testing.assert_allclose(scaled._data[0][0], 3.0 * kl[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaled._data[1][0], 3.0 * kr[0], rtol=1e-12, atol=1e-12)

def test_qsc_r1_choi_roundtrip_s4_16():
    """Kraus -> Choi -> Kraus preserves channel action."""
    ops = _make_cptp_kraus(2, 181, n_ops=2)
    chan = Kraus(ops)
    choi = Choi(chan)
    back = Kraus(choi)
    rho = _rand_density(2, 182)
    np.testing.assert_allclose(_channel_action_s4(back.data, rho), _channel_action_s4(ops, rho), rtol=1e-06, atol=1e-07)

def test_qsc_r1_superop_roundtrip_s4_17():
    """Kraus -> SuperOp -> Kraus preserves channel action."""
    ops = _make_cptp_kraus(2, 191, n_ops=2)
    chan = Kraus(ops)
    sop = SuperOp(chan)
    back = Kraus(sop)
    rho = _rand_density(2, 192)
    np.testing.assert_allclose(_channel_action_s4(back.data, rho), _channel_action_s4(ops, rho), rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_matrix_helper_s4_18():
    """_is_matrix distinguishes 2D arrays from 1D/3D."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.array([1, 2, 3])) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix([[1, 0], [0, 1]]) is True

def test_qsc_r1_data_property_returns_list_or_tuple_s4_19():
    """data property returns list when kraus_r is None, tuple otherwise."""
    K = _rand_complex_matrix(2, 201)
    chan = Kraus(K)
    assert isinstance(chan.data, list)
    kl = [_rand_complex_matrix(2, 202)]
    kr = [_rand_complex_matrix(2, 203)]
    chan2 = Kraus((kl, kr))
    assert isinstance(chan2.data, tuple)
    assert len(chan2.data) == 2

def test_qsc_r1_evolve_with_qargs_s4_20():
    """_evolve with qargs on a 2-qubit channel applies to subsystem."""
    ops0 = _make_cptp_kraus(2, 211, n_ops=2)
    I = np.eye(2, dtype=complex)
    ops2 = [np.kron(k, I) for k in ops0]
    chan = Kraus(ops2, input_dims=(2, 2), output_dims=(2, 2))
    rho = _rand_density(4, 212)
    out = chan._evolve(rho)
    expected = _channel_action_s4(ops2, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_compose_with_qargs_s4_21():
    """compose with qargs delegates to SuperOp path and matches action."""
    ops_a = _make_cptp_kraus(2, 221, n_ops=2)
    I = np.eye(2, dtype=complex)
    ops2 = [np.kron(k, I) for k in ops_a]
    A = Kraus(ops2, input_dims=(2, 2), output_dims=(2, 2))
    B = Kraus(_rand_unitary_s4(2, 222))
    comp = A.compose(B, qargs=[0])
    rho = _rand_density(4, 223)
    assert comp._op_shape.shape == (4, 4)
    out = comp._evolve(rho)
    assert out.data.shape == (4, 4)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tensor_with_non_kraus_input_s4_22():
    """tensor/expand accept raw matrices and convert to Kraus."""
    A = Kraus(_rand_complex_matrix(2, 231))
    B_mat = _rand_complex_matrix(2, 232)
    tens = A.tensor(B_mat)
    expected = np.kron(A.data[0], B_mat)
    np.testing.assert_allclose(tens.data[0], expected, rtol=1e-12, atol=1e-12)
    exp_chan = A.expand(B_mat)
    expected_exp = np.kron(B_mat, A.data[0])
    np.testing.assert_allclose(exp_chan.data[0], expected_exp, rtol=1e-12, atol=1e-12)

def test_qsc_r1_choi_consistency_with_explicit_formula_s4_23():
    """Choi(Kraus) matches explicit textbook Choi construction."""
    ops = _make_cptp_kraus(2, 261, n_ops=2)
    chan = Kraus(ops)
    choi = Choi(chan).data
    expected = _choi_from_kraus(ops)
    np.testing.assert_allclose(choi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_channel_action_relation_s4_24():
    """Adjoint channel satisfies Tr(A†(rho) sigma) = Tr(rho A(sigma)) for CPTP."""
    ops = _make_cptp_kraus(2, 271, n_ops=2)
    chan = Kraus(ops)
    adj = chan.adjoint()
    rho = _rand_density(2, 272)
    sigma = _rand_density(2, 273)
    lhs = np.trace(_channel_action_s4(adj.data, rho) @ sigma)
    rhs = np.trace(rho @ _channel_action_s4(ops, sigma))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_channel_action_relation_s4_25():
    """Conjugate channel satisfies A*(rho) = (A(rho*))*."""
    ops = _make_cptp_kraus(2, 291, n_ops=2)
    chan = Kraus(ops)
    conj = chan.conjugate()
    rho = _rand_density(2, 292)
    lhs = _channel_action_s4(conj.data, rho)
    rhs = np.conj(_channel_action_s4(ops, np.conj(rho)))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r1_three_qubit_tensor_channel_s4_26():
    """Tensor of three 2-dim channels yields 8x8 Kraus operators."""
    ops_a = _make_cptp_kraus(2, 301, n_ops=2)
    ops_b = _make_cptp_kraus(2, 302, n_ops=2)
    ops_c = _make_cptp_kraus(2, 303, n_ops=2)
    A = Kraus(ops_a)
    B = Kraus(ops_b)
    C = Kraus(ops_c)
    ABC = A.tensor(B).tensor(C)
    assert ABC.data[0].shape == (8, 8)
    assert len(ABC.data) == 8
    expected0 = np.kron(np.kron(ops_a[0], ops_b[0]), ops_c[0])
    np.testing.assert_allclose(ABC.data[0], expected0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_evolve_preserves_trace_for_cptp_s4_27():
    """CPTP channel preserves trace of density matrix."""
    ops = _make_cptp_kraus(2, 321, n_ops=2)
    chan = Kraus(ops)
    rho = _rand_density(2, 322)
    out = chan._evolve(rho)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out.data, out.data.conj().T, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(out.data)
    assert np.all(eigvals >= -1e-07)

def test_qsc_r1_compose_associativity_s4_28():
    """Channel composition is associative."""
    ops_a = _make_cptp_kraus(2, 331, n_ops=2)
    ops_b = _make_cptp_kraus(2, 332, n_ops=2)
    ops_c = _make_cptp_kraus(2, 333, n_ops=2)
    A, B, C = (Kraus(ops_a), Kraus(ops_b), Kraus(ops_c))
    left = A.compose(B).compose(C)
    right = A.compose(B.compose(C))
    rho = _rand_density(2, 334)
    np.testing.assert_allclose(_channel_action_s4(left.data, rho), _channel_action_s4(right.data, rho), rtol=1e-06, atol=1e-07)

def test_qsc_r1_identity_channel_compose_s4_29():
    """Composing with identity channel leaves action unchanged."""
    ops = _make_cptp_kraus(2, 341, n_ops=2)
    chan = Kraus(ops)
    ident = Kraus(np.eye(2, dtype=complex))
    comp = chan.compose(ident)
    rho = _rand_density(2, 342)
    np.testing.assert_allclose(_channel_action_s4(comp.data, rho), _channel_action_s4(ops, rho), rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_of_unitary_channel_s4_30():
    """Adjoint of a unitary channel equals the channel of U†."""
    U = _rand_unitary_s4(2, 351)
    chan = Kraus(Operator(U))
    adj = chan.adjoint()
    rho = _rand_density(2, 352)
    expected = U.conj().T @ rho @ U
    got = _channel_action_s4(adj.data, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpose_of_unitary_channel_s4_31():
    """Transpose of a unitary channel equals the channel of U^T."""
    U = _rand_unitary_s4(2, 361)
    chan = Kraus(Operator(U))
    trans = chan.transpose()
    rho = _rand_density(2, 362)
    expected = U.T @ rho @ U.conj()
    got = _channel_action_s4(trans.data, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_of_unitary_channel_s4_32():
    """Conjugate of a unitary channel equals the channel of U*."""
    U = _rand_unitary_s4(2, 371)
    chan = Kraus(Operator(U))
    conj = chan.conjugate()
    rho = _rand_density(2, 372)
    expected = U.conj() @ rho @ U.T
    got = _channel_action_s4(conj.data, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_three_dim_channel_operations_s4_33():
    """Operations work for d=3 (qutrit) channels."""
    ops = _make_cptp_kraus(3, 381, n_ops=2)
    chan = Kraus(ops)
    assert chan.is_cptp() is True
    rho = _rand_density(3, 382)
    out = chan._evolve(rho)
    np.testing.assert_allclose(out.data, _channel_action_s4(ops, rho), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out.data), 1.0, rtol=1e-06, atol=1e-07)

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

def _as_kraus_list(kraus_ops):
    """Normalize a Kraus container (Kraus object or list/ndarray) to a list of matrices."""
    if isinstance(kraus_ops, Kraus):
        kraus_ops = kraus_ops.data
    if isinstance(kraus_ops, np.ndarray):
        if kraus_ops.ndim == 2:
            return [kraus_ops]
        return [np.asarray(k) for k in kraus_ops]
    return [np.asarray(k) for k in kraus_ops]

def _channel_action_s5(kraus_ops, rho):
    ops = _as_kraus_list(kraus_ops)
    return sum((K @ rho @ K.conj().T for K in ops))

def _make_cptp_kraus_s5(d, seed, n_ops=2):
    """Build a valid CPTP Kraus channel from random isometry-like operators."""
    U = _rand_unitary_s5(d * n_ops, seed)
    ops = []
    for k in range(n_ops):
        ops.append(U[k * d:(k + 1) * d, 0:d])
    return ops

def test_qsc_r1_tensor_and_expand_kron_structure_s5_1():
    """tensor/expand produce Kronecker products of Kraus operators (gauge-free check)."""
    ops_a = _make_cptp_kraus_s5(2, 121, n_ops=2)
    ops_b = _make_cptp_kraus_s5(2, 122, n_ops=2)
    A = Kraus(ops_a)
    B = Kraus(ops_b)
    tens = A.tensor(B)
    exp_chan = A.expand(B)
    expected_tens_choi = Choi(Kraus([np.kron(ka, kb) for ka in ops_a for kb in ops_b])).data
    expected_exp_choi = Choi(Kraus([np.kron(kb, ka) for ka in ops_a for kb in ops_b])).data
    np.testing.assert_allclose(Choi(tens).data, expected_tens_choi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(exp_chan).data, expected_exp_choi, rtol=1e-06, atol=1e-07)
    rho_a = _rand_density_s5(2, 123)
    rho_b = _rand_density_s5(2, 124)
    rho_ab = np.kron(rho_a, rho_b)
    expected_action = np.kron(_channel_action_s5(ops_a, rho_a), _channel_action_s5(ops_b, rho_b))
    np.testing.assert_allclose(_channel_action_s5(tens, rho_ab), expected_action, rtol=1e-06, atol=1e-07)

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

def _rand_general(d, seed):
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

def test_qsc_r2_init_tuple_left_mismatched_dimensions_raises_s6_1():
    """Line 125: tuple input with mismatched left Kraus operator shapes."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([k0, k1], None))

def test_qsc_r2_init_tuple_valid_left_right_roundtrip_s6_2():
    """Valid tuple (left, right) Kraus input preserves both sides."""
    k0 = _rand_general(2, 11)
    k1 = _rand_general(2, 12)
    r0 = _rand_general(2, 13)
    r1 = _rand_general(2, 14)
    ch = Kraus(([k0, k1], [r0, r1]))
    assert isinstance(ch.data, tuple)
    left, right = ch.data
    assert len(left) == 2 and len(right) == 2
    np.testing.assert_allclose(left[0], k0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(left[1], k1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(right[0], r0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(right[1], r1, rtol=1e-06, atol=1e-07)
    assert ch.is_cptp() is False

def test_qsc_r2_init_tuple_equal_left_right_collapses_to_single_s6_3():
    """When left == right, data collapses to a single list (line 158-160)."""
    k0 = _rand_general(2, 21)
    k1 = _rand_general(2, 22)
    ch = Kraus(([k0, k1], [k0.copy(), k1.copy()]))
    assert isinstance(ch.data, list)
    assert len(ch.data) == 2

def test_qsc_r2_compose_both_right_present_s6_4():
    """Both sides have right Kraus: kab_r = ka_r @ kb_r."""
    a0 = _rand_general(2, 51)
    a1 = _rand_general(2, 52)
    b0 = _rand_general(2, 53)
    b1 = _rand_general(2, 54)
    c0 = _rand_general(2, 55)
    c1 = _rand_general(2, 56)
    d0 = _rand_general(2, 57)
    d1 = _rand_general(2, 58)
    left = Kraus(([a0, a1], [c0, c1]))
    right = Kraus(([b0, b1], [d0, d1]))
    res = left.compose(right)
    res_l, res_r = res.data
    expected_l = [b @ a for b in (b0, b1) for a in (a0, a1)]
    expected_r = [d @ c for d in (d0, d1) for c in (c0, c1)]
    for got, exp in zip(res_l, expected_l):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)
    for got, exp in zip(res_r, expected_r):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_with_operator_operand_s6_5():
    """Kraus - Operator converts Operator to Choi then subtracts."""
    u = _rand_unitary_s6(2, 82)
    ch = Kraus([u])
    op = Operator(_rand_unitary_s6(2, 83))
    res = ch - op
    assert isinstance(res, Kraus)
    expected_choi = Choi(ch).data - Choi(op).data
    np.testing.assert_allclose(Choi(res).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_self_minus_self_is_zero_choi_s6_6():
    """Kraus - Kraus with identical channel yields zero Choi."""
    u = _rand_unitary_s6(2, 84)
    ch = Kraus([u])
    res = ch - ch
    np.testing.assert_allclose(Choi(res).data, np.zeros((4, 4), dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_conjugate_transpose_identities_s6_7():
    """Adjoint/conjugate/transpose satisfy algebraic identities on Kraus data."""
    k0 = _rand_general(2, 91)
    k1 = _rand_general(2, 92)
    ch = Kraus([k0, k1])
    adj = ch.adjoint()
    conj = ch.conjugate()
    trans = ch.transpose()
    for got, exp in zip(adj.data, [k0.conj().T, k1.conj().T]):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)
    for got, exp in zip(conj.data, [k0.conj(), k1.conj()]):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)
    for got, exp in zip(trans.data, [k0.T, k1.T]):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(ch.adjoint().adjoint()).data, Choi(ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_and_expand_kron_structure_s6_8():
    """Tensor/expand produce Kronecker products of Kraus operators."""
    a0 = _rand_general(2, 101)
    a1 = _rand_general(2, 102)
    b0 = _rand_general(2, 103)
    b1 = _rand_general(2, 104)
    ca = Kraus([a0, a1])
    cb = Kraus([b0, b1])
    t = ca.tensor(cb)
    e = ca.expand(cb)
    expected_t = [np.kron(a, b) for a in (a0, a1) for b in (b0, b1)]
    expected_e = [np.kron(b, a) for b in (b0, b1) for a in (a0, a1)]
    for got, exp in zip(t.data, expected_t):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)
    for got, exp in zip(e.data, expected_e):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_positive_and_negative_scalars_s6_9():
    """_multiply with positive scalar scales Kraus by sqrt; negative uses Choi."""
    k0 = _rand_general(2, 111)
    k1 = _rand_general(2, 112)
    ch = Kraus([k0, k1])
    pos = ch._multiply(4.0)
    for got, exp in zip(pos.data, [2.0 * k0, 2.0 * k1]):
        np.testing.assert_allclose(got, exp, rtol=1e-06, atol=1e-07)
    neg = ch._multiply(-1.0)
    np.testing.assert_allclose(Choi(neg).data, -Choi(ch).data, rtol=1e-06, atol=1e-07)
    with pytest.raises(QiskitError, match='other is not a number'):
        ch._multiply('not a number')

def test_qsc_r2_evolve_statevector_matches_channel_action_s6_10():
    """_evolve on a statevector matches explicit Kraus channel action."""
    u = _rand_unitary_s6(2, 121)
    ch = Kraus([u])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    out = ch._evolve(psi)
    rho = np.outer(psi, psi.conj())
    expected = u @ rho @ u.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_cptp_true_and_false_s6_11():
    """is_cptp distinguishes CPTP from non-trace-preserving channels."""
    u = _rand_unitary_s6(2, 131)
    assert Kraus([u]).is_cptp() is True
    assert Kraus([0.5 * u]).is_cptp() is False
    k0 = _rand_general(2, 132)
    r0 = _rand_general(2, 133)
    assert Kraus(([k0], [r0])).is_cptp() is False

def test_qsc_r2_compose_dimension_mismatch_raises_s6_12():
    """Compose with mismatched dimensions raises QiskitError."""
    ch1 = Kraus([np.eye(2, dtype=complex)])
    ch2 = Kraus([np.eye(3, dtype=complex)])
    with pytest.raises(QiskitError):
        ch1.compose(ch2)
