"""Tests for qiskit.quantum_info.operators.channel.kraus."""
import numpy as np
import pytest

from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator
from qiskit.quantum_info.states import DensityMatrix
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import XGate
from qiskit.exceptions import QiskitError

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def test_init_single_matrix():
    kra = Kraus(X)
    assert isinstance(kra.data, list)
    assert len(kra.data) == 1
    assert np.allclose(kra.data[0], X)


def test_init_list_of_kraus():
    kra = Kraus([X, Z])
    assert len(kra.data) == 2
    assert np.allclose(kra.data[0], X)
    assert np.allclose(kra.data[1], Z)


def test_init_tuple_left_none():
    kra = Kraus(([X], None))
    assert isinstance(kra.data, list)
    assert np.allclose(kra.data[0], X)


def test_init_general_pair():
    kra = Kraus(([X], [Z]))
    assert isinstance(kra.data, tuple)
    assert np.allclose(kra.data[0][0], X)
    assert np.allclose(kra.data[1][0], Z)


def test_init_matching_pair_is_single():
    # If left == right it should be stored as single Kraus
    kra = Kraus(([X], [X]))
    assert isinstance(kra.data, list)


def test_init_empty_list_raises():
    with pytest.raises(QiskitError):
        Kraus([])


def test_init_invalid_type_raises():
    with pytest.raises(QiskitError):
        Kraus(1.5)


def test_init_different_dims_raises():
    with pytest.raises(QiskitError):
        Kraus([np.eye(2), np.eye(3)])


def test_init_dims():
    kra = Kraus(X, input_dims=2, output_dims=2)
    assert kra.input_dims() == (2,)
    assert kra.output_dims() == (2,)


def test_init_from_operator():
    kra = Kraus(Operator(X))
    assert np.allclose(kra.data[0], X)


def test_init_from_quantumcircuit():
    qc = QuantumCircuit(1)
    qc.append(XGate(), [0])
    kra = Kraus(qc)
    # Compare as maps rather than raw Kraus lists (phase may differ)
    assert np.allclose(SuperOp(kra).data, SuperOp(Kraus(X)).data)


def test_is_cptp_unitary():
    assert Kraus(X).is_cptp()


def test_is_cptp_non_tp():
    # amplitude damping should be CPTP
    gamma = 0.3
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    assert Kraus([k0, k1]).is_cptp()


def test_is_cptp_general_false():
    kra = Kraus(([X], [Z]))
    assert not kra.is_cptp()


def test_conjugate():
    kra = Kraus(X)
    c = kra.conjugate()
    assert np.allclose(c.data[0], np.conj(X))


def test_transpose():
    kra = Kraus(X)
    t = kra.transpose()
    assert np.allclose(t.data[0], X.T)


def test_adjoint():
    kra = Kraus(X)
    a = kra.adjoint()
    assert np.allclose(a.data[0], np.conj(X).T)


def test_conjugate_general():
    kra = Kraus(([X], [Z]))
    c = kra.conjugate()
    assert np.allclose(c.data[0][0], np.conj(X))
    assert np.allclose(c.data[1][0], np.conj(Z))


def test_compose():
    a = Kraus(X)
    b = Kraus(Z)
    c = a.compose(b)
    expected = np.dot(Z, X)  # default front=False
    assert np.allclose(c.data[0], expected)


def test_compose_front():
    a = Kraus(X)
    b = Kraus(Z)
    c = a.compose(b, front=True)
    expected = np.dot(X, Z)
    assert np.allclose(c.data[0], expected)


def test_compose_qargs():
    a = Kraus(X)
    b = Kraus(X)
    c = a.compose(b, qargs=[0])
    assert c.num_qubits == 1


def test_tensor():
    a = Kraus(X)
    b = Kraus(Z)
    t = a.tensor(b)
    assert np.allclose(t.data[0], np.kron(X, Z))


def test_expand():
    a = Kraus(X)
    b = Kraus(Z)
    e = a.expand(b)
    assert np.allclose(e.data[0], np.kron(Z, X))


def test_add():
    a = Kraus(X)
    b = Kraus(Z)
    c = a + b
    expected = Kraus(Choi(a) + Choi(b))
    assert np.allclose(SuperOp(c).data, SuperOp(expected).data)


def test_sub():
    a = Kraus(X)
    b = Kraus(Z)
    c = a - b
    expected = Kraus(Choi(a) - Choi(b))
    assert np.allclose(SuperOp(c).data, SuperOp(expected).data)


def test_multiply_real():
    k = 0.25
    kra = Kraus(X)
    m = kra * k
    assert np.allclose(m.data[0], np.sqrt(k) * X)


def test_multiply_negative():
    k = -1
    kra = Kraus(X)
    m = kra * k
    expected = Kraus(Choi(Kraus(X))._multiply(k))
    assert np.allclose(np.array(m._data[0]), np.array(expected._data[0]))


def test_multiply_complex():
    k = 1j
    kra = Kraus(X)
    m = kra * k
    assert isinstance(m, Kraus)


def test_multiply_non_number_raises():
    kra = Kraus(X)
    with pytest.raises(QiskitError):
        kra._multiply("a")


def test_is_matrix():
    assert _is_matrix(np.eye(2))
    assert _is_matrix([[1, 0], [0, 1]])
    # A tuple of a single 2x2 matrix is 3-d after conversion
    assert not _is_matrix((X,))
    # A 4x4 array is still a 2-d matrix
    assert _is_matrix(np.eye(4))
    # A 3-d array is not a matrix
    assert not _is_matrix(np.zeros((2, 2, 2)))


def test_evolve():
    kra = Kraus(X)
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = kra._evolve(dm)
    assert np.allclose(out.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_transpose_general_pair():
    kra = Kraus(([X], [Z]))
    t = kra.transpose()
    assert np.allclose(t.data[0][0], X.T)
    assert np.allclose(t.data[1][0], Z.T)


def test_adjoint_general_pair():
    kra = Kraus(([X], [Z]))
    a = kra.adjoint()
    assert np.allclose(a.data[0][0], np.conj(X).T)
    assert np.allclose(a.data[1][0], np.conj(Z).T)


def test_compose_general_pairs():
    a = Kraus(([X], [Z]))
    b = Kraus(([Y], [H]))
    c = a.compose(b)
    assert isinstance(c.data, tuple)


def test_tensor_general_pair():
    a = Kraus(([X], [Z]))
    b = Kraus(([Y], [H]))
    t = a.tensor(b)
    assert np.allclose(t.data[0][0], np.kron(X, Y))
    assert np.allclose(t.data[1][0], np.kron(Z, H))


def test_tensor_general_and_single():
    a = Kraus(([X], [Z]))
    b = Kraus(Y)
    t = a.tensor(b)
    assert np.allclose(t.data[1][0], np.kron(Z, Y))


def test_compose_with_operator_conversion():
    a = Kraus(X)
    c = a.compose(Operator(Z))
    assert np.allclose(c.data[0], np.dot(Z, X))


def test_add_with_operator_not_channel():
    a = Kraus(X)
    c = a + Operator(Z)
    assert isinstance(c, Kraus)
    expected = Kraus(Choi(a)._add(Choi(Operator(Z))))
    assert np.allclose(SuperOp(c).data, SuperOp(expected).data)


def test_sub_with_operator_not_channel():
    a = Kraus(X)
    c = a - Operator(Z)
    assert isinstance(c, Kraus)
    expected = Kraus(Choi(a)._add(Choi(Operator(Z))._multiply(-1)))
    assert np.allclose(SuperOp(c).data, SuperOp(expected).data)


def test_add_incompatible_raises():
    a = Kraus(X)
    with pytest.raises(QiskitError):
        a + np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=complex)


def test_is_cptp_atol_rtol():
    kra = Kraus(X)
    assert kra.is_cptp(atol=1e-8, rtol=1e-8)


# ---------------------------------------------------------------------------
# Additional refinement: edge cases and behavioral invariants
# ---------------------------------------------------------------------------

def test_init_non_qubit_dims():
    k = Kraus(np.eye(3))
    assert k.input_dims() == (3,)
    assert k.output_dims() == (3,)


def test_init_from_kraus_copy():
    original = Kraus(X)
    copy_channel = Kraus(original)
    assert np.allclose(copy_channel.data[0], X)
    assert copy_channel.is_cptp()


def test_init_dims_as_tuple():
    kra = Kraus(X, input_dims=(2,), output_dims=(2,))
    assert kra.input_dims() == (2,)
    assert kra.output_dims() == (2,)


def test_init_general_pair_right_diff_shape_raises():
    with pytest.raises(QiskitError):
        Kraus(([np.eye(2)], [np.eye(3)]))


def test_init_tuple_first_empty_raises():
    with pytest.raises(QiskitError):
        Kraus(([], None))


def test_init_3d_array_raises():
    with pytest.raises(QiskitError):
        Kraus(np.zeros((2, 2, 2)))


def test_data_attribute_returns_matrices():
    kra = Kraus([X, Z])
    assert all(isinstance(op, np.ndarray) for op in kra.data)


def test_is_cptp_false_transpose_map():
    # The transpose map on a qubit is positive but not CP.
    tmap = Kraus([X, Y, Z])  # not trace preserving
    assert not tmap.is_cptp()


def test_is_cptp_close_to_identity():
    # Slight perturbation within tolerance still CPTP
    eps = 1e-12
    k0 = np.eye(2) * (1 + eps)
    assert Kraus([k0]).is_cptp()


def test_is_cptp_out_of_tolerance():
    k0 = np.eye(2) * 1.1
    assert not Kraus([k0]).is_cptp()


def test_adjoint_involution():
    kra = Kraus(X)
    assert np.allclose(kra.adjoint().adjoint().data[0], X)


def test_conjugate_involution():
    kra = Kraus(X)
    assert np.allclose(kra.conjugate().conjugate().data[0], X)


def test_transpose_involution():
    kra = Kraus(X)
    assert np.allclose(kra.transpose().transpose().data[0], X)


def test_transpose_swaps_dims():
    kra = Kraus(X)
    t = kra.transpose()
    assert t.input_dims() == kra.output_dims()
    assert t.output_dims() == kra.input_dims()


def test_adjoint_swaps_dims():
    kra = Kraus(X)
    a = kra.adjoint()
    assert a.input_dims() == kra.output_dims()
    assert a.output_dims() == kra.input_dims()


def test_conjugate_preserves_dims():
    kra = Kraus(X)
    c = kra.conjugate()
    assert c.input_dims() == kra.input_dims()
    assert c.output_dims() == kra.output_dims()


def test_compose_identity():
    iden = Kraus(np.eye(2))
    a = Kraus(X)
    assert np.allclose(a.compose(iden).data[0], X)
    assert np.allclose(iden.compose(a).data[0], X)


def test_compose_non_kraus_input_converted():
    a = Kraus(X)
    c = a.compose(SuperOp(Z))
    assert isinstance(c, Kraus)
    assert np.allclose(SuperOp(c).data, SuperOp(a).compose(SuperOp(Z)).data)


def test_compose_general_matches_superop():
    a = Kraus(([X], [Z]))
    b = Kraus(([Z], [X]))
    c = a.compose(b)
    assert np.allclose(SuperOp(c).data, SuperOp(a).compose(SuperOp(b)).data)


def test_tensor_matches_superop():
    a = Kraus([X, Z])
    b = Kraus([Y, H])
    t = a.tensor(b)
    assert np.allclose(SuperOp(t).data, SuperOp(a).tensor(SuperOp(b)).data)


def test_expand_matches_superop():
    a = Kraus(X)
    b = Kraus(Z)
    e = a.expand(b)
    assert np.allclose(SuperOp(e).data, SuperOp(b).tensor(SuperOp(a)).data)


def test_tensor_operator_input():
    a = Kraus(X)
    t = a.tensor(Operator(Z))
    assert isinstance(t, Kraus)


def test_expand_operator_input():
    a = Kraus(X)
    e = a.expand(Operator(Z))
    assert isinstance(e, Kraus)


def test_tensor_general_general_matches_superop():
    a = Kraus(([X], [Z]))
    b = Kraus(([Z], [X]))
    t = a.tensor(b)
    assert np.allclose(SuperOp(t).data, SuperOp(a).tensor(SuperOp(b)).data)


def test_multiply_one_is_identity():
    kra = Kraus(X)
    m = kra * 1.0
    assert np.allclose(m.data[0], X)


def test_multiply_zero():
    kra = Kraus(X)
    m = kra * 0.0
    assert np.allclose(m.data[0], np.zeros((2, 2), dtype=complex))


def test_multiply_zero_complex():
    kra = Kraus(X)
    m = kra * (0j)
    assert isinstance(m, Kraus)


def test_multiply_int_type():
    kra = Kraus(X)
    m = kra * 4
    assert np.allclose(m.data[0], 2 * X)


def test_multiply_general_pair_real():
    kra = Kraus(([X], [Z]))
    m = kra * 0.25
    assert np.allclose(m.data[0][0], 0.5 * X)
    assert np.allclose(m.data[1][0], 0.5 * Z)


def test_multiply_general_pair_negative():
    kra = Kraus(([X], [Z]))
    m = kra * (-1)
    assert isinstance(m, Kraus)


def test_multiply_rsub():
    # __rsub__ uses the shift to superoperator
    kra = Kraus(X)
    r = -kra
    exp = Kraus(Choi(kra)._multiply(-1))
    assert np.allclose(np.array(r._data[0]), np.array(exp._data[0]))


def test_add_general_prefers_choi():
    a = Kraus(([X], [Z]))
    b = Kraus(X)
    c = a + b
    assert isinstance(c, Kraus)


def test_add_quantum_channel_direct():
    a = Kraus(X)
    c = a + SuperOp(Z)
    assert isinstance(c, Kraus)


def test_add_qargs_from_other():
    a = Kraus(X)
    b = Kraus(X)
    b.qargs = [0]
    c = a + b
    assert isinstance(c, Kraus)


def test_sub_quantum_channel_direct():
    a = Kraus(X)
    c = a - SuperOp(Z)
    assert isinstance(c, Kraus)


def test_evolve_matches_superop_evolve():
    kra = Kraus([X, Z])
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.allclose(kra._evolve(dm).data, SuperOp(kra)._evolve(dm).data)


def test_is_matrix_list_of_matrix():
    # A list of a single 2x2 -> ndim 3
    assert not _is_matrix([X])


def test_is_matrix_1d():
    assert not _is_matrix(np.array([1, 2, 3]))


def test_is_matrix_0d():
    assert not _is_matrix(np.array(1.0))


def test_data_is_same_object_reference():
    kra = Kraus(X)
    d1 = kra.data
    d2 = kra.data
    assert d1 is d2


def test_input_output_dims_non_default():
    kra = Kraus(np.eye(4), input_dims=(2, 2), output_dims=(2, 2))
    assert kra.input_dims() == (2, 2)
    assert kra.output_dims() == (2, 2)


def test_num_qubits():
    kra = Kraus(np.eye(4))
    assert kra.num_qubits == 2


def test_dim_and_shape():
    kra = Kraus(np.eye(2))
    assert kra.dim == (2, 2)


def test_std_kraus_general_equivalence():
    # A CPTP channel converted through Choi and back should match
    kra = Kraus(X)
    assert np.allclose(SuperOp(Kraus(Choi(kra))).data, SuperOp(kra).data)


def test_compose_identity_front():
    iden = Kraus(np.eye(2))
    a = Kraus(X)
    assert np.allclose(a.compose(iden, front=True).data[0], X)
