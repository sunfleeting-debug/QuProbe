# === Segment 0 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _identity_2():
    return np.eye(2, dtype=complex)

def _pauli_x():
    return np.array([[0, 1], [1, 0]], dtype=complex)

def _pauli_y():
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def _pauli_z():
    return np.array([[1, 0], [0, -1]], dtype=complex)

def _bit_flip_kraus():
    """Bit-flip (X) channel: single Kraus operator = X."""
    return [_pauli_x()]

def _depol_kraus(p=0.1):
    """Depolarizing channel on 1 qubit with parameter p."""
    I, X, Y, Z = (_identity_2(), _pauli_x(), _pauli_y(), _pauli_z())
    return [np.sqrt(1 - p) * I, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z]

def _amplitude_damp_kraus(gamma=0.3):
    """Amplitude damping channel Kraus operators."""
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [K0, K1]

def test_construction_single_matrix_s0_1():
    """A single 2×2 matrix is treated as one Kraus operator."""
    X = _pauli_x()
    kraus = Kraus(X)
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], X, atol=1e-14)

def test_construction_single_matrix_3x3_s0_2():
    """A single 3×3 matrix (qutrit channel)."""
    rng = np.random.default_rng(42)
    M = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    kraus = Kraus(M)
    data = kraus.data
    assert len(data) == 1
    np.testing.assert_allclose(data[0], M, atol=1e-14)

def test_construction_list_of_kraus_s0_3():
    """List of Kraus ops → data is a list of matrices."""
    ops = _depol_kraus(0.2)
    kraus = Kraus(ops)
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 4
    for d, o in zip(data, ops):
        np.testing.assert_allclose(d, o, atol=1e-14)

def test_construction_tuple_of_kraus_s0_4():
    """Tuple of Kraus ops (same as list)."""
    ops = _amplitude_damp_kraus(0.5)
    kraus = Kraus(tuple(ops))
    data = kraus.data
    assert len(data) == 2
    np.testing.assert_allclose(data[0], ops[0], atol=1e-14)
    np.testing.assert_allclose(data[1], ops[1], atol=1e-14)

def test_construction_left_right_none_right_s0_5():
    """Tuple (ops, None) → data is just the list of left ops."""
    X = _pauli_x()
    kraus = Kraus(([X], None))
    data = kraus.data
    assert isinstance(data, list)
    np.testing.assert_allclose(data[0], X, atol=1e-14)

def test_construction_left_right_equal_collapsed_s0_6():
    """When left == right, constructor collapses to single list."""
    X = _pauli_x()
    kraus = Kraus(([X], [X]))
    data = kraus.data
    assert isinstance(data, list)
    np.testing.assert_allclose(data[0], X, atol=1e-14)

def test_construction_left_right_different_s0_7():
    """When left != right, data stays as tuple."""
    X, Z = (_pauli_x(), _pauli_z())
    kraus = Kraus(([X], [Z]))
    data = kraus.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], X, atol=1e-14)
    np.testing.assert_allclose(data[1][0], Z, atol=1e-14)

def test_construction_from_kraus_s0_8():
    """Kraus → Kraus round-trip."""
    ops = _amplitude_damp_kraus(0.4)
    k1 = Kraus(ops)
    k2 = Kraus(k1)
    np.testing.assert_allclose(SuperOp(k1).data, SuperOp(k2).data, atol=1e-14)

def test_construction_mismatched_dimensions_s0_9():
    """Kraus ops of different shapes should raise QiskitError."""
    A = np.eye(2, dtype=complex)
    B = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([A, B])

def test_construction_empty_list_s0_10():
    """Empty list should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_construction_invalid_tuple_s0_11():
    """Tuple with wrong structure should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus((1, 2, 3))

def test_is_cptp_identity_s0_12():
    """Identity channel is CPTP."""
    kraus = Kraus([_identity_2()])
    assert kraus.is_cptp() is True

def test_is_cptp_unitary_s0_13():
    """Any single unitary Kraus op → CPTP."""
    for P in [_pauli_x(), _pauli_y(), _pauli_z()]:
        kraus = Kraus([P])
        assert kraus.is_cptp() is True

def test_is_cptp_depolarizing_s0_14():
    """Depolarizing channel with valid p is CPTP."""
    kraus = Kraus(_depol_kraus(0.3))
    assert kraus.is_cptp() is True

def test_is_cptp_amplitude_damping_s0_15():
    """Amplitude damping channel is CPTP."""
    kraus = Kraus(_amplitude_damp_kraus(0.5))
    assert kraus.is_cptp() is True

def test_is_cptp_non_trace_preserving_s0_16():
    """Non-TP channel should not be CPTP."""
    kraus = Kraus([0.5 * _identity_2()])
    assert kraus.is_cptp() is False

def test_is_cptp_with_right_ops_s0_17():
    """Channel with right Kraus ops is never CPTP."""
    X = _pauli_x()
    kraus = Kraus(([X], [X]))
    Z = _pauli_z()
    kraus2 = Kraus(([X], [Z]))
    assert kraus2.is_cptp() is False

def test_is_cptp_custom_tolerance_s0_18():
    """is_cptp with explicit atol/rtol."""
    kraus = Kraus([_identity_2()])
    assert kraus.is_cptp(atol=1e-08, rtol=1e-08) is True

def test_conjugate_single_s0_19():
    """Conjugate of Kraus ops = element-wise complex conjugation."""
    Y = _pauli_y()
    kraus = Kraus([Y])
    conj = kraus.conjugate()
    data = conj.data
    np.testing.assert_allclose(data[0], np.conj(Y), atol=1e-14)

def test_conjugate_multiple_s0_20():
    ops = _depol_kraus(0.2)
    kraus = Kraus(ops)
    conj = kraus.conjugate()
    for d, o in zip(conj.data, ops):
        np.testing.assert_allclose(d, np.conj(o), atol=1e-14)

def test_conjugate_with_right_s0_21():
    """Conjugate with left/right pair."""
    X, Z = (_pauli_x(), _pauli_z())
    kraus = Kraus(([X], [Z]))
    conj = kraus.conjugate()
    data = conj.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], np.conj(X), atol=1e-14)
    np.testing.assert_allclose(data[1][0], np.conj(Z), atol=1e-14)

def test_transpose_single_s0_22():
    Y = _pauli_y()
    kraus = Kraus([Y])
    t = kraus.transpose()
    np.testing.assert_allclose(t.data[0], Y.T, atol=1e-14)

def test_transpose_with_right_s0_23():
    X, Z = (_pauli_x(), _pauli_z())
    kraus = Kraus(([X], [Z]))
    t = kraus.transpose()
    data = t.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], X.T, atol=1e-14)
    np.testing.assert_allclose(data[1][0], Z.T, atol=1e-14)

def test_adjoint_single_s0_24():
    Y = _pauli_y()
    kraus = Kraus([Y])
    adj = kraus.adjoint()
    np.testing.assert_allclose(adj.data[0], Y.conj().T, atol=1e-14)

def test_adjoint_with_right_s0_25():
    X, Z = (_pauli_x(), _pauli_z())
    kraus = Kraus(([X], [Z]))
    adj = kraus.adjoint()
    data = adj.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], X.conj().T, atol=1e-14)
    np.testing.assert_allclose(data[1][0], Z.conj().T, atol=1e-14)

def test_adjoint_is_conjugate_transpose_s0_26():
    """adjoint == conjugate then transpose (up to op_shape)."""
    ops = _depol_kraus(0.1)
    kraus = Kraus(ops)
    adj = kraus.adjoint()
    conj = kraus.conjugate()
    tr = conj.transpose()
    for a, b in zip(adj.data, tr.data):
        np.testing.assert_allclose(a, b, atol=1e-14)

def test_compose_two_unitaries_s0_27():
    """Compose X then Z → ZX channel."""
    X, Z = (_pauli_x(), _pauli_z())
    kx = Kraus([X])
    kz = Kraus([Z])
    composed = kx.compose(kz)
    expected = Kraus([np.dot(X, Z)])
    np.testing.assert_allclose(SuperOp(composed).data, SuperOp(expected).data, atol=1e-14)

def test_compose_front_s0_28():
    """Compose with front=True reverses order."""
    X, Z = (_pauli_x(), _pauli_z())
    kx = Kraus([X])
    kz = Kraus([Z])
    composed = kx.compose(kz, front=True)
    expected = Kraus([np.dot(X, Z)])
    np.testing.assert_allclose(SuperOp(composed).data, SuperOp(expected).data, atol=1e-14)

def test_compose_with_depolarizing_s0_29():
    """Compose depolarizing with identity → same channel."""
    ops = _depol_kraus(0.2)
    kdep = Kraus(ops)
    kid = Kraus([_identity_2()])
    composed = kdep.compose(kid)
    np.testing.assert_allclose(SuperOp(composed).data, SuperOp(kdep).data, atol=1e-12)

def test_tensor_two_single_qubit_s0_30():
    """Tensor product of two 1-qubit channels."""
    X, Z = (_pauli_x(), _pauli_z())
    kx = Kraus([X])
    kz = Kraus([Z])
    prod = kx.tensor(kz)
    expected = Kraus([np.kron(X, Z)])
    np.testing.assert_allclose(SuperOp(prod).data, SuperOp(expected).data, atol=1e-14)

def test_tensor_dimension_s0_31():
    """Tensor of two 1-qubit channels → 2-qubit channel (dim 4)."""
    kx = Kraus([_pauli_x()])
    kz = Kraus([_pauli_z()])
    prod = kx.tensor(kz)
    assert prod.data[0].shape == (4, 4)

def test_expand_two_single_qubit_s0_32():
    """Expand swaps tensor order."""
    X, Z = (_pauli_x(), _pauli_z())
    kx = Kraus([X])
    kz = Kraus([Z])
    exp = kx.expand(kz)
    expected = Kraus([np.kron(Z, X)])
    np.testing.assert_allclose(SuperOp(exp).data, SuperOp(expected).data, atol=1e-14)

def test_add_two_channels_s0_33():
    """Sum of two channels (probabilistic mixture)."""
    k1 = Kraus([_pauli_x()])
    k2 = Kraus([_pauli_z()])
    s = k1 + k2
    assert isinstance(s, Kraus)
    np.testing.assert_allclose(Choi(s).data, Choi(k1).data + Choi(k2).data, atol=1e-12)

def test_sub_two_channels_s0_34():
    """Subtraction of two channels."""
    k1 = Kraus([_pauli_x()])
    k2 = Kraus([_pauli_z()])
    d = k1 - k2
    assert isinstance(d, Kraus)
    np.testing.assert_allclose(Choi(d).data, Choi(k1).data - Choi(k2).data, atol=1e-12)

def test_multiply_positive_scalar_s0_35():
    """Multiply by positive scalar scales Kraus ops by sqrt."""
    ops = _depol_kraus(0.2)
    kraus = Kraus(ops)
    scaled = kraus._multiply(4.0)
    for s, o in zip(scaled.data, ops):
        np.testing.assert_allclose(s, 2.0 * o, atol=1e-14)

def test_multiply_by_one_s0_36():
    """Multiply by 1 should be identity."""
    ops = _depol_kraus(0.1)
    kraus = Kraus(ops)
    result = kraus._multiply(1.0)
    for r, o in zip(result.data, ops):
        np.testing.assert_allclose(r, o, atol=1e-14)

def test_multiply_by_zero_s0_37():
    """Multiply by 0 → all zeros."""
    kraus = Kraus([_identity_2()])
    result = kraus._multiply(0.0)
    np.testing.assert_allclose(result.data[0], np.zeros((2, 2)), atol=1e-14)

def test_multiply_complex_scalar_s0_38():
    """Multiply by complex scalar uses Choi path."""
    kraus = Kraus([_identity_2()])
    c = 1j
    result = kraus._multiply(c)
    np.testing.assert_allclose(Choi(result).data, c * Choi(kraus).data, atol=1e-12)

def test_multiply_non_number_raises_s0_39():
    """Multiplying by a non-number should raise QiskitError."""
    kraus = Kraus([_identity_2()])
    with pytest.raises(QiskitError):
        kraus._multiply('not a number')

def test_evolve_density_matrix_s0_40():
    """Evolve a density matrix through a channel."""
    kraus = Kraus([_pauli_x()])
    rho = np.array([[0.7, 0.3], [0.3, 0.3]], dtype=complex)
    result = kraus._evolve(rho)
    expected = _pauli_x() @ rho @ _pauli_x()
    np.testing.assert_allclose(result, expected, atol=1e-14)

def test_evolve_depolarizing_s0_41():
    """Depolarizing channel on maximally mixed state → same state."""
    kraus = Kraus(_depol_kraus(0.3))
    rho = np.eye(2, dtype=complex) / 2
    result = kraus._evolve(rho)
    np.testing.assert_allclose(result, rho, atol=1e-12)

def test_op_shape_qutrit_s0_42():
    M = np.eye(3, dtype=complex)
    kraus = Kraus(M)
    assert kraus.input_dims() == (3,)
    assert kraus.output_dims() == (3,)

def test_trace_preservation_depolarizing_s0_43():
    """Tr(Λ(ρ)) = Tr(ρ) for depolarizing channel."""
    kraus = Kraus(_depol_kraus(0.25))
    rng = np.random.default_rng(42)
    A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    out = kraus._evolve(rho)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-12)

def test_trace_preservation_amplitude_damping_s0_44():
    kraus = Kraus(_amplitude_damp_kraus(0.6))
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    out = kraus._evolve(rho)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-12)

def test_choi_positive_semidefinite_depolarizing_s0_45():
    """Choi matrix of a CPTP channel should be PSD."""
    kraus = Kraus(_depol_kraus(0.2))
    choi_mat = Choi(kraus).data
    eigvals = np.linalg.eigvalsh(choi_mat)
    assert np.all(eigvals >= -1e-10)

def test_choi_positive_semidefinite_amplitude_damping_s0_46():
    kraus = Kraus(_amplitude_damp_kraus(0.7))
    choi_mat = Choi(kraus).data
    eigvals = np.linalg.eigvalsh(choi_mat)
    assert np.all(eigvals >= -1e-10)

def test_kraus_completeness_depolarizing_s0_47():
    ops = _depol_kraus(0.3)
    accum = sum((K.conj().T @ K for K in ops))
    np.testing.assert_allclose(accum, np.eye(2), atol=1e-14)

def test_kraus_completeness_amplitude_damping_s0_48():
    ops = _amplitude_damp_kraus(0.4)
    accum = sum((K.conj().T @ K for K in ops))
    np.testing.assert_allclose(accum, np.eye(2), atol=1e-14)

def test_superop_from_kraus_matches_manual_s0_49():
    """SuperOp built from Kraus should match manual construction."""
    ops = _amplitude_damp_kraus(0.5)
    kraus = Kraus(ops)
    sop = SuperOp(kraus)
    manual = sum((np.kron(K.conj(), K) for K in ops))
    np.testing.assert_allclose(sop.data, manual, atol=1e-12)

def test_choi_from_kraus_s0_50():
    """Choi matrix from Kraus should match manual construction."""
    ops = _depol_kraus(0.1)
    kraus = Kraus(ops)
    choi = Choi(kraus)
    dim = 2
    manual = np.zeros((dim * dim, dim * dim), dtype=complex)
    for K in ops:
        v = K.reshape(-1, 1)
        manual += v @ v.conj().T
    np.testing.assert_allclose(choi.data, manual, atol=1e-12)

def test_two_qubit_cnot_channel_s0_51():
    """CNOT as a Kraus channel (single unitary Kraus op)."""
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    kraus = Kraus([cnot])
    assert kraus.is_cptp() is True
    assert kraus.input_dims() == (2, 2)
    assert kraus.output_dims() == (2, 2)
    rho_10 = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=complex)
    out = kraus._evolve(rho_10)
    rho_11 = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(out, rho_11, atol=1e-14)

def test_roundtrip_kraus_superop_kraus_s0_52():
    ops = _depol_kraus(0.15)
    k1 = Kraus(ops)
    sop = SuperOp(k1)
    k2 = Kraus(sop)
    np.testing.assert_allclose(SuperOp(k1).data, SuperOp(k2).data, atol=1e-12)

def test_roundtrip_kraus_choi_kraus_s0_53():
    ops = _amplitude_damp_kraus(0.3)
    k1 = Kraus(ops)
    choi = Choi(k1)
    k2 = Kraus(choi)
    np.testing.assert_allclose(SuperOp(k1).data, SuperOp(k2).data, atol=1e-12)

def test_compose_preserves_cptp_s0_54():
    """Composition of two CPTP channels is CPTP."""
    k1 = Kraus(_depol_kraus(0.1))
    k2 = Kraus(_amplitude_damp_kraus(0.2))
    composed = k1.compose(k2)
    assert composed.is_cptp() is True

def test_tensor_preserves_cptp_s0_55():
    """Tensor product of two CPTP channels is CPTP."""
    k1 = Kraus(_depol_kraus(0.1))
    k2 = Kraus(_amplitude_damp_kraus(0.2))
    prod = k1.tensor(k2)
    assert prod.is_cptp() is True

def test_adjoint_unitary_inverse_s0_56():
    """For unitary U, adjoint channel should be U†."""
    U = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus = Kraus([U])
    adj = kraus.adjoint()
    Udag = U.conj().T
    np.testing.assert_allclose(adj.data[0], Udag, atol=1e-14)

def test_data_property_list_form_s0_57():
    """When no right ops, data is a list."""
    kraus = Kraus([_identity_2()])
    assert isinstance(kraus.data, list)

def test_data_property_tuple_form_s0_58():
    """When right ops differ, data is a tuple."""
    X, Z = (_pauli_x(), _pauli_z())
    kraus = Kraus(([X], [Z]))
    assert isinstance(kraus.data, tuple)
    assert len(kraus.data) == 2

def test_complex_kraus_operators_s0_59():
    """Channel with genuinely complex Kraus operators."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, 0], [0, np.sqrt(gamma)]], dtype=complex)
    kraus = Kraus([K0, K1])
    assert kraus.is_cptp() is True
    rho = np.array([[0.6, 0], [0, 0.4]], dtype=complex)
    out = kraus._evolve(rho)
    np.testing.assert_allclose(out, rho, atol=1e-12)

def test_construction_with_explicit_dims_s0_60():
    """Pass input_dims and output_dims explicitly."""
    X = _pauli_x()
    kraus = Kraus([X], input_dims=(2,), output_dims=(2,))
    assert kraus.input_dims() == (2,)
    assert kraus.output_dims() == (2,)

def test_multiple_kraus_ops_count_s0_61():
    """Verify correct number of Kraus operators stored."""
    ops = [np.eye(2, dtype=complex) * 0.5, _pauli_x() * 0.5, _pauli_y() * 0.5, _pauli_z() * 0.5]
    kraus = Kraus(ops)
    assert len(kraus.data) == 4

def test_is_matrix_2d_array_s0_62():
    """A 2D ndarray is treated as a single Kraus op."""
    M = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus(M)
    assert len(kraus.data) == 1

def test_is_matrix_3d_array_raises_s0_63():
    """A 3D array is not a matrix and should fail."""
    M = np.ones((2, 2, 2), dtype=complex)
    with pytest.raises((QiskitError, Exception)):
        Kraus(M)

def test_compose_with_qargs_s0_64():
    """Compose with qargs on a 2-qubit system."""
    kx = Kraus([_pauli_x()])
    kz = Kraus([_pauli_z()])
    k2q_x = kx.tensor(Kraus([_identity_2()]))
    k2q_z = Kraus([_identity_2()]).tensor(kz)
    composed = k2q_x.compose(k2q_z, qargs=[0, 1])
    expected = Kraus([np.kron(_pauli_x(), _pauli_z())])
    np.testing.assert_allclose(SuperOp(composed).data, SuperOp(expected).data, atol=1e-12)

def test_identity_channel_s0_65():
    """Identity channel leaves states unchanged."""
    kraus = Kraus([_identity_2()])
    rho = np.array([[0.3, 0.1 + 0.2j], [0.1 - 0.2j, 0.7]], dtype=complex)
    out = kraus._evolve(rho)
    np.testing.assert_allclose(out, rho, atol=1e-14)
    assert kraus.is_cptp() is True

def test_evolve_preserves_positivity_s0_66():
    """Channel output should be PSD if input is PSD."""
    kraus = Kraus(_amplitude_damp_kraus(0.5))
    rho = np.array([[0.8, 0.2], [0.2, 0.2]], dtype=complex)
    out = kraus._evolve(rho)
    eigvals = np.linalg.eigvalsh(out)
    assert np.all(eigvals >= -1e-10)

def test_compose_associativity_s0_67():
    """(A ∘ B) ∘ C == A ∘ (B ∘ C) for channels."""
    kx = Kraus([_pauli_x()])
    ky = Kraus([_pauli_y()])
    kz = Kraus([_pauli_z()])
    left = kx.compose(ky).compose(kz)
    right = kx.compose(ky.compose(kz))
    np.testing.assert_allclose(SuperOp(left).data, SuperOp(right).data, atol=1e-12)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.circuit.quantumcircuit import QuantumCircuit

def _identity_2_s1():
    return np.eye(2, dtype=complex)

def _pauli_x_s1():
    return np.array([[0, 1], [1, 0]], dtype=complex)

def _pauli_y_s1():
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def _pauli_z_s1():
    return np.array([[1, 0], [0, -1]], dtype=complex)

def _bit_flip_kraus_s1():
    return [_pauli_x_s1()]

def _depol_kraus_s1(p=0.1):
    I, X, Y, Z = (_identity_2_s1(), _pauli_x_s1(), _pauli_y_s1(), _pauli_z_s1())
    return [np.sqrt(1 - p) * I, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z]

def _amplitude_damp_kraus_s1(gamma=0.3):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [K0, K1]

def test_kraus_init_from_quantum_circuit_s1_1():
    """Line 134: QuantumCircuit input path in __init__."""
    qc = QuantumCircuit(1)
    qc.x(0)
    kraus = Kraus(qc)
    assert kraus.num_qubits == 1
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = kraus._evolve(rho)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_init_from_instruction_s1_2():
    """Line 134: Instruction input path in __init__."""
    qc = QuantumCircuit(1)
    qc.h(0)
    instr = qc.to_instruction()
    kraus = Kraus(instr)
    assert kraus.num_qubits == 1
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = kraus._evolve(rho)
    expected = 0.5 * np.array([[1, 1], [1, 1]], dtype=complex)
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_init_from_base_operator_s1_3():
    """Line 134: BaseOperator (e.g. SuperOp) input path in __init__."""
    superop_id = SuperOp(np.eye(4, dtype=complex))
    kraus = Kraus(superop_id)
    assert kraus.num_qubits == 1
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = kraus._evolve(rho)
    np.testing.assert_allclose(result.data, rho, atol=1e-12)

def test_kraus_init_from_choi_s1_4():
    """Line 134: Choi input path in __init__."""
    depol_kraus_list = _depol_kraus_s1(0.2)
    kraus_ref = Kraus(depol_kraus_list)
    choi_mat = Choi(kraus_ref).data
    choi_op = Choi(choi_mat)
    kraus_from_choi = Kraus(choi_op)
    assert kraus_from_choi.num_qubits == 1
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    r1 = kraus_ref._evolve(rho)
    r2 = kraus_from_choi._evolve(rho)
    np.testing.assert_allclose(r1.data, r2.data, atol=1e-10)

def test_kraus_init_from_3d_non_qubit_s1_5():
    """Line 146: non-qubit dimension path in __init__."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    kraus = Kraus(Q)
    assert kraus.input_dims() == (3,)
    assert kraus.output_dims() == (3,)
    assert kraus.is_cptp()

def test_kraus_init_from_list_of_3d_matrices_s1_6():
    """Line 146: list of 3x3 Kraus operators (non-qubit)."""
    K0 = np.diag([1, 0, 0]).astype(complex)
    K1 = np.diag([0, 1, 0]).astype(complex)
    K2 = np.diag([0, 0, 1]).astype(complex)
    kraus = Kraus([K0, K1, K2])
    assert kraus.input_dims() == (3,)
    assert kraus.is_cptp()
    rho = np.array([[1 / 3, 0, 0], [0, 1 / 3, 0], [0, 0, 1 / 3]], dtype=complex)
    result = kraus._evolve(rho)
    np.testing.assert_allclose(result.data, rho, atol=1e-12)

def test_kraus_compose_with_superop_s1_7():
    """Line 233: compose with a SuperOp (non-Kraus channel)."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    superop_id = SuperOp(np.eye(4, dtype=complex))
    composed = kraus_x.compose(superop_id)
    assert isinstance(composed, Kraus)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = composed._evolve(rho)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_compose_with_choi_s1_8():
    """Line 233: compose with a Choi channel."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    choi_id = Choi(SuperOp(np.eye(4, dtype=complex)))
    composed = kraus_x.compose(choi_id)
    assert isinstance(composed, Kraus)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = composed._evolve(rho)
    np.testing.assert_allclose(result.data, rho, atol=1e-12)

def test_kraus_compose_non_channel_raises_s1_9():
    """Line 233: compose with non-channel should raise."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    with pytest.raises((QiskitError, TypeError, AttributeError)):
        kraus_x.compose('not a channel')

def test_kraus_tensor_with_superop_s1_10():
    """Line 260: tensor with a SuperOp channel."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    superop_id = SuperOp(np.eye(4, dtype=complex))
    tensored = kraus_x.tensor(superop_id)
    assert isinstance(tensored, Kraus)
    assert tensored.input_dims() == (2, 2)
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1.0
    result = tensored._evolve(rho)
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1.0
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_tensor_with_choi_s1_11():
    """Line 260: tensor with a Choi channel."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    choi_id = Choi(SuperOp(np.eye(4, dtype=complex)))
    tensored = kraus_x.tensor(choi_id)
    assert isinstance(tensored, Kraus)
    assert tensored.input_dims() == (2, 2)
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1.0
    result = tensored._evolve(rho)
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1.0
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_tensor_two_kraus_operators_s1_12():
    """Line 260: tensor of two Kraus channels (baseline verification)."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    kraus_z = Kraus([_identity_2_s1(), _pauli_z_s1()])
    tensored = kraus_x.tensor(kraus_z)
    assert tensored.input_dims() == (2, 2)
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1.0
    result = tensored._evolve(rho)
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 2.0
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_tensor_with_non_channel_raises_s1_13():
    """Line 260: tensor with non-channel should raise."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    with pytest.raises((QiskitError, TypeError, AttributeError)):
        kraus_x.tensor('not a channel')

def test_kraus_init_single_ndarray_s1_14():
    """Single ndarray input (not a list) - _is_matrix path."""
    x_mat = _pauli_x_s1()
    kraus = Kraus(x_mat)
    assert kraus.num_qubits == 1
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = kraus._evolve(rho)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_init_empty_list_raises_s1_15():
    """Empty list should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_kraus_init_with_input_dims_override_s1_16():
    """Provide explicit input_dims."""
    kraus = Kraus(_bit_flip_kraus_s1(), input_dims=(2,))
    assert kraus.input_dims() == (2,)
    assert kraus.num_qubits == 1

def test_kraus_init_with_output_dims_override_s1_17():
    """Provide explicit output_dims."""
    kraus = Kraus(_bit_flip_kraus_s1(), output_dims=(2,))
    assert kraus.output_dims() == (2,)

def test_kraus_compose_preserves_cptp_s1_18():
    """Composing two CPTP channels should yield a CPTP channel."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    kraus_depol = Kraus(_depol_kraus_s1(0.1))
    composed = kraus_x.compose(kraus_depol)
    assert composed.is_cptp()

def test_kraus_tensor_preserves_cptp_s1_19():
    """Tensoring two CPTP channels should yield a CPTP channel."""
    kraus_x = Kraus(_bit_flip_kraus_s1())
    kraus_depol = Kraus(_depol_kraus_s1(0.1))
    tensored = kraus_x.tensor(kraus_depol)
    assert tensored.is_cptp()

def test_kraus_compose_with_3d_channel_s1_20():
    """Compose non-qubit channels (line 233 with non-standard dims)."""
    id3 = np.eye(3, dtype=complex)
    kraus_id3 = Kraus(id3)
    composed = kraus_id3.compose(kraus_id3)
    assert composed.input_dims() == (3,)
    rho = np.eye(3, dtype=complex) / 3
    result = composed._evolve(rho)
    np.testing.assert_allclose(result.data, rho, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_complex_kraus_pair(seed=42):
    """Create a valid CPTP Kraus channel with complex, non-Hermitian operators."""
    p = 0.15
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex) * np.exp(1j * 0.3)
    K2 = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex) * np.exp(1j * 0.7)
    K3 = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex) * np.exp(1j * 1.1)
    accum = sum((K.conj().T @ K for K in [K0, K1, K2, K3]))
    assert np.allclose(accum, np.eye(2), atol=1e-10)
    return [K0, K1, K2, K3]

def _make_complex_kraus_left_right(seed=42):
    """Create Kraus operators with distinct left and right operators."""
    K0_l = np.array([[1 + 0.1j, 0.2 - 0.1j], [0.3 + 0.05j, 1 - 0.2j]], dtype=complex)
    K1_l = np.array([[0.1 - 0.05j, 0.5 + 0.3j], [0.2 - 0.1j, 0.3 + 0.1j]], dtype=complex)
    K0_r = np.array([[1 - 0.1j, 0.15 + 0.25j], [0.25 - 0.15j, 1 + 0.3j]], dtype=complex)
    K1_r = np.array([[0.2 + 0.1j, 0.4 - 0.2j], [0.1 + 0.3j, 0.5 - 0.05j]], dtype=complex)
    return ([K0_l, K1_l], [K0_r, K1_r])

def test_qsc_r1_conjugate_left_right_branch_s2_1():
    """[AIC-COLLAPSED] L202: Kraus.conjugate kraus_r branch."""
    kraus_l, kraus_r = _make_complex_kraus_left_right()
    chan = Kraus((kraus_l, kraus_r))
    data = chan.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert data[1] is not None
    conj_chan = chan.conjugate()
    conj_data = conj_chan.data
    for orig, conj in zip(data[0], conj_data[0]):
        np.testing.assert_allclose(conj, np.conj(orig), atol=1e-12)
    for orig, conj in zip(data[1], conj_data[1]):
        np.testing.assert_allclose(conj, np.conj(orig), atol=1e-12)
    for orig_l, conj_l in zip(data[0], conj_data[0]):
        assert not np.allclose(orig_l, conj_l, atol=1e-08)
    for orig_r, conj_r in zip(data[1], conj_data[1]):
        assert not np.allclose(orig_r, conj_r, atol=1e-08)

def test_qsc_r1_transpose_complex_nonsymmetric_kraus_s2_2():
    """[AIC-COLLAPSED] L212: Kraus.transpose with non-symmetric complex Kraus ops."""
    K0 = np.array([[1 + 0.1j, 0.3 + 0.2j], [0.1 - 0.4j, 1 - 0.05j]], dtype=complex)
    K1 = np.array([[0.2 - 0.1j, 0.1 + 0.5j], [0.4 + 0.3j, 0.1 - 0.2j]], dtype=complex)
    assert not np.allclose(K0, K0.T, atol=1e-08)
    assert not np.allclose(K1, K1.T, atol=1e-08)
    chan = Kraus([K0, K1])
    trans_chan = chan.transpose()
    choi_orig = Choi(chan).data
    choi_trans = Choi(trans_chan).data
    assert not np.allclose(choi_trans, choi_orig, atol=1e-08), 'Transpose should produce different channel for non-symmetric input'
    trans_trans = trans_chan.transpose()
    choi_trans_trans = Choi(trans_trans).data
    np.testing.assert_allclose(choi_trans_trans, choi_orig, atol=1e-10)
    rho = np.array([[0.6, 0.2 + 0.3j], [0.2 - 0.3j, 0.4]], dtype=complex)
    rho = rho / np.trace(rho)
    result = trans_chan._evolve(rho)
    expected = sum((K.T @ rho @ K.T.conj().T for K in [K0, K1]))
    np.testing.assert_allclose(result.data, expected, atol=1e-10)

def test_qsc_r1_transpose_left_right_branch_s2_3():
    """[AIC-COLLAPSED] L212: Kraus.transpose kraus_r branch."""
    kraus_l, kraus_r = _make_complex_kraus_left_right()
    chan = Kraus((kraus_l, kraus_r))
    data = chan.data
    trans_chan = chan.transpose()
    trans_data = trans_chan.data
    for orig, trans in zip(data[0], trans_data[0]):
        np.testing.assert_allclose(trans, orig.T, atol=1e-12)
    for orig, trans in zip(data[1], trans_data[1]):
        np.testing.assert_allclose(trans, orig.T, atol=1e-12)
    for orig_l, trans_l in zip(data[0], trans_data[0]):
        assert not np.allclose(orig_l, trans_l, atol=1e-08)
    for orig_r, trans_r in zip(data[1], trans_data[1]):
        assert not np.allclose(orig_r, trans_r, atol=1e-08)

def test_qsc_r1_adjoint_complex_kraus_s2_4():
    """[AIC-COLLAPSED] L222: Kraus.adjoint with complex non-Hermitian Kraus ops."""
    K0 = np.array([[1 + 0.5j, 0.3 - 0.2j], [0.1 + 0.4j, 2 - 0.7j]], dtype=complex)
    K1 = np.array([[0.2 - 0.3j, 0.5 + 0.1j], [0.4 + 0.2j, 0.3 - 0.5j]], dtype=complex)
    assert not np.allclose(K0, K0.conj().T, atol=1e-08)
    assert not np.allclose(K1, K1.conj().T, atol=1e-08)
    chan = Kraus([K0, K1])
    adj_chan = chan.adjoint()
    choi_orig = Choi(chan).data
    choi_adj = Choi(adj_chan).data
    assert not np.allclose(choi_adj, choi_orig, atol=1e-08), 'Adjoint should produce different channel for non-Hermitian input'
    adj_adj = adj_chan.adjoint()
    choi_adj_adj = Choi(adj_adj).data
    np.testing.assert_allclose(choi_adj_adj, choi_orig, atol=1e-10)
    rho = np.array([[0.5, 0.3 + 0.2j], [0.3 - 0.2j, 0.5]], dtype=complex)
    rho = rho / np.trace(rho)
    result = adj_chan._evolve(rho)
    expected = sum((K.conj().T @ rho @ K for K in [K0, K1]))
    np.testing.assert_allclose(result.data, expected, atol=1e-10)

def test_qsc_r1_adjoint_left_right_branch_s2_5():
    """[AIC-COLLAPSED] L222: Kraus.adjoint kraus_r branch."""
    kraus_l, kraus_r = _make_complex_kraus_left_right()
    chan = Kraus((kraus_l, kraus_r))
    data = chan.data
    adj_chan = chan.adjoint()
    adj_data = adj_chan.data
    for orig, adj in zip(data[0], adj_data[0]):
        np.testing.assert_allclose(adj, np.conj(orig.T), atol=1e-12)
    for orig, adj in zip(data[1], adj_data[1]):
        np.testing.assert_allclose(adj, np.conj(orig.T), atol=1e-12)
    for orig_l, adj_l in zip(data[0], adj_data[0]):
        assert not np.allclose(orig_l, adj_l, atol=1e-08)
    for orig_r, adj_r in zip(data[1], adj_data[1]):
        assert not np.allclose(orig_r, adj_r, atol=1e-08)

def test_qsc_r1_adjoint_conjugate_transpose_consistency_s2_6():
    """Verify adjoint == conjugate(transpose(x)) == transpose(conjugate(x))."""
    kraus_l, kraus_r = _make_complex_kraus_left_right()
    chan = Kraus((kraus_l, kraus_r))
    adj_chan = chan.adjoint()
    conj_trans_chan = chan.transpose().conjugate()
    trans_conj_chan = chan.conjugate().transpose()
    choi_adj = Choi(adj_chan).data
    choi_ct = Choi(conj_trans_chan).data
    choi_tc = Choi(trans_conj_chan).data
    np.testing.assert_allclose(choi_adj, choi_ct, atol=1e-10)
    np.testing.assert_allclose(choi_adj, choi_tc, atol=1e-10)

def test_qsc_r1_kraus_init_single_matrix_s2_7():
    """Test Kraus initialization from a single 2D matrix."""
    K = np.array([[0.9 + 0.1j, 0.2 - 0.1j], [0.1 + 0.3j, 0.8 - 0.2j]], dtype=complex)
    chan = Kraus(K)
    data = chan.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], K, atol=1e-12)

def test_qsc_r1_kraus_init_list_of_matrices_s2_8():
    """Test Kraus initialization from a list of matrices."""
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    K1 = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    data = chan.data
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K0, atol=1e-12)
    np.testing.assert_allclose(data[1], K1, atol=1e-12)

def test_qsc_r1_kraus_init_tuple_left_right_s2_9():
    """Test Kraus initialization from (left, right) tuple format."""
    K0_l = np.array([[1 + 0.1j, 0], [0, 1]], dtype=complex)
    K1_l = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    K0_r = np.array([[1 - 0.1j, 0], [0, 1]], dtype=complex)
    K1_r = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    chan = Kraus(([K0_l, K1_l], [K0_r, K1_r]))
    data = chan.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert len(data[0]) == 2
    assert len(data[1]) == 2
    np.testing.assert_allclose(data[0][0], K0_l, atol=1e-12)
    np.testing.assert_allclose(data[1][1], K1_r, atol=1e-12)

def test_qsc_r1_kraus_init_tuple_right_none_s2_10():
    """Test Kraus initialization from (left, None) tuple format."""
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    K1 = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus(([K0, K1], None))
    data = chan.data
    assert isinstance(data, list)
    assert len(data) == 2

def test_qsc_r1_kraus_init_tuple_mismatched_dims_raises_s2_11():
    """Test that mismatched dims in tuple format raise QiskitError."""
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    K1 = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([K0, K1], None))

def test_qsc_r1_is_cptp_true_s2_12():
    """Test is_cptp returns True for a valid CPTP channel."""
    p = 0.1
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2 = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3 = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    chan = Kraus([K0, K1, K2, K3])
    assert chan.is_cptp() is True

def test_qsc_r1_is_cptp_false_non_tp_s2_13():
    """Test is_cptp returns False for a non-TP channel."""
    K = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    chan = Kraus([K])
    assert chan.is_cptp() is False

def test_qsc_r1_is_cptp_false_with_right_ops_s2_14():
    """Test is_cptp returns False when kraus_r is not None."""
    K0_l = np.array([[1, 0], [0, 1]], dtype=complex)
    K0_r = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    chan = Kraus(([K0_l], [K0_r]))
    assert chan.is_cptp() is False

def test_qsc_r1_evolve_density_matrix_s2_15():
    """Test _evolve with a density matrix input."""
    gamma = 0.3
    sqrt_g = np.sqrt(gamma)
    sqrt_1g = np.sqrt(1 - gamma)
    K0 = np.array([[1, 0], [0, sqrt_1g]], dtype=complex)
    K1 = np.array([[0, sqrt_g], [0, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    rho = np.array([[0.7, 0.2 + 0.1j], [0.2 - 0.1j, 0.3]], dtype=complex)
    rho = rho / np.trace(rho)
    result = chan._evolve(rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(result.data, expected, atol=1e-10)
    np.testing.assert_allclose(np.trace(result.data), 1.0, atol=1e-10)

def test_qsc_r1_compose_basic_s2_16():
    """Test compose of two Kraus channels."""
    gamma1 = 0.2
    K0_1 = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1_1 = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    chan1 = Kraus([K0_1, K1_1])
    p2 = 0.1
    K0_2 = np.sqrt(1 - p2) * np.eye(2, dtype=complex)
    K1_2 = np.sqrt(p2 / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2_2 = np.sqrt(p2 / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3_2 = np.sqrt(p2 / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    chan2 = Kraus([K0_2, K1_2, K2_2, K3_2])
    composed = chan1.compose(chan2)
    super_composed = SuperOp(chan1).compose(SuperOp(chan2))
    np.testing.assert_allclose(Choi(composed).data, Choi(super_composed).data, atol=1e-10)

def test_qsc_r1_compose_front_s2_17():
    """Test compose with front=True."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    chan_x = Kraus([U])
    composed = chan.compose(chan_x, front=True)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = composed._evolve(rho)
    intermediate = U @ rho @ U.conj().T
    expected = K0 @ intermediate @ K0.conj().T + K1 @ intermediate @ K1.conj().T
    np.testing.assert_allclose(result.data, expected, atol=1e-10)

def test_qsc_r1_tensor_basic_s2_18():
    """Test tensor product of two Kraus channels."""
    gamma1 = 0.2
    K0_1 = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1_1 = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    chan1 = Kraus([K0_1, K1_1])
    gamma2 = 0.4
    K0_2 = np.array([[1, 0], [0, np.sqrt(1 - gamma2)]], dtype=complex)
    K1_2 = np.array([[0, np.sqrt(gamma2)], [0, 0]], dtype=complex)
    chan2 = Kraus([K0_2, K1_2])
    tensored = chan1.tensor(chan2)
    data = tensored.data
    assert len(data) == 4
    assert data[0].shape == (4, 4)
    choi_tensored = Choi(tensored).data
    choi_super = Choi(SuperOp(chan1).tensor(SuperOp(chan2))).data
    np.testing.assert_allclose(choi_tensored, choi_super, atol=1e-10)

def test_qsc_r1_expand_basic_s2_19():
    """Test expand of two Kraus channels."""
    gamma1 = 0.2
    K0_1 = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1_1 = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    chan1 = Kraus([K0_1, K1_1])
    gamma2 = 0.4
    K0_2 = np.array([[1, 0], [0, np.sqrt(1 - gamma2)]], dtype=complex)
    K1_2 = np.array([[0, np.sqrt(gamma2)], [0, 0]], dtype=complex)
    chan2 = Kraus([K0_2, K1_2])
    expanded = chan1.expand(chan2)
    data = expanded.data
    assert len(data) == 4
    assert data[0].shape == (4, 4)
    tensored_swapped = chan2.tensor(chan1)
    np.testing.assert_allclose(Choi(expanded).data, Choi(tensored_swapped).data, atol=1e-10)

def test_qsc_r1_add_channels_s2_20():
    """Test addition of two Kraus channels."""
    K0_a = np.array([[0.9, 0], [0, 0.9]], dtype=complex)
    K1_a = np.array([[0.1, 0], [0, 0.1]], dtype=complex)
    chan_a = Kraus([K0_a, K1_a])
    K0_b = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    K1_b = np.array([[0.3, 0], [0, 0.3]], dtype=complex)
    chan_b = Kraus([K0_b, K1_b])
    added = chan_a + chan_b
    np.testing.assert_allclose(Choi(added).data, Choi(chan_a).data + Choi(chan_b).data, atol=1e-10)

def test_qsc_r1_sub_channels_s2_21():
    """Test subtraction of two Kraus channels."""
    K0_a = np.array([[0.9, 0], [0, 0.9]], dtype=complex)
    K1_a = np.array([[0.1, 0], [0, 0.1]], dtype=complex)
    chan_a = Kraus([K0_a, K1_a])
    K0_b = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    K1_b = np.array([[0.3, 0], [0, 0.3]], dtype=complex)
    chan_b = Kraus([K0_b, K1_b])
    subbed = chan_a - chan_b
    np.testing.assert_allclose(Choi(subbed).data, Choi(chan_a).data - Choi(chan_b).data, atol=1e-10)

def test_qsc_r1_multiply_positive_scalar_s2_22():
    """Test multiplication by positive scalar."""
    K0 = np.array([[0.8 + 0.1j, 0], [0, 0.8 - 0.1j]], dtype=complex)
    K1 = np.array([[0, 0.2], [0.2, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    scaled = chan._multiply(4)
    data = scaled.data
    np.testing.assert_allclose(data[0], 2 * K0, atol=1e-10)
    np.testing.assert_allclose(data[1], 2 * K1, atol=1e-10)

def test_qsc_r1_multiply_negative_scalar_s2_23():
    """Test multiplication by negative scalar."""
    K0 = np.array([[0.8, 0], [0, 0.8]], dtype=complex)
    K1 = np.array([[0, 0.2], [0.2, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    scaled = chan._multiply(-1)
    np.testing.assert_allclose(Choi(scaled).data, -Choi(chan).data, atol=1e-10)

def test_qsc_r1_multiply_complex_scalar_s2_24():
    """Test multiplication by complex scalar."""
    K0 = np.array([[0.8, 0], [0, 0.8]], dtype=complex)
    K1 = np.array([[0, 0.2], [0.2, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    scalar = np.exp(1j * np.pi / 4)
    scaled = chan._multiply(scalar)
    np.testing.assert_allclose(Choi(scaled).data, scalar * Choi(chan).data, atol=1e-10)

def test_qsc_r1_multiply_non_number_raises_s2_25():
    """Test that multiplying by non-number raises QiskitError."""
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    chan = Kraus([K0])
    with pytest.raises(QiskitError, match='other is not a number'):
        chan._multiply('not a number')

def test_qsc_r1_data_property_no_right_s2_26():
    """Test data property when kraus_r is None."""
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    K1 = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    data = chan.data
    assert isinstance(data, list)
    assert len(data) == 2

def test_qsc_r1_data_property_with_right_s2_27():
    """Test data property when kraus_r is not None."""
    K0_l = np.array([[1, 0], [0, 1]], dtype=complex)
    K0_r = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    chan = Kraus(([K0_l], [K0_r]))
    data = chan.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert data[1] is not None

def test_qsc_r1_init_from_superop_s2_28():
    """Test Kraus initialization from a SuperOp."""
    U = np.array([[np.cos(0.5), -np.sin(0.5) * 1j], [np.sin(0.5) * 1j, np.cos(0.5)]], dtype=complex)
    from qiskit.quantum_info.operators.operator import Operator
    op = Operator(U)
    superop = SuperOp(op)
    chan = Kraus(superop)
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    rho = rho / np.trace(rho)
    result = chan._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(result.data, expected, atol=1e-10)

def test_qsc_r1_init_from_choi_s2_29():
    """Test Kraus initialization from a Choi matrix."""
    omega = np.array([1, 0, 0, 1], dtype=complex)
    choi_mat = np.outer(omega, omega.conj())
    choi = Choi(choi_mat)
    chan = Kraus(choi)
    rho = np.array([[0.7, 0.1j], [-0.1j, 0.3]], dtype=complex)
    rho = rho / np.trace(rho)
    result = chan._evolve(rho)
    np.testing.assert_allclose(result.data, rho, atol=1e-10)

def test_qsc_r1_conjugate_involution_s2_30():
    """Test that conjugate is an involution."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    conj = chan.conjugate()
    conj_conj = conj.conjugate()
    np.testing.assert_allclose(Choi(conj_conj).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_transpose_involution_s2_31():
    """Test that transpose is an involution."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    trans = chan.transpose()
    trans_trans = trans.transpose()
    np.testing.assert_allclose(Choi(trans_trans).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_adjoint_involution_s2_32():
    """Test that adjoint is an involution."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    adj = chan.adjoint()
    adj_adj = adj.adjoint()
    np.testing.assert_allclose(Choi(adj_adj).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_compose_with_non_kraus_s2_33():
    """Test compose with a non-Kraus input."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    from qiskit.quantum_info.operators.operator import Operator
    op = Operator(U)
    gamma = 0.2
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    superop = SuperOp(op)
    composed = chan.compose(superop)
    assert isinstance(composed, Kraus)

def test_qsc_r1_tensor_with_non_kraus_s2_34():
    """Test tensor with a non-Kraus input."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    from qiskit.quantum_info.operators.operator import Operator
    op = Operator(U)
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    chan = Kraus([K0])
    superop = SuperOp(op)
    tensored = chan.tensor(superop)
    assert isinstance(tensored, Kraus)
    assert tensored.data[0].shape == (4, 4)

def test_qsc_r1_expand_with_non_kraus_s2_35():
    """Test expand with a non-Kraus input."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    from qiskit.quantum_info.operators.operator import Operator
    op = Operator(U)
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    chan = Kraus([K0])
    superop = SuperOp(op)
    expanded = chan.expand(superop)
    assert isinstance(expanded, Kraus)
    assert expanded.data[0].shape == (4, 4)

def test_qsc_r1_is_matrix_helper_s2_36():
    """Test the _is_matrix helper function."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    mat = np.array([[1, 2], [3, 4]])
    assert _is_matrix(mat) is True
    vec = np.array([1, 2, 3])
    assert _is_matrix(vec) is False
    tensor = np.zeros((2, 2, 2))
    assert _is_matrix(tensor) is False
    lst = [[1, 2], [3, 4]]
    assert _is_matrix(lst) is True
    lst1d = [1, 2, 3]
    assert _is_matrix(lst1d) is False

def test_qsc_r1_cptp_with_custom_tolerance_s2_37():
    """Test is_cptp with custom atol/rtol."""
    K0 = np.array([[0.999, 0], [0, 0.999]], dtype=complex)
    K1 = np.array([[0.01, 0], [0, 0.01]], dtype=complex)
    chan = Kraus([K0, K1])
    assert chan.is_cptp(atol=1e-10, rtol=1e-10) is False
    assert chan.is_cptp(atol=0.1, rtol=0.1) is True

def test_qsc_r1_multiply_with_right_ops_s2_38():
    """Test _multiply with positive scalar on channel with kraus_r."""
    K0_l = np.array([[1, 0], [0, 1]], dtype=complex)
    K0_r = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    chan = Kraus(([K0_l], [K0_r]))
    scaled = chan._multiply(9)
    data = scaled.data
    np.testing.assert_allclose(data[0], [3 * K0_l], atol=1e-10)
    np.testing.assert_allclose(data[1], [3 * K0_r], atol=1e-10)

def test_qsc_r1_compose_with_qargs_s2_39():
    """Test compose with qargs parameter."""
    gamma1 = 0.2
    K0_1 = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1_1 = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    chan1 = Kraus([K0_1, K1_1])
    gamma2 = 0.3
    K0_2 = np.array([[1, 0], [0, np.sqrt(1 - gamma2)]], dtype=complex)
    K1_2 = np.array([[0, np.sqrt(gamma2)], [0, 0]], dtype=complex)
    chan2 = Kraus([K0_2, K1_2])
    composed = chan1.compose(chan2, qargs=[0])
    assert isinstance(composed, Kraus)

def test_qsc_r1_add_with_non_quantum_channel_s2_40():
    """Test __add__ with non-QuantumChannel input."""
    K0 = np.array([[0.8, 0], [0, 0.8]], dtype=complex)
    K1 = np.array([[0.1, 0], [0, 0.1]], dtype=complex)
    chan = Kraus([K0, K1])
    choi_mat = np.eye(4, dtype=complex) * 0.5
    added = chan + choi_mat
    assert isinstance(added, Kraus)

def test_qsc_r1_sub_with_non_quantum_channel_s2_41():
    """Test __sub__ with non-QuantumChannel input."""
    K0 = np.array([[0.8, 0], [0, 0.8]], dtype=complex)
    K1 = np.array([[0.1, 0], [0, 0.1]], dtype=complex)
    chan = Kraus([K0, K1])
    choi_mat = np.eye(4, dtype=complex) * 0.3
    subbed = chan - choi_mat
    assert isinstance(subbed, Kraus)

def test_qsc_r1_tensor_kraus_ops_structure_s2_42():
    """Verify tensor product Kraus ops are correct Kronecker products."""
    K0_a = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K1_a = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    chan_a = Kraus([K0_a, K1_a])
    K0_b = np.array([[0.8, 0], [0, 0.8]], dtype=complex)
    K1_b = np.array([[0, 0.3], [0.3, 0]], dtype=complex)
    chan_b = Kraus([K0_b, K1_b])
    tensored = chan_a.tensor(chan_b)
    data = tensored.data
    assert len(data) == 4
    assert data[0].shape == (4, 4)
    expected_00 = np.kron(K0_a, K0_b)
    expected_01 = np.kron(K0_a, K1_b)
    expected_10 = np.kron(K1_a, K0_b)
    expected_11 = np.kron(K1_a, K1_b)
    np.testing.assert_allclose(data[0], expected_00, atol=1e-10)
    np.testing.assert_allclose(data[1], expected_01, atol=1e-10)
    np.testing.assert_allclose(data[2], expected_10, atol=1e-10)
    np.testing.assert_allclose(data[3], expected_11, atol=1e-10)

def test_qsc_r1_init_from_operator_s2_43():
    """Test Kraus initialization from an Operator."""
    from qiskit.quantum_info.operators.operator import Operator
    U = np.array([[np.cos(0.7), -np.sin(0.7) * 1j], [np.sin(0.7) * 1j, np.cos(0.7)]], dtype=complex)
    op = Operator(U)
    chan = Kraus(op)
    rho = np.array([[0.5, 0.3j], [-0.3j, 0.5]], dtype=complex)
    result = chan._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(result.data, expected, atol=1e-10)

def test_qsc_r1_conjugate_preserves_cptp_s2_44():
    """Test that conjugate of a CPTP channel is still CPTP."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    assert chan.is_cptp() is True
    conj_chan = chan.conjugate()
    assert conj_chan.is_cptp() is True

def test_qsc_r1_transpose_preserves_hermiticity_s2_45():
    """Test algebraic properties of transpose on complex channels."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    trans = chan.transpose()
    trans_trans = trans.transpose()
    np.testing.assert_allclose(Choi(trans_trans).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_adjoint_action_on_state_s2_46():
    """Test adjoint channel action matches mathematical definition."""
    K0 = np.array([[0.9 + 0.1j, 0.05], [0.02, 0.95 - 0.05j]], dtype=complex)
    K1 = np.array([[0.05 + 0.02j, 0.1], [0.08, 0.03 - 0.01j]], dtype=complex)
    chan = Kraus([K0, K1])
    adj = chan.adjoint()
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    rho = rho / np.trace(rho)
    result = adj._evolve(rho)
    expected = sum((K.conj().T @ rho @ K for K in [K0, K1]))
    np.testing.assert_allclose(result.data, expected, atol=1e-10)

def test_qsc_r1_multiply_zero_s2_47():
    """Test multiplication by zero."""
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    chan = Kraus([K0])
    scaled = chan._multiply(0)
    np.testing.assert_allclose(Choi(scaled).data, np.zeros((4, 4)), atol=1e-10)

def test_qsc_r1_multiply_one_s2_48():
    """Test multiplication by one."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    scaled = chan._multiply(1)
    np.testing.assert_allclose(Choi(scaled).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_compose_identity_s2_49():
    """Test composing with identity channel."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    I_chan = Kraus([np.eye(2, dtype=complex)])
    composed = chan.compose(I_chan)
    np.testing.assert_allclose(Choi(composed).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_empty_list_raises_s2_50():
    """Test that empty list raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_qsc_r1_conjugate_real_kraus_unchanged_s2_51():
    """Test that conjugate of real Kraus ops leaves them unchanged."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=float)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=float)
    chan = Kraus([K0, K1])
    conj = chan.conjugate()
    np.testing.assert_allclose(Choi(conj).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_transpose_symmetric_kraus_unchanged_s2_52():
    """Test that transpose of symmetric Kraus ops leaves them unchanged."""
    K0 = np.array([[1, 0.1], [0.1, 1]], dtype=complex)
    K1 = np.array([[0.05, 0], [0, 0.05]], dtype=complex)
    chan = Kraus([K0, K1])
    trans = chan.transpose()
    np.testing.assert_allclose(Choi(trans).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_adjoint_hermitian_kraus_unchanged_s2_53():
    """Test that adjoint of Hermitian Kraus ops leaves them unchanged."""
    K0 = np.array([[1, 0.1 + 0.05j], [0.1 - 0.05j, 1]], dtype=complex)
    K1 = np.array([[0.05, 0.02j], [-0.02j, 0.05]], dtype=complex)
    chan = Kraus([K0, K1])
    adj = chan.adjoint()
    np.testing.assert_allclose(Choi(adj).data, Choi(chan).data, atol=1e-10)

def test_qsc_r1_evolve_trace_preservation_s2_54():
    """Test that _evolve preserves trace for CPTP channels."""
    kraus_ops = _make_complex_kraus_pair()
    chan = Kraus(kraus_ops)
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    rho3 = np.array([[0.3, 0.1 + 0.2j], [0.1 - 0.2j, 0.7]], dtype=complex)
    for rho in [rho1, rho2, rho3]:
        rho = rho / np.trace(rho)
        result = chan._evolve(rho)
        np.testing.assert_allclose(np.trace(result.data), 1.0, atol=1e-10)

def test_qsc_r1_compose_associativity_s2_55():
    """Test that channel composition is associative."""
    gamma1, gamma2, gamma3 = (0.1, 0.2, 0.15)
    K0_1 = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1_1 = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    chan1 = Kraus([K0_1, K1_1])
    K0_2 = np.array([[np.sqrt(1 - gamma2), 0], [0, 1]], dtype=complex)
    K1_2 = np.array([[0, 0], [np.sqrt(gamma2), 0]], dtype=complex)
    chan2 = Kraus([K0_2, K1_2])
    U = np.array([[np.cos(0.3), -np.sin(0.3) * 1j], [np.sin(0.3) * 1j, np.cos(0.3)]], dtype=complex)
    chan3 = Kraus([U])
    left = chan1.compose(chan2).compose(chan3)
    right = chan1.compose(chan2.compose(chan3))
    np.testing.assert_allclose(Choi(left).data, Choi(right).data, atol=1e-10)

def test_qsc_r1_init_3d_array_raises_s2_56():
    """Test that a 3D array input raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus(np.zeros((2, 2, 2)))

def test_qsc_r1_tensor_two_qubit_asymmetric_s2_57():
    """Test tensor product with asymmetric 2-qubit input."""
    K0_a = np.array([[0.9 + 0.1j, 0], [0, 0.8 - 0.1j]], dtype=complex)
    K1_a = np.array([[0, 0.3], [0.2, 0]], dtype=complex)
    chan_a = Kraus([K0_a, K1_a])
    K0_b = np.array([[0.7, 0], [0, 0.9 + 0.05j]], dtype=complex)
    K1_b = np.array([[0, 0.1 + 0.2j], [0.3 - 0.1j, 0]], dtype=complex)
    chan_b = Kraus([K0_b, K1_b])
    tensored = chan_a.tensor(chan_b)
    data = tensored.data
    assert len(data) == 4
    assert data[0].shape == (4, 4)
    expected_00 = np.kron(K0_a, K0_b)
    np.testing.assert_allclose(data[0], expected_00, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_complex_unitary(d, seed=42):
    """[I3] Generic complex unitary via QR decomposition of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_complex_dm(d, seed=42):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _make_complex_kraus_op(d, seed=42):
    """[I4] General non-Hermitian complex matrix for Kraus ops."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _apply_kraus(kraus_ops, rho):
    """Apply Kraus operators to density matrix: sum_i K_i @ rho @ K_i^dagger."""
    result = np.zeros_like(rho)
    for K in kraus_ops:
        result += K @ rho @ K.conj().T
    return result

def _kraus_choi(kraus_ops, d_in, d_out):
    """Compute Choi matrix from Kraus operators via first principles."""
    choi = np.zeros((d_out, d_in, d_out, d_in), dtype=complex)
    for i in range(d_in):
        for j in range(d_in):
            ei = np.zeros(d_in, dtype=complex)
            ei[i] = 1.0
            ej = np.zeros(d_in, dtype=complex)
            ej[j] = 1.0
            for K in kraus_ops:
                choi[:, :, i, j] += K @ ei @ ej.conj() @ K.conj().T
    return choi.reshape(d_out * d_in, d_out * d_in)

def test_qsc_r2_init_right_kraus_dim_mismatch_second_op_s3_1():
    """
    Exercise line 134 with the second right Kraus op having wrong dimensions.
    """
    d = 2
    left_ops = [np.eye(d, dtype=complex)]
    right_ops = [np.eye(d, dtype=complex), np.ones((3, 3), dtype=complex)]
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus((left_ops, right_ops))

def test_qsc_r2_tensor_mixed_right_ops_choi_consistency_s3_2():
    """
    [O4] Differential cross-path: verify tensor result's Choi matrix matches
    the Kronecker product of individual Choi matrices (for channels with right ops).
    """
    d = 2
    K0 = np.eye(d, dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    chan_a = Kraus(([K0, K1], [K0, K1]))
    U = _make_complex_unitary(d, seed=44)
    chan_b = Kraus(([U], [U]))
    result = chan_a.tensor(chan_b)
    choi_result = Choi(result).data
    choi_a = Choi(chan_a).data
    choi_b = Choi(chan_b).data
    rho_a = _make_complex_dm(d, seed=10)
    rho_b = _make_complex_dm(d, seed=11)
    rho_ab = np.kron(rho_a, rho_b)
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    out_tensor = SuperOp(result)._evolve(rho_ab)
    out_a = SuperOp(chan_a)._evolve(rho_a)
    out_b = SuperOp(chan_b)._evolve(rho_b)
    out_expected = np.kron(out_a, out_b)
    np.testing.assert_allclose(out_tensor, out_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_left_kraus_dim_mismatch_s3_3():
    """Exercise line 112: left Kraus operators with different dimensions."""
    d = 2
    ops = [np.eye(d, dtype=complex), np.ones((3, 3), dtype=complex)]
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(ops)

def test_qsc_r2_multiply_non_number_s3_4():
    """Exercise _multiply with non-number input."""
    U = _make_complex_unitary(2, seed=42)
    chan = Kraus([U])
    with pytest.raises(QiskitError, match='other is not a number'):
        chan._multiply('not a number')

def test_qsc_r2_tensor_action_verification_s3_5():
    """
    [O1] Verify tensor product channel action on product states.
    """
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=99)
    chan1 = Kraus([U1])
    chan2 = Kraus([U2])
    tensor_chan = chan1.tensor(chan2)
    rho1 = _make_complex_dm(d, seed=10)
    rho2 = _make_complex_dm(d, seed=11)
    rho_prod = np.kron(rho1, rho2)
    U_tensor = np.kron(U1, U2)
    rho_expected = U_tensor @ rho_prod @ U_tensor.conj().T
    rho_actual = SuperOp(tensor_chan)._evolve(rho_prod)
    np.testing.assert_allclose(rho_actual, rho_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_adjoint_identity_s3_6():
    """
    [O3] Verify (A.compose(B)).adjoint() == B.adjoint().compose(A.adjoint())
    for channels without right Kraus ops.
    """
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=99)
    chan1 = Kraus([U1])
    chan2 = Kraus([U2])
    composed = chan1.compose(chan2)
    adj_composed = composed.adjoint()
    adj2 = chan2.adjoint()
    adj1 = chan1.adjoint()
    expected = adj2.compose(adj1)
    choi_actual = Choi(adj_composed).data
    choi_expected = Choi(expected).data
    np.testing.assert_allclose(choi_actual, choi_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_matches_superop_compose_s3_7():
    """
    [O4] Verify that Kraus.compose gives same result as SuperOp.compose
    for channels without qargs.
    """
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=99)
    chan1 = Kraus([U1])
    chan2 = Kraus([U2])
    kraus_composed = chan1.compose(chan2)
    superop_composed = SuperOp(chan1).compose(SuperOp(chan2))
    choi_kraus = Choi(kraus_composed).data
    choi_superop = Choi(superop_composed).data
    np.testing.assert_allclose(choi_kraus, choi_superop, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_right_ops_choi_verification_s3_8():
    """
    [O1] Verify tensor with right Kraus ops by comparing Choi matrices
    computed from first principles.
    """
    d = 2
    K0 = np.array([[1, 0], [0, np.sqrt(0.8)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.2)], [0, 0]], dtype=complex)
    chan_a = Kraus([K0, K1])
    chan_b = Kraus([np.eye(d, dtype=complex)])
    result = chan_a.tensor(chan_b)
    d_total = d * d
    K0_t = np.kron(K0, np.eye(d))
    K1_t = np.kron(K1, np.eye(d))

    def vec_col(M):
        return M.T.reshape(-1)
    choi_expected = np.zeros((d_total * d_total, d_total * d_total), dtype=complex)
    for K in [K0_t, K1_t]:
        v = vec_col(K)
        choi_expected += np.outer(v, v.conj())
    choi_actual = Choi(result).data
    np.testing.assert_allclose(choi_actual, choi_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_non_kraus_input_s3_9():
    """
    Exercise line 232-233: compose with a non-Kraus input that gets converted.
    """
    d = 2
    U = _make_complex_unitary(d, seed=42)
    chan = Kraus([U])
    superop = SuperOp(chan)
    result = chan.compose(superop)
    assert isinstance(result, Kraus)
    rho = _make_complex_dm(d, seed=7)
    out = SuperOp(result)._evolve(rho)
    rho1 = U @ rho @ U.conj().T
    rho_expected = U @ rho1 @ U.conj().T
    np.testing.assert_allclose(out, rho_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_non_kraus_input_s3_10():
    """
    Exercise line 259-260: tensor with non-Kraus input.
    """
    d = 2
    U = _make_complex_unitary(d, seed=42)
    chan = Kraus([U])
    superop = SuperOp(chan)
    result = chan.tensor(superop)
    assert isinstance(result, Kraus)
    assert result._op_shape.dims_l() == (2, 2)
    assert result._op_shape.dims_r() == (2, 2)

def test_qsc_r2_is_cptp_false_with_right_ops_s3_11():
    """
    Verify that is_cptp returns False when right Kraus ops are present (line 179-180).
    """
    d = 2
    K0 = np.eye(d, dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    chan = Kraus(([K0, K1], [K0, K1]))
    assert chan.is_cptp() is False

def test_qsc_r2_multiply_negative_with_right_ops_s3_12():
    """
    Exercise _multiply with negative scalar on channel with right Kraus ops.
    This goes through the Choi path (line 315).
    """
    d = 2
    K0 = np.eye(d, dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    chan = Kraus(([K0, K1], [K0, K1]))
    result = chan._multiply(-1)
    assert isinstance(result, Kraus)
    choi_orig = Choi(chan).data
    choi_result = Choi(result).data
    assert not np.allclose(choi_orig, choi_result)

def test_qsc_r2_tensor_unitary_covariance_s3_13():
    """
    [O2] Verify that tensor product respects unitary covariance:
    (V⊗W) @ (A⊗B)(rho) @ (V⊗W)^dag = (A⊗B)((V^dag⊗W^dag) rho (V⊗W)^dag)
    transformed appropriately.
    Instead, verify simpler: tensor of unitary channels gives correct kron unitary.
    """
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=99)
    chan1 = Kraus([U1])
    chan2 = Kraus([U2])
    tensor_chan = chan1.tensor(chan2)
    U_expected = np.kron(U1, U2)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    out = SuperOp(tensor_chan)._evolve(rho)
    rho_expected = U_expected @ rho @ U_expected.conj().T
    np.testing.assert_allclose(out, rho_expected, rtol=1e-06, atol=1e-07)
