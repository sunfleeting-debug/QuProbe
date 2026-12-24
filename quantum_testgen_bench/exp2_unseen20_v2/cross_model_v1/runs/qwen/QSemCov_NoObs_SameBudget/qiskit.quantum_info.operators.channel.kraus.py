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

def _complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def test_qsc_noobs_r1_construction_tuple_form_s2_1():
    """Construct Kraus from (left_ops, right_ops) tuple form."""
    U = _complex_unitary(2, seed=42)
    V = _complex_unitary(2, seed=43)
    ch = Kraus(([U], [V]))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], U, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(data[1][0], V, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_is_cptp_true_s2_2():
    """A valid CPTP channel (unitary) should return True."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    assert ch.is_cptp() is True

def test_qsc_noobs_r1_is_cptp_false_non_tp_s2_3():
    """A non-trace-preserving channel should return False."""
    K = 0.5 * np.eye(2, dtype=complex)
    ch = Kraus(K)
    assert ch.is_cptp() is False

def test_qsc_noobs_r1_is_cptp_false_tuple_form_s2_4():
    """A channel with non-None right ops should return False."""
    U = _complex_unitary(2, seed=42)
    V = _complex_unitary(2, seed=43)
    ch = Kraus(([U], [V]))
    assert ch.is_cptp() is False

def test_qsc_noobs_r1_is_cptp_complex_kraus_s2_5():
    """CPTP check with complex Kraus operators (non-Hermitian)."""
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma) * np.exp(1j * np.pi / 5)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    assert ch.is_cptp() is True

def test_qsc_noobs_r1_compose_front_s2_6():
    """compose with front=True should reverse the order."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    composed_front = ch1.compose(ch2, front=True)
    composed_back = ch2.compose(ch1, front=False)
    rho = _complex_dm(2, seed=99)
    np.testing.assert_allclose(Choi(composed_front).data, Choi(composed_back).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_two_channels_s2_7():
    """tensor of two single-qubit channels should produce a 2-qubit channel."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    t_ch = ch1.tensor(ch2)
    U_kron = np.kron(U1, U2)
    ref_ch = Kraus(U_kron)
    np.testing.assert_allclose(Choi(t_ch).data, Choi(ref_ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_output_shape_s2_8():
    """tensor should produce a channel with doubled dimension."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    t_ch = ch1.tensor(ch2)
    assert t_ch.input_dims() == (2, 2)
    assert t_ch.output_dims() == (2, 2)

def test_qsc_noobs_r1_expand_two_channels_s2_9():
    """expand of two single-qubit channels should produce a 2-qubit channel."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    e_ch = ch1.expand(ch2)
    U_kron = np.kron(U2, U1)
    ref_ch = Kraus(U_kron)
    np.testing.assert_allclose(Choi(e_ch).data, Choi(ref_ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_two_channels_s2_10():
    """Adding two channels should produce a valid channel (average)."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    added = ch1._add(ch2)
    choi_sum = Choi(ch1).data + Choi(ch2).data
    np.testing.assert_allclose(Choi(added).data, choi_sum, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sub_two_channels_s2_11():
    """Subtraction of two channels."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    sub = ch1 - ch2
    choi_diff = Choi(ch1).data - Choi(ch2).data
    np.testing.assert_allclose(Choi(sub).data, choi_diff, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_complex_scalar_s2_12():
    """Multiplying by a complex scalar should use Choi representation."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    scaled = ch._multiply(1j)
    expected_choi = 1j * Choi(ch).data
    np.testing.assert_allclose(Choi(scaled).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_negative_scalar_s2_13():
    """Multiplying by a negative scalar should use Choi representation."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    scaled = ch._multiply(-2.0)
    expected_choi = -2.0 * Choi(ch).data
    np.testing.assert_allclose(Choi(scaled).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_non_number_raises_s2_14():
    """_multiply with a non-number should raise QiskitError."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    with pytest.raises(QiskitError, match='other is not a number'):
        ch._multiply('not a number')

def test_qsc_noobs_r1_add_dimension_mismatch_raises_s2_15():
    """_add with mismatched dimensions should raise QiskitError."""
    U2 = _complex_unitary(2, seed=42)
    U3 = _complex_unitary(3, seed=43)
    ch2 = Kraus(U2)
    ch3 = Kraus(U3)
    with pytest.raises(QiskitError):
        ch2._add(ch3)

def test_qsc_noobs_r1_construction_mismatched_dims_raises_s2_16():
    """Constructing Kraus from list with mismatched shapes should raise."""
    K1 = np.eye(2, dtype=complex)
    K2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([K1, K2])

def test_qsc_noobs_r1_evolve_complex_density_matrix_s2_17():
    """_evolve on a complex non-diagonal density matrix."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    rho = _complex_dm(2, seed=99)
    out = ch._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_dimension_mismatch_raises_s2_18():
    """_evolve with wrong input dimension should raise."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    rho3 = _complex_dm(3, seed=99)
    with pytest.raises((IndexError, ValueError, QiskitError)):
        ch._evolve(rho3)

def test_qsc_noobs_r1_data_property_list_form_s2_19():
    """data property for standard Kraus (no right ops) returns list of matrices."""
    K0 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.75)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    data = ch.data
    assert isinstance(data, list)
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(data[1], K1, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_data_property_tuple_form_s2_20():
    """data property for (left, right) Kraus returns tuple."""
    U = _complex_unitary(2, seed=42)
    V = _complex_unitary(2, seed=43)
    ch = Kraus(([U], [V]))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data) == 2

def test_qsc_noobs_r1_adjoint_compose_identity_s2_21():
    """(A.compose(B)).adjoint() should equal B.adjoint().compose(A.adjoint())."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    lhs = ch1.compose(ch2).adjoint()
    rhs = ch2.adjoint().compose(ch1.adjoint())
    rho = _complex_dm(2, seed=99)
    np.testing.assert_allclose(Choi(lhs).data, Choi(rhs).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_expand_consistency_s2_22():
    """tensor(a, b) and expand(b, a) should produce the same channel."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    t = ch1.tensor(ch2)
    e = ch2.expand(ch1)
    np.testing.assert_allclose(Choi(t).data, Choi(e).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_by_one_s2_23():
    """Multiplying by 1 should leave the channel unchanged."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    scaled = ch._multiply(1.0)
    rho = _complex_dm(2, seed=99)
    np.testing.assert_allclose(Choi(scaled).data, Choi(ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_auto_convert_s2_24():
    """compose should auto-convert non-Kraus input to Kraus."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    composed = ch1.compose(U2)
    ref = ch1.compose(Kraus(U2))
    np.testing.assert_allclose(Choi(composed).data, Choi(ref).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_auto_convert_s2_25():
    """tensor should auto-convert non-Kraus input to Kraus."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    t = ch1.tensor(U2)
    ref = ch1.tensor(Kraus(U2))
    np.testing.assert_allclose(Choi(t).data, Choi(ref).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_expand_auto_convert_s2_26():
    """expand should auto-convert non-Kraus input to Kraus."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    e = ch1.expand(U2)
    ref = ch1.expand(Kraus(U2))
    np.testing.assert_allclose(Choi(e).data, Choi(ref).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_three_qubits_s2_27():
    """Tensor product of three single-qubit channels."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    U3 = _complex_unitary(2, seed=44)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    ch3 = Kraus(U3)
    t = ch1.tensor(ch2).tensor(ch3)
    U_kron = np.kron(np.kron(U1, U2), U3)
    ref = Kraus(U_kron)
    np.testing.assert_allclose(Choi(t).data, Choi(ref).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_nonunitary_channels_s2_28():
    """Compose two non-unitary CPTP channels and verify via Choi."""
    gamma1 = 0.3
    K0a = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1a = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    ch_a = Kraus([K0a, K1a])
    gamma2 = 0.5
    K0b = np.array([[1, 0], [0, np.sqrt(1 - gamma2)]], dtype=complex)
    K1b = np.array([[0, np.sqrt(gamma2)], [0, 0]], dtype=complex)
    ch_b = Kraus([K0b, K1b])
    composed = ch_a.compose(ch_b)
    ref = SuperOp(ch_a).compose(SuperOp(ch_b))
    np.testing.assert_allclose(Choi(composed).data, Choi(Kraus(ref)).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_construction_empty_list_raises_s2_29():
    """Constructing Kraus from an empty list should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_qsc_noobs_r1_compose_with_qargs_s2_30():
    """Compose with qargs should work via SuperOp path."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    t = ch1.tensor(ch2)
    composed = t.compose(ch1, qargs=[0])
    ref = SuperOp(t).compose(SuperOp(ch1), qargs=[0])
    np.testing.assert_allclose(Choi(composed).data, Choi(Kraus(ref)).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_by_zero_s2_31():
    """Multiplying by 0 should produce a zero channel."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    scaled = ch._multiply(0.0)
    np.testing.assert_allclose(Choi(scaled).data, np.zeros_like(Choi(ch).data), atol=1e-14)

def test_qsc_noobs_r1_is_matrix_true_s2_32():
    """_is_matrix should return True for 2D arrays."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.ones((3, 4))) is True

def test_qsc_noobs_r1_is_matrix_false_s2_33():
    """_is_matrix should return False for 1D or 3D arrays."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.array([1, 2, 3])) is False
    assert _is_matrix(np.ones((2, 2, 2))) is False

def test_qsc_noobs_r1_tensor_identity_s2_34():
    """Tensoring with identity should produce equivalent channel."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    id_ch = Kraus(np.eye(2, dtype=complex))
    t = ch.tensor(id_ch)
    U_kron = np.kron(U, np.eye(2))
    ref = Kraus(U_kron)
    np.testing.assert_allclose(Choi(t).data, Choi(ref).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_complex_preserves_choi_s2_35():
    """Multiplying by complex scalar c: Choi(c*ch) = c * Choi(ch)."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    c = 0.5 + 0.3j
    scaled = ch._multiply(c)
    expected = c * Choi(ch).data
    np.testing.assert_allclose(Choi(scaled).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_adjoint_of_tensor_s2_36():
    """adjoint(a.tensor(b)) should equal a.adjoint().tensor(b.adjoint())."""
    U1 = _complex_unitary(2, seed=42)
    U2 = _complex_unitary(2, seed=43)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    lhs = ch1.tensor(ch2).adjoint()
    rhs = ch1.adjoint().tensor(ch2.adjoint())
    np.testing.assert_allclose(Choi(lhs).data, Choi(rhs).data, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _complex_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_dm_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def test_qsc_noobs_r1_construction_single_matrix_s3_1():
    """Construct Kraus from a single 2x2 complex unitary; verify Choi equivalence."""
    U = _complex_unitary_s3(2, seed=42)
    ch = Kraus(U)
    rho = _complex_dm_s3(2, seed=99)
    out = ch._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_construction_single_matrix_3d_s3_2():
    """Construct Kraus from a single 3x3 complex unitary; verify Choi equivalence."""
    U = _complex_unitary_s3(3, seed=7)
    ch = Kraus(U)
    rho = _complex_dm_s3(3, seed=13)
    out = ch._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_construction_list_kraus_s3_3():
    """Construct Kraus from a list of two Kraus ops (amplitude damping style)."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    rho = _complex_dm_s3(2, seed=55)
    out = ch._evolve(rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_construction_list_kraus_3d_s3_4():
    """Construct Kraus from a list of three Kraus ops in d=3."""
    rng = np.random.default_rng(123)
    ops = []
    for _ in range(3):
        A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        ops.append(A / np.sqrt(np.linalg.norm(A, 'fro')))
    accum = sum((k.conj().T @ k for k in ops))
    inv_sqrt = np.linalg.cholesky(accum).conj().T
    inv_sqrt_inv = np.linalg.inv(inv_sqrt)
    ops = [k @ inv_sqrt_inv for k in ops]
    ch = Kraus(ops)
    rho = _complex_dm_s3(3, seed=77)
    out = ch._evolve(rho)
    expected = sum((k @ rho @ k.conj().T for k in ops))
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_conjugate_nontrivial_s3_5():
    """conjugate() on a complex channel must produce element-wise conjugated Kraus ops."""
    U = _complex_unitary_s3(2, seed=42)
    ch = Kraus(U)
    conj_ch = ch.conjugate()
    rho = _complex_dm_s3(2, seed=99)
    out = conj_ch._evolve(rho)
    Uc = np.conj(U)
    expected = Uc @ rho @ Uc.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_conjugate_involution_s3_6():
    """conjugate(conjugate(ch)) should recover the original channel action."""
    U = _complex_unitary_s3(2, seed=42)
    ch = Kraus(U)
    ch2 = ch.conjugate().conjugate()
    rho = _complex_dm_s3(2, seed=99)
    np.testing.assert_allclose(ch2._evolve(rho).data, ch._evolve(rho).data, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_complex_unitary(d, seed=42):
    """[I3] Generic complex unitary via QR of complex Ginibre matrix."""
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

def _kraus_action(kraus_ops, rho):
    """Compute channel action: sum_i K_i @ rho @ K_i^dagger."""
    result = np.zeros_like(rho)
    for K in kraus_ops:
        result += K @ rho @ K.conj().T
    return result

def test_qsc_noobs_r2_init_tuple_left_mismatch_dims_s4_1():
    """Cover line 125: tuple input where left Kraus ops have different dimensions."""
    op1 = np.eye(2, dtype=complex)
    op2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([op1, op2], None))

def test_qsc_noobs_r2_init_single_matrix_s4_2():
    """Cover __init__ single matrix input path."""
    U = _make_complex_unitary(2, seed=42)
    ch = Kraus(U)
    choi = Choi(ch).data
    choi_expected = Choi(Kraus([U])).data
    np.testing.assert_allclose(choi, choi_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_tuple_no_right_s4_3():
    """Cover __init__ tuple input with None right."""
    K0 = np.array([[1, 0], [0, 1]], dtype=complex)
    K1 = np.array([[0, 1], [1, 0]], dtype=complex)
    ch = Kraus(([K0, K1], None))
    choi1 = Choi(ch).data
    choi2 = Choi(Kraus([K0, K1])).data
    np.testing.assert_allclose(choi1, choi2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_tuple_with_right_s4_4():
    """Cover __init__ tuple input with right Kraus ops."""
    K = np.array([[1, 0], [0, 1]], dtype=complex)
    R = np.array([[1, 0], [0, -1]], dtype=complex)
    ch = Kraus(([K], [R]))
    assert ch._data[0] is not None
    assert ch._data[1] is not None
    np.testing.assert_allclose(ch._data[0][0], K, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ch._data[1][0], R, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_list_mismatch_dims_s4_5():
    """Cover __init__ list with mismatched dimensions."""
    op1 = np.eye(2, dtype=complex)
    op2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([op1, op2])

def test_qsc_noobs_r2_multiply_negative_s4_6():
    """Test _multiply with negative scalar (goes through Choi path)."""
    K = np.array([[1, 0], [0, 1]], dtype=complex)
    ch = Kraus([K])
    result = ch._multiply(-1.0)
    assert isinstance(result, Kraus)
    choi = Choi(result).data
    choi_id = Choi(ch).data
    np.testing.assert_allclose(choi, -choi_id, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_complex_s4_7():
    """Test _multiply with complex scalar (goes through Choi path)."""
    K = np.array([[1, 0], [0, 1]], dtype=complex)
    ch = Kraus([K])
    result = ch._multiply(1j)
    assert isinstance(result, Kraus)
    choi = Choi(result).data
    choi_id = Choi(ch).data
    np.testing.assert_allclose(choi, 1j * choi_id, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_non_number_raises_s4_8():
    """Test _multiply with non-number raises QiskitError."""
    K = np.eye(2, dtype=complex)
    ch = Kraus([K])
    with pytest.raises(QiskitError, match='other is not a number'):
        ch._multiply('not a number')

def test_qsc_noobs_r2_is_cptp_false_for_non_cptp_s4_9():
    """Test is_cptp returns False for non-CPTP channel."""
    K = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    ch = Kraus([K])
    assert not ch.is_cptp()

def test_qsc_noobs_r2_tensor_quantitative_s4_10():
    """Test tensor product of two channels."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=77)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    result = ch1.tensor(ch2)
    expected = Kraus([np.kron(U1, U2)])
    np.testing.assert_allclose(Choi(result).data, Choi(expected).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_expand_quantitative_s4_11():
    """Test expand of two channels."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=77)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    result = ch1.expand(ch2)
    expected = Kraus([np.kron(U2, U1)])
    np.testing.assert_allclose(Choi(result).data, Choi(expected).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_front_multi_kraus_s4_12():
    """Test compose with front=True and multiple Kraus ops."""
    K1a = np.array([[1, 0], [0, 1]], dtype=complex)
    K1b = np.array([[0, 1], [1, 0]], dtype=complex)
    K2a = np.array([[1, 0], [0, -1]], dtype=complex)
    K2b = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ch1 = Kraus([K1a, K1b])
    ch2 = Kraus([K2a, K2b])
    result = ch1.compose(ch2, front=True)
    expected_ops = [K2a @ K1a, K2a @ K1b, K2b @ K1a, K2b @ K1b]
    expected = Kraus(expected_ops)
    np.testing.assert_allclose(Choi(result).data, Choi(expected).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_data_property_no_right_s4_13():
    """Test data property returns list when no right Kraus ops."""
    K = np.eye(2, dtype=complex)
    ch = Kraus([K])
    data = ch.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], K, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_data_property_with_right_s4_14():
    """Test data property returns tuple when right Kraus ops exist."""
    K = np.eye(2, dtype=complex)
    R = np.array([[1, 0], [0, -1]], dtype=complex)
    ch = Kraus(([K], [R]))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], K, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(data[1][0], R, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_identity_roundtrip_s4_15():
    """[O3] Compose with identity should return equivalent channel."""
    U = _make_complex_unitary(2, seed=42)
    ch = Kraus([U])
    id_ch = Kraus([np.eye(2, dtype=complex)])
    result = id_ch.compose(ch, front=False)
    np.testing.assert_allclose(Choi(result).data, Choi(ch).data, rtol=1e-06, atol=1e-07)
    result2 = ch.compose(id_ch, front=True)
    np.testing.assert_allclose(Choi(result2).data, Choi(ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_inverse_roundtrip_s4_16():
    """[O3] Compose U and U^dag should give identity channel."""
    U = _make_complex_unitary(2, seed=42)
    ch = Kraus([U])
    ch_dag = Kraus([U.conj().T])
    result = ch.compose(ch_dag, front=False)
    id_choi = Choi(Kraus([np.eye(2, dtype=complex)])).data
    np.testing.assert_allclose(Choi(result).data, id_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_add_via_choi_conversion_s4_17():
    """Test __add__ converts non-QuantumChannel to Choi and adds."""
    K = np.array([[1, 0], [0, 1]], dtype=complex)
    ch = Kraus([K])
    choi_data = Choi(ch).data
    result = ch + choi_data
    assert isinstance(result, Kraus)
    choi_result = Choi(result).data
    choi_ch = Choi(ch).data
    np.testing.assert_allclose(choi_result, 2 * choi_ch, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_sub_via_choi_conversion_s4_18():
    """Test __sub__ converts non-QuantumChannel to Choi and subtracts."""
    K = np.array([[1, 0], [0, 1]], dtype=complex)
    ch = Kraus([K])
    choi_data = Choi(ch).data
    result = ch - choi_data
    assert isinstance(result, Kraus)
    choi_result = Choi(result).data
    np.testing.assert_allclose(choi_result, np.zeros_like(choi_result), atol=1e-10)

def test_qsc_noobs_r2_is_matrix_helper_s4_19():
    """Test _is_matrix helper function directly."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.array([1, 2, 3])) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix([[1, 2], [3, 4]]) is True
    assert _is_matrix(5) is False

def test_qsc_noobs_r2_compose_associativity_s4_20():
    """[O3] Test compose associativity: (A o B) o C = A o (B o C)."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=77)
    U3 = _make_complex_unitary(2, seed=123)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    ch3 = Kraus([U3])
    left = ch1.compose(ch2, front=False).compose(ch3, front=False)
    right = ch1.compose(ch2.compose(ch3, front=False), front=False)
    np.testing.assert_allclose(Choi(left).data, Choi(right).data, rtol=1e-06, atol=1e-07)
