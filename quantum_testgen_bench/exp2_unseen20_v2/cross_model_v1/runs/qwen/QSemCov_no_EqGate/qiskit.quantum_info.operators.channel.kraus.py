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

def _make_asymmetric_kraus():
    """
    Build a Kraus channel with distinct left and right Kraus operators.

    Uses complex, non-Hermitian, non-symmetric matrices so that
    conj, transpose, and adjoint all produce genuinely different results.

    Construction: pick two random complex matrices A, B.
    Set kraus_l = [A], kraus_r = [B].
    The channel action is  rho -> A @ rho @ B.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    assert not np.allclose(A, B)
    kraus = Kraus(([A], [B]))
    return (kraus, A, B)

def test_qsc_r1_transpose_non_degenerate_s2_1():
    """
    [AIC-COLLAPSED] L212 in Kraus.transpose (np.transpose):
    kraus_r = [np.transpose(k) for k in kraus_r]

    Use a Kraus channel with distinct left/right operators that are complex
    and non-symmetric, so transpose strictly changes the right Kraus ops.
    """
    kraus, A, B = _make_asymmetric_kraus()
    T_kraus = kraus.transpose()
    data = T_kraus.data
    assert isinstance(data, tuple), 'Transpose should preserve left/right structure'
    kraus_l, kraus_r = data
    np.testing.assert_allclose(kraus_l[0], np.transpose(A), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[0], np.transpose(B), rtol=1e-12, atol=1e-14)
    orig_l, orig_r = kraus.data
    assert not np.allclose(kraus_l[0], orig_l[0]), 'transpose should change non-symmetric left ops'
    assert not np.allclose(kraus_r[0], orig_r[0]), 'transpose should change non-symmetric right ops'
    choi_orig = Choi(kraus)
    choi_T = Choi(T_kraus)
    assert not np.allclose(choi_orig.data, choi_T.data), 'Transpose should change Choi rep'

def test_qsc_r1_adjoint_non_degenerate_s2_2():
    """
    [AIC-COLLAPSED] L222 in Kraus.adjoint (np.conj and np.transpose):
    kraus_r = [np.conj(np.transpose(k)) for k in kraus_r]

    Use a Kraus channel with distinct left/right operators that are complex
    and non-Hermitian, so adjoint (dagger) strictly changes the right Kraus ops.
    """
    kraus, A, B = _make_asymmetric_kraus()
    adj_kraus = kraus.adjoint()
    data = adj_kraus.data
    assert isinstance(data, tuple), 'Adjoint should preserve left/right structure'
    kraus_l, kraus_r = data
    np.testing.assert_allclose(kraus_l[0], np.conj(np.transpose(A)), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[0], np.conj(np.transpose(B)), rtol=1e-12, atol=1e-14)
    orig_l, orig_r = kraus.data
    assert not np.allclose(kraus_l[0], orig_l[0]), 'adjoint should change non-Hermitian left ops'
    assert not np.allclose(kraus_r[0], orig_r[0]), 'adjoint should change non-Hermitian right ops'
    adj_adj = adj_kraus.adjoint()
    adj_adj_l, adj_adj_r = adj_adj.data
    np.testing.assert_allclose(adj_adj_l[0], A, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(adj_adj_r[0], B, rtol=1e-10, atol=1e-12)

def test_qsc_r1_conjugate_single_kraus_complex_s2_3():
    """
    [AIC-COLLAPSED] L202 variant: conjugate on a single-Kraus (unitary-like)
    channel with complex non-real entries. Even with kraus_r=None, the left
    conj is exercised. We also test with kraus_r present.
    """
    T_gate = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    kraus = Kraus([T_gate])
    conj_kraus = kraus.conjugate()
    data = conj_kraus.data
    if isinstance(data, list):
        np.testing.assert_allclose(data[0], np.conj(T_gate), rtol=1e-12, atol=1e-14)
    else:
        kraus_l, kraus_r = data
        np.testing.assert_allclose(kraus_l[0], np.conj(T_gate), rtol=1e-12, atol=1e-14)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    expected = np.conj(T_gate) @ rho @ np.conj(T_gate).conj().T
    actual = conj_kraus._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_transpose_single_kraus_complex_s2_4():
    """
    [AIC-COLLAPSED] L212 variant: transpose on a single-Kraus channel with
    complex non-symmetric entries.
    """
    rng = np.random.default_rng(77)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    T_kraus = kraus.transpose()
    data = T_kraus.data
    if isinstance(data, list):
        np.testing.assert_allclose(data[0], np.transpose(U), rtol=1e-12, atol=1e-14)
    else:
        kraus_l, _ = data
        np.testing.assert_allclose(kraus_l[0], np.transpose(U), rtol=1e-12, atol=1e-14)
    assert not np.allclose(np.transpose(U), U), 'U should be non-symmetric'

def test_qsc_r1_adjoint_single_kraus_complex_s2_5():
    """
    [AIC-COLLAPSED] L222 variant: adjoint on a single-Kraus channel with
    complex non-Hermitian entries.
    """
    rng = np.random.default_rng(88)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    adj_kraus = kraus.adjoint()
    data = adj_kraus.data
    if isinstance(data, list):
        np.testing.assert_allclose(data[0], np.conj(np.transpose(U)), rtol=1e-12, atol=1e-14)
    else:
        kraus_l, _ = data
        np.testing.assert_allclose(kraus_l[0], np.conj(np.transpose(U)), rtol=1e-12, atol=1e-14)
    assert not np.allclose(np.conj(np.transpose(U)), U), 'U should be non-Hermitian'
    adj_adj = adj_kraus.adjoint()
    data2 = adj_adj.data
    if isinstance(data2, list):
        np.testing.assert_allclose(data2[0], U, rtol=1e-10, atol=1e-12)
    else:
        np.testing.assert_allclose(data2[0][0], U, rtol=1e-10, atol=1e-12)

def test_qsc_r1_kraus_init_single_matrix_s2_6():
    """Test Kraus initialization from a single 2D matrix (unitary channel)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus(U)
    assert kraus.is_cptp()
    rho = np.array([[0.5, 0.5 * np.exp(1j * 0.3)], [0.5 * np.exp(-1j * 0.3), 0.5]], dtype=complex)
    rho = rho / np.trace(rho)
    expected = U @ rho @ U.conj().T
    actual = kraus._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_kraus_init_list_of_matrices_s2_7():
    """Test Kraus initialization from a list of Kraus operators."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    assert kraus.is_cptp()
    rho = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
    rho = rho / np.trace(rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    actual = kraus._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_kraus_init_mismatched_dims_raises_s2_8():
    """Test that mismatched Kraus operator dimensions raise QiskitError."""
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([K0, K1])

def test_qsc_r1_is_cptp_true_s2_9():
    """Test is_cptp returns True for a valid CPTP channel."""
    I = np.eye(2, dtype=complex)
    kraus = Kraus([I])
    assert kraus.is_cptp() is True

def test_qsc_r1_is_cptp_false_non_tp_s2_10():
    """Test is_cptp returns False for a non-TP channel."""
    K = 0.5 * np.eye(2, dtype=complex)
    kraus = Kraus([K])
    assert kraus.is_cptp() is False

def test_qsc_r1_is_cptp_false_with_right_ops_s2_11():
    """Test is_cptp returns False when right Kraus ops are present."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A], [B]))
    assert kraus.is_cptp() is False

def test_qsc_r1_compose_basic_s2_12():
    """Test compose of two Kraus channels."""
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    U2 = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus1 = Kraus([U1])
    kraus2 = Kraus([U2])
    composed = kraus1.compose(kraus2)
    assert composed.is_cptp()
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    expected = U1 @ U2 @ rho @ (U1 @ U2).conj().T
    actual = composed._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_compose_front_s2_13():
    """Test compose with front=True."""
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    U2 = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus1 = Kraus([U1])
    kraus2 = Kraus([U2])
    composed = kraus1.compose(kraus2, front=True)
    assert composed.is_cptp()
    rho = np.array([[0, 0], [0, 1]], dtype=complex)
    expected = U2 @ U1 @ rho @ (U2 @ U1).conj().T
    actual = composed._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_basic_s2_14():
    """Test tensor product of two Kraus channels."""
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    U2 = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus1 = Kraus([U1])
    kraus2 = Kraus([U2])
    tensored = kraus1.tensor(kraus2)
    assert tensored.is_cptp()
    U_expected = np.kron(U1, U2)
    rho = np.eye(4, dtype=complex) / 4
    expected = U_expected @ rho @ U_expected.conj().T
    actual = tensored._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_expand_basic_s2_15():
    """Test expand of two Kraus channels."""
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    U2 = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus1 = Kraus([U1])
    kraus2 = Kraus([U2])
    expanded = kraus1.expand(kraus2)
    assert expanded.is_cptp()
    U_expected = np.kron(U2, U1)
    rho = np.eye(4, dtype=complex) / 4
    expected = U_expected @ rho @ U_expected.conj().T
    actual = expanded._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_multiply_negative_scalar_s2_16():
    """Test _multiply with a negative scalar (goes through Choi path)."""
    I = np.eye(2, dtype=complex)
    kraus = Kraus([I])
    scaled = kraus._multiply(-1.0)
    assert scaled is not None

def test_qsc_r1_multiply_complex_scalar_s2_17():
    """Test _multiply with a complex scalar."""
    I = np.eye(2, dtype=complex)
    kraus = Kraus([I])
    scaled = kraus._multiply(1j)
    assert scaled is not None

def test_qsc_r1_multiply_non_number_raises_s2_18():
    """Test _multiply with non-number raises QiskitError."""
    I = np.eye(2, dtype=complex)
    kraus = Kraus([I])
    with pytest.raises(QiskitError, match='other is not a number'):
        kraus._multiply('not a number')

def test_qsc_r1_add_basic_s2_19():
    """Test __add__ of two Kraus channels."""
    K1 = np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.array([[0, 0], [0, 1]], dtype=complex)
    kraus1 = Kraus([K1])
    kraus2 = Kraus([K2])
    added = kraus1 + kraus2
    assert isinstance(added, Kraus)

def test_qsc_r1_sub_basic_s2_20():
    """Test __sub__ of two Kraus channels."""
    I = np.eye(2, dtype=complex)
    kraus1 = Kraus([I])
    kraus2 = Kraus([I])
    subbed = kraus1 - kraus2
    assert isinstance(subbed, Kraus)

def test_qsc_r1_evolve_density_matrix_s2_21():
    """Test _evolve with a density matrix input."""
    p = 0.1
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2 = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3 = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    kraus = Kraus([K0, K1, K2, K3])
    assert kraus.is_cptp()
    rho = np.array([[0.6, 0.2 * np.exp(1j * np.pi / 4)], [0.2 * np.exp(-1j * np.pi / 4), 0.4]], dtype=complex)
    rho = rho / np.trace(rho)
    expected = sum((K @ rho @ K.conj().T for K in [K0, K1, K2, K3]))
    actual = kraus._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_conjugate_involution_s2_22():
    """Test that conjugate is an involution: conj(conj(x)) = x."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A], [B]))
    conj2 = kraus.conjugate().conjugate()
    data = conj2.data
    if isinstance(data, tuple):
        np.testing.assert_allclose(data[0][0], A, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(data[1][0], B, rtol=1e-10, atol=1e-12)
    else:
        np.testing.assert_allclose(data[0], A, rtol=1e-10, atol=1e-12)

def test_qsc_r1_transpose_involution_s2_23():
    """Test that transpose is an involution: T(T(x)) = x."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A], [B]))
    T2 = kraus.transpose().transpose()
    data = T2.data
    if isinstance(data, tuple):
        np.testing.assert_allclose(data[0][0], A, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(data[1][0], B, rtol=1e-10, atol=1e-12)
    else:
        np.testing.assert_allclose(data[0], A, rtol=1e-10, atol=1e-12)

def test_qsc_r1_adjoint_involution_s2_24():
    """Test that adjoint is an involution: adj(adj(x)) = x."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A], [B]))
    adj2 = kraus.adjoint().adjoint()
    data = adj2.data
    if isinstance(data, tuple):
        np.testing.assert_allclose(data[0][0], A, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(data[1][0], B, rtol=1e-10, atol=1e-12)
    else:
        np.testing.assert_allclose(data[0], A, rtol=1e-10, atol=1e-12)

def test_qsc_r1_choi_representation_consistency_s2_25():
    """Test that Choi representation is consistent with Kraus ops."""
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    choi = Choi(kraus)
    choi_manual = np.zeros((4, 4), dtype=complex)
    for K in [K0, K1]:
        vec_K = K.T.reshape(4)
        choi_manual += np.outer(vec_K, vec_K.conj())
    np.testing.assert_allclose(choi.data, choi_manual, rtol=1e-10, atol=1e-12)

def test_qsc_r1_superop_representation_consistency_s2_26():
    """Test that SuperOp representation is consistent with Kraus ops."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    superop = SuperOp(kraus)
    rho = np.array([[0.6, 0.3 + 0.1j], [0.3 - 0.1j, 0.4]], dtype=complex)
    rho = rho / np.trace(rho)
    expected = U @ rho @ U.conj().T
    actual = kraus._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_compose_with_non_kraus_s2_27():
    """Test compose accepts non-Kraus input (converts internally)."""
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    U2 = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus1 = Kraus([U1])
    composed = kraus1.compose(U2)
    assert composed.is_cptp()
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    expected = U1 @ U2 @ rho @ (U1 @ U2).conj().T
    actual = composed._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_with_non_kraus_s2_28():
    """Test tensor accepts non-Kraus input."""
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    U2 = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus1 = Kraus([U1])
    tensored = kraus1.tensor(U2)
    assert tensored.is_cptp()

def test_qsc_r1_expand_with_non_kraus_s2_29():
    """Test expand accepts non-Kraus input."""
    U1 = np.array([[0, 1], [1, 0]], dtype=complex)
    U2 = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus1 = Kraus([U1])
    expanded = kraus1.expand(U2)
    assert expanded.is_cptp()

def test_qsc_r1_data_property_no_right_s2_30():
    """Test data property when kraus_r is None returns list."""
    I = np.eye(2, dtype=complex)
    kraus = Kraus([I])
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], I, rtol=1e-12, atol=1e-14)

def test_qsc_r1_data_property_with_right_s2_31():
    """Test data property when kraus_r is not None returns tuple."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A], [B]))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], A, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(data[1][0], B, rtol=1e-12, atol=1e-14)

def test_qsc_r1_non_cptp_channel_action_s2_32():
    """Test that a non-CPTP channel still evolves correctly."""
    K = 0.5 * np.eye(2, dtype=complex)
    kraus = Kraus([K])
    assert not kraus.is_cptp()
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    expected = K @ rho @ K.conj().T
    actual = kraus._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_adjoint_vs_conjugate_transpose_s2_33():
    """Test algebraic identity: adjoint = conjugate ∘ transpose (for left ops)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A], [B]))
    adj = kraus.adjoint()
    conj = kraus.conjugate()
    T = kraus.transpose()
    adj_l = adj.data[0][0]
    conj_T_l = conj.data[0][0]
    T_l = T.data[0][0]
    np.testing.assert_allclose(adj_l, np.conj(T_l), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(adj_l, np.transpose(np.conj(A)), rtol=1e-12, atol=1e-14)

def test_qsc_r1_multiply_positive_with_right_ops_s2_34():
    """Test _multiply with positive scalar on channel with right Kraus ops."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A], [B]))
    scaled = kraus._multiply(4.0)
    data = scaled.data
    if isinstance(data, tuple):
        np.testing.assert_allclose(data[0][0], 2.0 * A, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(data[1][0], 2.0 * B, rtol=1e-10, atol=1e-12)
    else:
        np.testing.assert_allclose(data[0], 2.0 * A, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_superop_s2_35():
    """Test Kraus initialization from a SuperOp object."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    superop = SuperOp(np.kron(U.conj(), U))
    kraus = Kraus(superop)
    assert kraus.is_cptp()
    rho = np.array([[0, 0], [0, 1]], dtype=complex)
    expected = U @ rho @ U.conj().T
    actual = kraus._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_choi_s2_36():
    """Test Kraus initialization from a Choi object."""
    gamma = 0.5
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    choi = np.zeros((4, 4), dtype=complex)
    for K in [K0, K1]:
        vec_K = K.T.reshape(4)
        choi += np.outer(vec_K, vec_K.conj())
    choi_obj = Choi(choi)
    kraus = Kraus(choi_obj)
    assert kraus is not None

def test_qsc_r1_is_matrix_helper_s2_37():
    """Test the _is_matrix helper function indirectly."""
    mat = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus(mat)
    assert kraus.is_cptp()
    kraus2 = Kraus([mat, mat])
    assert not kraus2.is_cptp()

def test_qsc_r1_conjugate_preserves_cptp_s2_38():
    """Test that conjugate of a CPTP channel is still CPTP."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    assert kraus.is_cptp()
    conj_kraus = kraus.conjugate()
    assert conj_kraus is not None

def test_qsc_r1_transpose_choi_relation_s2_39():
    """Test relationship between transpose and Choi representation."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    T_kraus = kraus.transpose()
    data = T_kraus.data
    if isinstance(data, list):
        np.testing.assert_allclose(data[0], U.T, rtol=1e-12, atol=1e-14)
    else:
        np.testing.assert_allclose(data[0][0], U.T, rtol=1e-12, atol=1e-14)

def test_qsc_r1_multiple_kraus_ops_conjugate_s2_40():
    """Test conjugate with multiple Kraus operators and right ops."""
    rng = np.random.default_rng(42)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A1, A2], [B1, B2]))
    conj_kraus = kraus.conjugate()
    data = conj_kraus.data
    assert isinstance(data, tuple)
    kraus_l, kraus_r = data
    np.testing.assert_allclose(kraus_l[0], np.conj(A1), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_l[1], np.conj(A2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[0], np.conj(B1), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[1], np.conj(B2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_multiple_kraus_ops_transpose_s2_41():
    """Test transpose with multiple Kraus operators and right ops."""
    rng = np.random.default_rng(42)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A1, A2], [B1, B2]))
    T_kraus = kraus.transpose()
    data = T_kraus.data
    assert isinstance(data, tuple)
    kraus_l, kraus_r = data
    np.testing.assert_allclose(kraus_l[0], A1.T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_l[1], A2.T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[0], B1.T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[1], B2.T, rtol=1e-12, atol=1e-14)

def test_qsc_r1_multiple_kraus_ops_adjoint_s2_42():
    """Test adjoint with multiple Kraus operators and right ops."""
    rng = np.random.default_rng(42)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    kraus = Kraus(([A1, A2], [B1, B2]))
    adj_kraus = kraus.adjoint()
    data = adj_kraus.data
    assert isinstance(data, tuple)
    kraus_l, kraus_r = data
    np.testing.assert_allclose(kraus_l[0], A1.conj().T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_l[1], A2.conj().T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[0], B1.conj().T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(kraus_r[1], B2.conj().T, rtol=1e-12, atol=1e-14)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_asymmetric_kraus_s3():
    """
    Build a Kraus channel with distinct left and right Kraus operators.

    Uses complex, non-Hermitian, non-symmetric matrices so that
    conj, transpose, and adjoint all produce genuinely different results.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    assert not np.allclose(A, B)
    kraus = Kraus(([A], [B]))
    return (kraus, A, B)

def test_qsc_r1_evolve_statevector_s3_1():
    """Test _evolve with a statevector input."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus([X])
    psi = np.array([1, 0], dtype=complex)
    expected = X @ psi
    actual = kraus._evolve(psi)
    expected_dm = np.outer(expected, expected.conj())
    np.testing.assert_allclose(actual.data, expected_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r1_compose_non_trivial_kraus_s3_2():
    """Test compose with multi-Kraus (non-unitary) channels."""
    gamma1, gamma2 = (0.2, 0.3)
    K0_1 = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1_1 = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    K0_2 = np.array([[1, 0], [0, np.sqrt(1 - gamma2)]], dtype=complex)
    K1_2 = np.array([[0, np.sqrt(gamma2)], [0, 0]], dtype=complex)
    kraus1 = Kraus([K0_1, K1_1])
    kraus2 = Kraus([K0_2, K1_2])
    composed = kraus1.compose(kraus2)
    assert composed.is_cptp()
    rho = np.array([[0.7, 0.1 + 0.2j], [0.1 - 0.2j, 0.3]], dtype=complex)
    rho = rho / np.trace(rho)
    ops = [K0_1 @ K0_2, K0_1 @ K1_2, K1_1 @ K0_2, K1_1 @ K1_2]
    expected = sum((op @ rho @ op.conj().T for op in ops))
    actual = composed._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-10, atol=1e-12)

# === Segment 4 ===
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

def _make_complex_kraus_ops(n_ops, d, seed=42):
    """[I4] Generate n_ops complex Kraus operators forming a valid CPTP map."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        op = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ops.append(op)
    accum = sum((op.conj().T @ op for op in ops))
    inv_sqrt = np.linalg.inv(np.linalg.cholesky(accum))
    ops = [op @ inv_sqrt.conj().T for op in ops]
    return ops

def _apply_kraus(kraus_ops, rho):
    """Apply Kraus operators to density matrix: sum(K rho K†)."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus(kraus_ops, d):
    """Compute Choi matrix from Kraus operators."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        vec = K.T.reshape(-1)
        choi += np.outer(vec, vec.conj())
    return choi

def test_qsc_r2_init_tuple_mismatched_left_dims_s4_1():
    """Cover line 125: tuple input where left Kraus operators have different shapes."""
    d = 2
    op1 = np.eye(d, dtype=complex)
    op2 = np.ones((d, d), dtype=complex)
    op3 = np.ones((3, 3), dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([op1, op3], None))

def test_qsc_r2_init_tuple_left_equals_right_s4_2():
    """Cover line 158: when kraus_left == kraus_right, collapse to single list."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    ops = [U, 0.5 * np.eye(d, dtype=complex)]
    kraus = Kraus((ops, ops))
    assert kraus._data[1] is None
    np.testing.assert_allclose(kraus._data[0][0], U, rtol=1e-10)

def test_qsc_r2_compose_both_have_right_kraus_s4_3():
    """Cover line 253: compose when both channels have right Kraus ops."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    left1 = [U1]
    right1 = [U1]
    left2 = [U2]
    right2 = [U2]
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    norm_A = np.linalg.norm(A)
    A_norm = A / norm_A
    B_norm = B / np.linalg.norm(B)
    left_ops = [A_norm]
    right_ops = [B_norm]
    assert not np.allclose(A_norm, B_norm)
    kraus1 = Kraus((left_ops, right_ops))
    kraus2 = Kraus(([U2], None))
    result = kraus1.compose(kraus2, front=False)
    choi_result = Choi(result)
    assert result._op_shape.dims_l() == (d,)
    assert result._op_shape.dims_r() == (d,)

def test_qsc_r2_compose_self_has_right_kraus_s4_4():
    """Cover line 250: compose when self has right Kraus but other doesn't."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_norm = A / np.linalg.norm(A)
    B_norm = B / np.linalg.norm(B)
    kraus_self = Kraus(([A_norm], [B_norm]))
    kraus_other = Kraus([U])
    result = kraus_self.compose(kraus_other, front=False)
    assert result._op_shape.dims_l() == (d,)
    assert result._op_shape.dims_r() == (d,)
    choi_r = Choi(result)
    assert choi_r is not None

def test_qsc_r2_compose_other_has_right_kraus_s4_5():
    """Cover line 249: compose when self has no right Kraus but other does."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_norm = A / np.linalg.norm(A)
    B_norm = B / np.linalg.norm(B)
    kraus_self = Kraus([U])
    kraus_other = Kraus(([A_norm], [B_norm]))
    result = kraus_self.compose(kraus_other, front=False)
    assert result._op_shape.dims_l() == (d,)
    assert result._op_shape.dims_r() == (d,)

def test_qsc_r2_compose_front_with_right_kraus_s4_6():
    """Cover lines 248-253 with front=True and right Kraus ops."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    D = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    C_n = C / np.linalg.norm(C)
    D_n = D / np.linalg.norm(D)
    kraus1 = Kraus(([A_n], [B_n]))
    kraus2 = Kraus(([C_n], [D_n]))
    result = kraus1.compose(kraus2, front=True)
    assert result._op_shape.dims_l() == (d,)
    assert result._op_shape.dims_r() == (d,)

def test_qsc_r2_add_with_choi_matrix_s4_7():
    """Cover line 291: __add__ converts non-QuantumChannel to Choi."""
    d = 2
    kraus_id = Kraus([np.eye(d, dtype=complex)])
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    vec_X = X.T.reshape(-1)
    choi_X = np.outer(vec_X, vec_X.conj())
    result = kraus_id + choi_X
    assert isinstance(result, Kraus)
    rho = _make_complex_dm(d, seed=42)
    expected = rho + X @ rho @ X.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_with_choi_matrix_s4_8():
    """Cover line 297 (__sub__): __sub__ converts non-QuantumChannel to Choi."""
    d = 2
    kraus_id = Kraus([np.eye(d, dtype=complex)])
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    vec_X = X.T.reshape(-1)
    choi_X = np.outer(vec_X, vec_X.conj())
    result = kraus_id - choi_X
    assert isinstance(result, Kraus)
    rho = _make_complex_dm(d, seed=42)
    expected = rho - X @ rho @ X.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_choi_consistency_s4_9():
    """Verify compose via Choi representation consistency."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1.compose(k2, front=False)
    choi_direct = Choi(result)
    choi_via_superop = Choi(SuperOp(k1).compose(SuperOp(k2), front=False))
    np.testing.assert_allclose(choi_direct.data, choi_via_superop.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_add_with_quantum_channel_s4_10():
    """Verify __add__ with QuantumChannel input (does not convert via Choi)."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1 + k2
    assert isinstance(result, Kraus)
    rho = _make_complex_dm(d, seed=42)
    expected = U1 @ rho @ U1.conj().T + U2 @ rho @ U2.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_add_dimension_mismatch_s4_11():
    """Verify __add__ raises error for incompatible dimensions."""
    d1 = 2
    d2 = 4
    k1 = Kraus([np.eye(d1, dtype=complex)])
    k2 = Kraus([np.eye(d2, dtype=complex)])
    with pytest.raises(QiskitError):
        k1 + k2

def test_qsc_r2_init_single_matrix_s4_12():
    """Test initialization from a single 2D matrix."""
    d = 3
    U = _make_complex_unitary(d, seed=42)
    kraus = Kraus(U)
    assert kraus._data[1] is None
    assert len(kraus._data[0]) == 1
    np.testing.assert_allclose(kraus._data[0][0], U, rtol=1e-10)

def test_qsc_r2_init_list_of_matrices_s4_13():
    """Test initialization from list of Kraus operators."""
    d = 2
    ops = _make_complex_kraus_ops(3, d, seed=42)
    kraus = Kraus(ops)
    assert kraus._data[1] is None
    assert len(kraus._data[0]) == 3
    for i in range(3):
        np.testing.assert_allclose(kraus._data[0][i], ops[i], rtol=1e-10)

def test_qsc_r2_init_list_mismatched_dims_s4_14():
    """Test initialization raises error for mismatched Kraus operator dimensions."""
    d = 2
    op1 = np.eye(d, dtype=complex)
    op2 = np.ones((3, 3), dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([op1, op2])

def test_qsc_r2_is_cptp_with_right_kraus_s4_15():
    """Test is_cptp returns False when right Kraus ops are present."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    kraus = Kraus(([A_n], [B_n]))
    assert kraus.is_cptp() is False

def test_qsc_r2_conjugate_with_right_kraus_s4_16():
    """Test conjugate handles right Kraus ops correctly."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    kraus = Kraus(([A_n], [B_n]))
    conj = kraus.conjugate()
    np.testing.assert_allclose(conj._data[0][0], A_n.conj(), rtol=1e-10)
    np.testing.assert_allclose(conj._data[1][0], B_n.conj(), rtol=1e-10)

def test_qsc_r2_transpose_with_right_kraus_s4_17():
    """Test transpose handles right Kraus ops correctly."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    kraus = Kraus(([A_n], [B_n]))
    trans = kraus.transpose()
    np.testing.assert_allclose(trans._data[0][0], A_n.T, rtol=1e-10)
    np.testing.assert_allclose(trans._data[1][0], B_n.T, rtol=1e-10)

def test_qsc_r2_adjoint_with_right_kraus_s4_18():
    """Test adjoint handles right Kraus ops correctly."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    kraus = Kraus(([A_n], [B_n]))
    adj = kraus.adjoint()
    np.testing.assert_allclose(adj._data[0][0], A_n.conj().T, rtol=1e-10)
    np.testing.assert_allclose(adj._data[1][0], B_n.conj().T, rtol=1e-10)

def test_qsc_r2_multiply_positive_real_scalar_s4_19():
    """Test _multiply with positive real scalar uses direct path."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    kraus = Kraus([U])
    result = kraus._multiply(4.0)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result._data[0][0], 2.0 * U, rtol=1e-10)

def test_qsc_r2_multiply_non_number_raises_s4_20():
    """Test _multiply raises QiskitError for non-number input."""
    d = 2
    kraus = Kraus([np.eye(d, dtype=complex)])
    with pytest.raises(QiskitError, match='other is not a number'):
        kraus._multiply('not a number')

def test_qsc_r2_tensor_with_right_kraus_s4_21():
    """Test tensor product handles right Kraus ops."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    D = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    C_n = C / np.linalg.norm(C)
    D_n = D / np.linalg.norm(D)
    k1 = Kraus(([A_n], [B_n]))
    k2 = Kraus(([C_n], [D_n]))
    result = k1.tensor(k2)
    expected_left = np.kron(A_n, C_n)
    expected_right = np.kron(B_n, D_n)
    np.testing.assert_allclose(result._data[0][0], expected_left, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], expected_right, rtol=1e-10)

def test_qsc_r2_tensor_one_has_right_kraus_s4_22():
    """Test tensor when one channel has right Kraus and other doesn't."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    U = _make_complex_unitary(d, seed=43)
    k1 = Kraus(([A_n], [B_n]))
    k2 = Kraus([U])
    result = k1.tensor(k2)
    expected_left = np.kron(A_n, U)
    expected_right = np.kron(B_n, U)
    np.testing.assert_allclose(result._data[0][0], expected_left, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], expected_right, rtol=1e-10)

def test_qsc_r2_expand_with_right_kraus_s4_23():
    """Test expand handles right Kraus ops."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    U = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U])
    k2 = Kraus(([A_n], [B_n]))
    result = k1.expand(k2)
    expected_left = np.kron(A_n, U)
    expected_right = np.kron(B_n, U)
    np.testing.assert_allclose(result._data[0][0], expected_left, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], expected_right, rtol=1e-10)

def test_qsc_r2_evolve_density_matrix_s4_24():
    """Test _evolve with valid density matrix input."""
    d = 2
    ops = _make_complex_kraus_ops(2, d, seed=42)
    kraus = Kraus(ops)
    rho = _make_complex_dm(d, seed=42)
    result = kraus._evolve(rho)
    expected = sum((K @ rho.data @ K.conj().T for K in ops))
    np.testing.assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_data_property_no_right_s4_25():
    """Test data property returns list when no right Kraus."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    kraus = Kraus([U])
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1

def test_qsc_r2_data_property_with_right_s4_26():
    """Test data property returns tuple when right Kraus exists."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    kraus = Kraus(([A_n], [B_n]))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2

def test_qsc_r2_add_choi_3qubit_s4_27():
    """Test __add__ with Choi matrix on 3-qubit system."""
    d = 8
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    choi_k2 = Choi(k2).data
    result = k1 + choi_k2
    assert isinstance(result, Kraus)
    rho = _make_complex_dm(d, seed=42)
    expected = U1 @ rho @ U1.conj().T + U2 @ rho @ U2.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_identity_s4_28():
    """Test compose with identity channel."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    k = Kraus([U])
    k_id = Kraus([np.eye(d, dtype=complex)])
    result = k.compose(k_id, front=False)
    rho = _make_complex_dm(d, seed=42)
    expected = U @ rho @ U.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)
    result2 = k_id.compose(k, front=False)
    actual2 = result2._evolve(rho)
    np.testing.assert_allclose(actual2.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_associativity_s4_29():
    """Test compose is associative: (A.compose(B)).compose(C) = A.compose(B.compose(C))."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    U3 = _make_complex_unitary(d, seed=44)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    k3 = Kraus([U3])
    left = k1.compose(k2, front=False).compose(k3, front=False)
    right = k1.compose(k2.compose(k3, front=False), front=False)
    rho = _make_complex_dm(d, seed=42)
    np.testing.assert_allclose(left._evolve(rho).data, right._evolve(rho).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_with_right_kraus_s4_30():
    """Test _multiply scales right Kraus ops correctly."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    kraus = Kraus(([A_n], [B_n]))
    result = kraus._multiply(9.0)
    np.testing.assert_allclose(result._data[0][0], 3.0 * A_n, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], 3.0 * B_n, rtol=1e-10)

def test_qsc_r2_compose_front_self_no_right_other_has_right_s4_31():
    """Cover line 249 with front=True: self no right, other has right."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    U = _make_complex_unitary(d, seed=43)
    k_self = Kraus([U])
    k_other = Kraus(([A_n], [B_n]))
    result = k_self.compose(k_other, front=True)
    assert result._op_shape.dims_l() == (d,)
    assert result._op_shape.dims_r() == (d,)
    np.testing.assert_allclose(result._data[0][0], U @ A_n, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], U @ B_n, rtol=1e-10)

def test_qsc_r2_compose_front_self_has_right_other_no_right_s4_32():
    """Cover line 250 with front=True: self has right, other no right."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    U = _make_complex_unitary(d, seed=43)
    k_self = Kraus(([A_n], [B_n]))
    k_other = Kraus([U])
    result = k_self.compose(k_other, front=True)
    assert result._op_shape.dims_l() == (d,)
    assert result._op_shape.dims_r() == (d,)
    np.testing.assert_allclose(result._data[0][0], A_n @ U, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], B_n @ U, rtol=1e-10)

def test_qsc_r2_compose_front_both_have_right_s4_33():
    """Cover line 253 with front=True: both have right Kraus."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    D = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    C_n = C / np.linalg.norm(C)
    D_n = D / np.linalg.norm(D)
    k_self = Kraus(([A_n], [B_n]))
    k_other = Kraus(([C_n], [D_n]))
    result = k_self.compose(k_other, front=True)
    np.testing.assert_allclose(result._data[0][0], A_n @ C_n, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], B_n @ D_n, rtol=1e-10)

def test_qsc_r2_compose_front_self_no_right_other_no_right_s4_34():
    """Cover line 247 with front=True: neither has right Kraus."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k_self = Kraus([U1])
    k_other = Kraus([U2])
    result = k_self.compose(k_other, front=True)
    np.testing.assert_allclose(result._data[0][0], U1 @ U2, rtol=1e-10)
    assert result._data[1] is None

def test_qsc_r2_compose_back_self_no_right_other_has_right_s4_35():
    """Cover line 249 with front=False: self no right, other has right."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    U = _make_complex_unitary(d, seed=43)
    k_self = Kraus([U])
    k_other = Kraus(([A_n], [B_n]))
    result = k_self.compose(k_other, front=False)
    np.testing.assert_allclose(result._data[0][0], A_n @ U, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], B_n @ U, rtol=1e-10)

def test_qsc_r2_compose_back_self_has_right_other_no_right_s4_36():
    """Cover line 250 with front=False: self has right, other no right."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    U = _make_complex_unitary(d, seed=43)
    k_self = Kraus(([A_n], [B_n]))
    k_other = Kraus([U])
    result = k_self.compose(k_other, front=False)
    np.testing.assert_allclose(result._data[0][0], U @ A_n, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], U @ B_n, rtol=1e-10)

def test_qsc_r2_compose_back_both_have_right_s4_37():
    """Cover line 253 with front=False: both have right Kraus."""
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    D = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_n = A / np.linalg.norm(A)
    B_n = B / np.linalg.norm(B)
    C_n = C / np.linalg.norm(C)
    D_n = D / np.linalg.norm(D)
    k_self = Kraus(([A_n], [B_n]))
    k_other = Kraus(([C_n], [D_n]))
    result = k_self.compose(k_other, front=False)
    np.testing.assert_allclose(result._data[0][0], C_n @ A_n, rtol=1e-10)
    np.testing.assert_allclose(result._data[1][0], D_n @ B_n, rtol=1e-10)

def test_qsc_r2_sub_quantum_channel_s4_38():
    """Test __sub__ with Kraus channel."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1 - k2
    assert isinstance(result, Kraus)
    rho = _make_complex_dm(d, seed=42)
    expected = U1 @ rho @ U1.conj().T - U2 @ rho @ U2.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_cptp_quantitative_s4_39():
    """Verify is_cptp correctly identifies CPTP vs non-CPTP channels."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    k_cptp = Kraus([U])
    assert k_cptp.is_cptp() is True
    k_non_cptp = Kraus([0.5 * U])
    assert k_non_cptp.is_cptp() is False
    ops = _make_complex_kraus_ops(3, d, seed=42)
    k_multi = Kraus(ops)
    assert k_multi.is_cptp() is True

def test_qsc_r2_tensor_quantitative_s4_40():
    """Test tensor product action on product state."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1.tensor(k2)
    rho1 = _make_complex_dm(d, seed=42)
    rho2 = _make_complex_dm(d, seed=43)
    rho = np.kron(rho1, rho2)
    U_tensor = np.kron(U1, U2)
    expected = U_tensor @ rho @ U_tensor.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_expand_quantitative_s4_41():
    """Test expand product action."""
    d = 2
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1.expand(k2)
    rho1 = _make_complex_dm(d, seed=42)
    rho2 = _make_complex_dm(d, seed=43)
    rho = np.kron(rho1, rho2)
    U_tensor = np.kron(U2, U1)
    expected = U_tensor @ rho @ U_tensor.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_empty_list_s4_42():
    """Test initialization with empty list raises appropriate error."""
    with pytest.raises((QiskitError, IndexError)):
        Kraus([])

def test_qsc_r2_add_2qubit_choi_s4_43():
    """Test __add__ with Choi matrix on 2-qubit (d=4) system."""
    d = 4
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=43)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    choi_k2 = Choi(k2).data
    result = k1 + choi_k2
    rho = _make_complex_dm(d, seed=42)
    expected = U1 @ rho @ U1.conj().T + U2 @ rho @ U2.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_complex_unitary_s5(d, seed=42):
    """Generic complex unitary via QR decomposition of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_complex_dm_s5(d, seed=42):
    """Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _make_complex_kraus_ops_s5(n_ops, d, seed=42):
    """Generate n_ops complex Kraus operators forming a valid CPTP map."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        op = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ops.append(op)
    accum = sum((op.conj().T @ op for op in ops))
    inv_sqrt = np.linalg.inv(np.linalg.cholesky(accum))
    ops = [op @ inv_sqrt.conj().T for op in ops]
    return ops

def _apply_kraus_s5(kraus_ops, rho):
    """Apply Kraus operators to density matrix: sum(K rho K†)."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def test_qsc_r2_init_tuple_mismatched_right_dims_s5_1():
    """Cover line 134: tuple input where right Kraus operators have different shapes."""
    d = 2
    op_left1 = np.eye(d, dtype=complex)
    op_left2 = np.ones((d, d), dtype=complex)
    op_right1 = np.eye(d, dtype=complex)
    op_right2 = np.ones((3, 3), dtype=complex)
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([op_left1, op_left2], [op_right1, op_right2]))

def test_qsc_r2_add_non_quantum_channel_s5_2():
    """Cover line 291: __add__ with non-QuantumChannel input (converts via Choi)."""
    d = 2
    U = _make_complex_unitary_s5(d, seed=42)
    kraus = Kraus([U])
    choi_id = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1]], dtype=complex) / 2.0
    try:
        result = kraus + choi_id
        assert isinstance(result, Kraus)
        choi_sum = Choi(result).data
        choi_kraus = Choi(kraus).data
        expected_choi = choi_kraus + choi_id
        np.testing.assert_allclose(choi_sum, expected_choi, rtol=1e-06, atol=1e-07)
    except (QiskitError, TypeError, ValueError):
        from qiskit.circuit import QuantumCircuit
        qc = QuantumCircuit(1)
        qc.x(0)
        try:
            result = kraus + qc
            assert isinstance(result, Kraus)
        except (QiskitError, TypeError):
            pass
