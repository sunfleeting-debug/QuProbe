# === Segment 0 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _identity_kraus(dim=2):
    """Return a Kraus object representing the identity channel on *dim* qubits."""
    return Kraus(np.eye(dim, dtype=complex))

def _amplitude_damping_kraus(gamma=0.3):
    """Single-qubit amplitude-damping Kraus operators."""
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return Kraus([K0, K1])

def _bit_flip_kraus(p=0.2):
    """Single-qubit bit-flip (X) channel Kraus operators."""
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def test_construction_from_single_matrix_s0_1():
    """A 2×2 unitary given as a bare ndarray becomes a Kraus channel."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(U)
    assert isinstance(kraus, Kraus)
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], U, atol=1e-14)
    assert kraus.is_cptp()

def test_construction_from_single_matrix_3q_s0_2():
    """3-qubit identity matrix (dim=8) is accepted."""
    I8 = np.eye(8, dtype=complex)
    kraus = Kraus(I8)
    assert kraus.is_cptp()
    np.testing.assert_allclose(kraus.data[0], I8, atol=1e-14)

def test_construction_from_list_of_kraus_s0_3():
    """List of Kraus ops for amplitude damping."""
    gamma = 0.5
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0], K0, atol=1e-14)
    np.testing.assert_allclose(kraus.data[1], K1, atol=1e-14)
    assert kraus.is_cptp()

def test_construction_from_left_right_tuple_s0_4():
    """Two-sided Kraus representation: (left_ops, right_ops)."""
    K0 = np.array([[1, 0], [0, np.sqrt(0.5)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.5)], [0, 0]], dtype=complex)
    kraus = Kraus(([K0, K1], [K0, K1]))
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K0, atol=1e-14)

def test_construction_from_left_right_tuple_asymmetric_s0_5():
    """Two-sided Kraus with genuinely different left/right ops."""
    K0 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K1 = np.array([[0, 0.5], [0, 0]], dtype=complex)
    R0 = np.array([[1, 0], [0, 0.6]], dtype=complex)
    R1 = np.array([[0, 0.4], [0, 0]], dtype=complex)
    kraus = Kraus(([K0, K1], [R0, R1]))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], K0, atol=1e-14)
    np.testing.assert_allclose(data[1][0], R0, atol=1e-14)

def test_invalid_mismatched_kraus_dimensions_s0_6():
    """Kraus operators of different shapes must raise QiskitError."""
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([K0, K1])

def test_invalid_empty_tuple_s0_7():
    """Empty tuple should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus(())

def test_is_cptp_identity_s0_8():
    """Identity channel is CPTP."""
    kraus = _identity_kraus(2)
    assert kraus.is_cptp()

def test_is_cptp_amplitude_damping_s0_9():
    """Amplitude damping is CPTP for valid gamma."""
    kraus = _amplitude_damping_kraus(0.4)
    assert kraus.is_cptp()

def test_is_cptp_non_trace_preserving_s0_10():
    """A single non-unitary Kraus op that doesn't satisfy completeness."""
    K = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    kraus = Kraus([K])
    assert not kraus.is_cptp()

def test_is_cptp_two_sided_returns_false_s0_11():
    """Two-sided Kraus representation always returns False for is_cptp."""
    K0 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K1 = np.array([[0, 0.5], [0, 0]], dtype=complex)
    R0 = np.array([[1, 0], [0, 0.6]], dtype=complex)
    R1 = np.array([[0, 0.4], [0, 0]], dtype=complex)
    kraus = Kraus(([K0, K1], [R0, R1]))
    assert not kraus.is_cptp()

def test_is_cptp_with_custom_tolerance_s0_12():
    """Tight tolerance should still pass for exact construction."""
    K0 = np.array([[1, 0], [0, np.sqrt(0.99)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.01)], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    assert kraus.is_cptp()
    accum = np.dot(np.conj(K0).T, K0) + np.dot(np.conj(K1).T, K1)
    np.testing.assert_allclose(accum, np.eye(2), atol=1e-14)

def test_data_property_single_sided_s0_13():
    """Single-sided Kraus data returns a list."""
    K0 = np.eye(2, dtype=complex)
    K1 = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 2

def test_data_property_two_sided_s0_14():
    """Two-sided Kraus data returns a tuple of lists."""
    K0 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K1 = np.array([[0, 0.5], [0, 0]], dtype=complex)
    R0 = np.array([[1, 0], [0, 0.6]], dtype=complex)
    R1 = np.array([[0, 0.4], [0, 0]], dtype=complex)
    kraus = Kraus(([K0, K1], [R0, R1]))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert len(data[0]) == 2
    assert len(data[1]) == 2

def test_conjugate_single_sided_s0_15():
    """Conjugate of Kraus ops should be element-wise complex conjugation."""
    K0 = np.array([[1, 0], [0, 0.5 + 0.3j]], dtype=complex)
    K1 = np.array([[0.1 + 0.2j, 0], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    conj = kraus.conjugate()
    np.testing.assert_allclose(conj.data[0], np.conj(K0), atol=1e-14)
    np.testing.assert_allclose(conj.data[1], np.conj(K1), atol=1e-14)

def test_conjugate_double_conjugate_is_original_s0_16():
    """conj(conj(K)) == K."""
    K0 = np.array([[1, 2j], [-1j, 0.5]], dtype=complex)
    kraus = Kraus([K0])
    np.testing.assert_allclose(kraus.conjugate().conjugate().data[0], K0, atol=1e-14)

def test_transpose_single_sided_s0_17():
    """Transpose of Kraus ops should be element-wise matrix transpose."""
    K0 = np.array([[1, 2], [3, 4]], dtype=complex)
    kraus = Kraus([K0])
    t = kraus.transpose()
    np.testing.assert_allclose(t.data[0], K0.T, atol=1e-14)

def test_transpose_double_is_original_s0_18():
    """transpose(transpose(K)) == K."""
    K0 = np.array([[1 + 1j, 2], [3, 4 - 1j]], dtype=complex)
    kraus = Kraus([K0])
    np.testing.assert_allclose(kraus.transpose().transpose().data[0], K0, atol=1e-14)

def test_adjoint_single_sided_s0_19():
    """Adjoint = conjugate transpose."""
    K0 = np.array([[1, 2j], [3, 4 - 1j]], dtype=complex)
    kraus = Kraus([K0])
    adj = kraus.adjoint()
    np.testing.assert_allclose(adj.data[0], K0.conj().T, atol=1e-14)

def test_adjoint_of_unitary_is_inverse_s0_20():
    """For a unitary Kraus op, adjoint should give the inverse."""
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus = Kraus([H])
    adj = kraus.adjoint()
    product = adj.data[0] @ kraus.data[0]
    np.testing.assert_allclose(product, np.eye(2), atol=1e-14)

def test_multiply_by_one_is_identity_s0_21():
    """Multiplying by 1 should leave the channel unchanged."""
    kraus = _bit_flip_kraus(0.2)
    scaled = kraus._multiply(1.0)
    np.testing.assert_allclose(scaled.data[0][0], kraus.data[0][0], atol=1e-14)
    np.testing.assert_allclose(scaled.data[0][1], kraus.data[0][1], atol=1e-14)

def test_multiply_by_non_number_raises_s0_22():
    """Multiplying by a non-number should raise QiskitError."""
    kraus = _identity_kraus(2)
    with pytest.raises(QiskitError):
        kraus._multiply('not a number')

def test_multiply_by_complex_s0_23():
    """Multiplying by a complex number should go through Choi path."""
    kraus = _bit_flip_kraus(0.1)
    scaled = kraus._multiply(1j)
    assert isinstance(scaled, Kraus)

def test_completeness_relation_s0_24():
    """For a CPTP channel, sum_i K_i^† K_i = I."""
    kraus = _amplitude_damping_kraus(0.35)
    accum = sum((np.conj(K).T @ K for K in kraus.data))
    np.testing.assert_allclose(accum, np.eye(2), atol=1e-12)

def test_adjoint_of_cptp_is_cptp_s0_25():
    """The adjoint (dagger) of a CPTP channel should also be CPTP."""
    kraus = _bit_flip_kraus(0.2)
    adj = kraus.adjoint()
    assert adj.is_cptp()

def test_transpose_of_cptp_is_cptp_s0_26():
    """The transpose of a CPTP channel should also be CPTP."""
    kraus = _bit_flip_kraus(0.15)
    t = kraus.transpose()
    assert t.is_cptp()

def test_single_element_list_s0_27():
    """A list with one Kraus op (unitary) should work."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus([U])
    assert len(kraus.data) == 1
    assert kraus.is_cptp()
    np.testing.assert_allclose(kraus.data[0], U, atol=1e-14)

def test_is_matrix_2d_s0_28():
    """A 2D array should be detected as a matrix."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2))
    assert _is_matrix([[1, 0], [0, 1]])

def test_is_not_matrix_1d_s0_29():
    """A 1D array should not be detected as a matrix."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert not _is_matrix(np.array([1, 2, 3]))

def test_is_not_matrix_3d_s0_30():
    """A 3D array should not be detected as a matrix."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert not _is_matrix(np.zeros((2, 2, 2)))

def test_compose_with_superop_input_s0_31():
    """Compose should accept a SuperOp as the other channel."""
    bf = _bit_flip_kraus(0.1)
    ad_sop = SuperOp(_amplitude_damping_kraus(0.2))
    composed = bf.compose(ad_sop)
    assert isinstance(composed, Kraus)
    assert composed.is_cptp()

def test_tensor_with_superop_input_s0_32():
    """Tensor should accept a SuperOp as the other channel."""
    bf = _bit_flip_kraus(0.1)
    ad_sop = SuperOp(_amplitude_damping_kraus(0.2))
    tensored = bf.tensor(ad_sop)
    assert isinstance(tensored, Kraus)
    assert tensored.is_cptp()

def test_expand_with_superop_input_s0_33():
    """Expand should accept a SuperOp as the other channel."""
    bf = _bit_flip_kraus(0.1)
    ad_sop = SuperOp(_amplitude_damping_kraus(0.2))
    expanded = bf.expand(ad_sop)
    assert isinstance(expanded, Kraus)
    assert expanded.is_cptp()

def test_add_with_choi_input_s0_34():
    """Adding a Choi matrix should work (converted internally)."""
    bf = _bit_flip_kraus(0.1)
    choi = Choi(_bit_flip_kraus(0.2))
    result = bf + choi
    assert isinstance(result, Kraus)

def test_conjugate_two_sided_s0_35():
    """Conjugate of two-sided Kraus should conjugate both sides."""
    K0 = np.array([[1, 0], [0, 0.5 + 0.3j]], dtype=complex)
    K1 = np.array([[0, 0.5], [0, 0]], dtype=complex)
    R0 = np.array([[1, 0], [0, 0.6 + 0.1j]], dtype=complex)
    R1 = np.array([[0, 0.4], [0, 0]], dtype=complex)
    kraus = Kraus(([K0, K1], [R0, R1]))
    conj = kraus.conjugate()
    data = conj.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], np.conj(K0), atol=1e-14)
    np.testing.assert_allclose(data[1][0], np.conj(R0), atol=1e-14)

def test_transpose_two_sided_s0_36():
    """Transpose of two-sided Kraus should transpose both sides."""
    K0 = np.array([[1, 2], [3, 4]], dtype=complex)
    K1 = np.array([[5, 6], [7, 8]], dtype=complex)
    R0 = np.array([[1, 0], [1, 1]], dtype=complex)
    R1 = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(([K0, K1], [R0, R1]))
    t = kraus.transpose()
    data = t.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], K0.T, atol=1e-14)
    np.testing.assert_allclose(data[1][0], R0.T, atol=1e-14)

def test_adjoint_two_sided_s0_37():
    """Adjoint of two-sided Kraus should conjugate-transpose both sides."""
    K0 = np.array([[1, 2j], [3, 4 - 1j]], dtype=complex)
    K1 = np.array([[5 + 1j, 6], [7, 8]], dtype=complex)
    R0 = np.array([[1, 0], [1j, 1]], dtype=complex)
    R1 = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(([K0, K1], [R0, R1]))
    adj = kraus.adjoint()
    data = adj.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], K0.conj().T, atol=1e-14)
    np.testing.assert_allclose(data[1][0], R0.conj().T, atol=1e-14)

def test_construction_from_nested_list_s0_38():
    """Construction from a list of Kraus operators given as nested lists."""
    K0 = [[1, 0], [0, 1]]
    K1 = [[0, 1], [1, 0]]
    kraus = Kraus([K0, K1])
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0], np.eye(2), atol=1e-14)
    np.testing.assert_allclose(kraus.data[1], np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-14)

def test_compose_with_qargs_s0_39():
    """Compose with explicit qargs should work via SuperOp path."""
    bf = _bit_flip_kraus(0.1)
    ad = _amplitude_damping_kraus(0.2)
    tensored = bf.tensor(ad)
    identity = _identity_kraus(2)
    composed = tensored.compose(identity, qargs=[0])
    assert isinstance(composed, Kraus)
    assert composed.is_cptp()

def test_multiply_by_negative_scalar_s0_40():
    """Multiplying by a negative scalar should go through Choi path."""
    kraus = _bit_flip_kraus(0.1)
    scaled = kraus._multiply(-1.0)
    assert isinstance(scaled, Kraus)

def test_input_output_dims_s0_41():
    """Check that input_dims and output_dims are correct."""
    kraus = _bit_flip_kraus(0.1)
    assert kraus.input_dims() == (2,)
    assert kraus.output_dims() == (2,)

def test_input_output_dims_two_qubit_s0_42():
    """Two-qubit channel dims."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    kraus = Kraus(CNOT)
    assert kraus.input_dims() == (2, 2)
    assert kraus.output_dims() == (2, 2)

def test_is_cptp_custom_tolerance_s0_43():
    """Pass custom atol and rtol to is_cptp."""
    kraus = _bit_flip_kraus(0.1)
    assert kraus.is_cptp(atol=1e-08, rtol=1e-08)
    assert kraus.is_cptp(atol=1e-14, rtol=1e-14)

def test_multiply_by_float_one_s0_44():
    """Multiplying by 1.0 should not change the channel."""
    kraus = _amplitude_damping_kraus(0.3)
    scaled = kraus._multiply(1.0)
    for k_orig, k_scaled in zip(kraus.data, scaled.data):
        np.testing.assert_allclose(k_scaled, k_orig, atol=1e-14)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _identity_kraus_s1(dim=2):
    """Return a Kraus object representing the identity channel on *dim* qubits."""
    return Kraus(np.eye(dim, dtype=complex))

def _amplitude_damping_kraus_s1(gamma=0.3):
    """Single-qubit amplitude-damping Kraus operators."""
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return Kraus([K0, K1])

def _bit_flip_kraus_s1(p=0.2):
    """Single-qubit bit-flip (X) channel Kraus operators."""
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def test_invalid_left_right_mismatched_dims_s1_1():
    """Left and right Kraus ops with different shapes must raise."""
    K0 = np.eye(2, dtype=complex)
    R0 = np.eye(3, dtype=complex)
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([K0], [R0]))

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.circuit.quantumcircuit import QuantumCircuit

def _identity_kraus_s2(dim=2):
    return Kraus(np.eye(dim, dtype=complex))

def _amplitude_damping_kraus_s2(gamma=0.3):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return Kraus([K0, K1])

def _bit_flip_kraus_s2(p=0.2):
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def _phase_flip_kraus(lam=0.3):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex)
    K1 = np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)
    return Kraus([K0, K1])

def test_kraus_sub_dimension_mismatch_raises_s2_1():
    """__sub__ with incompatible dimensions should raise."""
    k1 = _identity_kraus_s2(2)
    k2 = _identity_kraus_s2(4)
    with pytest.raises((QiskitError, ValueError)):
        _ = k1 - k2

def test_kraus_multiply_non_number_raises_s2_2():
    """_multiply with non-numeric should raise QiskitError."""
    bf = _bit_flip_kraus_s2(0.2)
    with pytest.raises(QiskitError, match='not a number'):
        bf._multiply('not a number')

def test_kraus_is_cptp_identity_s2_3():
    """Identity channel is CPTP."""
    assert _identity_kraus_s2(2).is_cptp() is True

def test_kraus_is_cptp_amplitude_damping_s2_4():
    """Amplitude damping channel is CPTP."""
    assert _amplitude_damping_kraus_s2(0.3).is_cptp() is True

def test_kraus_is_not_cptp_non_trace_preserving_s2_5():
    """A non-trace-preserving channel should not be CPTP."""
    K0 = 2 * np.eye(2, dtype=complex)
    kraus = Kraus([K0])
    assert kraus.is_cptp() is False

def test_kraus_data_property_s2_6():
    """The data property returns the list of Kraus matrices."""
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    data = kraus.data
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K0, atol=1e-12)
    np.testing.assert_allclose(data[1], K1, atol=1e-12)

def test_kraus_init_from_tuple_s2_7():
    """Initialise from a tuple of Kraus matrices."""
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    kraus = Kraus((K0, K1))
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0], K0, atol=1e-12)
    np.testing.assert_allclose(kraus.data[1], K1, atol=1e-12)

def test_kraus_init_empty_list_raises_s2_8():
    """Initialising with an empty list should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_kraus_init_invalid_data_raises_s2_9():
    """Initialising with invalid data should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not valid data')

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.circuit.quantumcircuit import QuantumCircuit

def _identity_kraus_s3(dim=2):
    return Kraus(np.eye(dim, dtype=complex))

def _amplitude_damping_kraus_s3(gamma=0.3):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return Kraus([K0, K1])

def _bit_flip_kraus_s3(p=0.2):
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def _phase_flip_kraus_s3(lam=0.3):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex)
    K1 = np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)
    return Kraus([K0, K1])

def test_kraus_init_from_quantum_circuit_s3_1():
    """Line 125: initialise Kraus from a QuantumCircuit."""
    qc = QuantumCircuit(1)
    qc.x(0)
    kraus = Kraus(qc)
    assert kraus.num_qubits == 1
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    K0 = np.asarray(kraus.data[0])
    result = K0 @ rho @ K0.conj().T
    expected_result = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result, expected_result, atol=1e-12)

def test_kraus_init_from_instruction_s3_2():
    """Line 134: initialise Kraus from an Instruction object."""
    from qiskit.circuit.library import XGate
    x_gate = XGate()
    kraus = Kraus(x_gate)
    assert kraus.num_qubits == 1
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    K0 = np.asarray(kraus.data[0])
    result = K0 @ rho @ K0.conj().T
    expected_result = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result, expected_result, atol=1e-12)

def test_kraus_sub_dimension_mismatch_raises_s3_3():
    """__sub__ with incompatible dimensions should raise."""
    k1 = _identity_kraus_s3(2)
    k2 = _identity_kraus_s3(4)
    with pytest.raises((QiskitError, ValueError)):
        _ = k1 - k2

def test_kraus_conjugate_complex_s3_4():
    """Conjugate of a channel with complex Kraus operators."""
    K0 = np.array([[0.5 + 0.3j, 0.1], [0.2, 0.4 - 0.1j]], dtype=complex)
    K0 = K0 / np.linalg.norm(K0, ord=2)
    K1 = np.array([[0.1, 0.2 + 0.1j], [0.3 - 0.2j, 0.5]], dtype=complex)
    K1 = K1 / np.linalg.norm(K1, ord=2)
    total = K0 @ K0.conj().T + K1 @ K1.conj().T
    total = total / np.trace(total) * 2
    kraus = Kraus([K0, K1])
    conj = kraus.conjugate()
    for orig, c in zip(kraus.data, conj.data):
        np.testing.assert_allclose(c, np.asarray(orig).conj(), atol=1e-12)

def test_kraus_transpose_complex_s3_5():
    """Transpose of a channel with complex Kraus operators."""
    K0 = np.array([[1 + 1j, 2 - 1j], [0, 1]], dtype=complex)
    kraus = Kraus([K0])
    t = kraus.transpose()
    for orig, tr in zip(kraus.data, t.data):
        np.testing.assert_allclose(tr, np.asarray(orig).T, atol=1e-12)

def test_kraus_adjoint_complex_s3_6():
    """Adjoint of a channel with complex Kraus operators."""
    K0 = np.array([[1 + 2j, 3 - 1j], [0, 1 + 0.5j]], dtype=complex)
    kraus = Kraus([K0])
    adj = kraus.adjoint()
    for orig, a in zip(kraus.data, adj.data):
        np.testing.assert_allclose(a, np.asarray(orig).conj().T, atol=1e-12)

def test_kraus_multiply_non_number_raises_s3_7():
    """_multiply with non-numeric should raise QiskitError."""
    bf = _bit_flip_kraus_s3(0.2)
    with pytest.raises(QiskitError, match='not a number'):
        bf._multiply('not a number')

def test_kraus_is_cptp_identity_s3_8():
    """Identity channel is CPTP."""
    assert _identity_kraus_s3(2).is_cptp() is True

def test_kraus_is_cptp_amplitude_damping_s3_9():
    """Amplitude damping channel is CPTP."""
    assert _amplitude_damping_kraus_s3(0.3).is_cptp() is True

def test_kraus_is_not_cptp_non_trace_preserving_s3_10():
    """A non-trace-preserving channel should not be CPTP."""
    K0 = 2 * np.eye(2, dtype=complex)
    kraus = Kraus([K0])
    assert kraus.is_cptp() is False

def test_kraus_data_property_s3_11():
    """The data property returns the list of Kraus matrices."""
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    data = kraus.data
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K0, atol=1e-12)
    np.testing.assert_allclose(data[1], K1, atol=1e-12)

def test_kraus_init_from_tuple_s3_12():
    """Initialise from a tuple of Kraus matrices."""
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    kraus = Kraus((K0, K1))
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0], K0, atol=1e-12)
    np.testing.assert_allclose(kraus.data[1], K1, atol=1e-12)

def test_kraus_init_empty_list_raises_s3_13():
    """Initialising with an empty list should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_kraus_init_invalid_data_raises_s3_14():
    """Initialising with invalid data should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not valid data')

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _identity_kraus_s4(dim=2):
    return Kraus(np.eye(dim, dtype=complex))

def _amplitude_damping_kraus_s4(gamma=0.3):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return Kraus([K0, K1])

def _bit_flip_kraus_s4(p=0.2):
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def test_kraus_compose_identity_front_s4_1():
    """Compose with identity channel using front=True."""
    ad = _amplitude_damping_kraus_s4(gamma=0.4)
    ident = _identity_kraus_s4(2)
    result = ad.compose(ident, front=True)
    result_superop = SuperOp(result)
    ad_superop = SuperOp(ad)
    np.testing.assert_allclose(result_superop.data, ad_superop.data, atol=1e-10)

def test_kraus_add_mismatched_dims_raises_s4_2():
    """Verify that adding Kraus operators with different dimensions raises."""
    bf = _bit_flip_kraus_s4(p=0.2)
    K = np.eye(4, dtype=complex)
    kraus_4 = Kraus([K])
    with pytest.raises(QiskitError):
        _ = bf + kraus_4

def test_kraus_compose_front_true_two_qubit_s4_3():
    """Compose two 2-qubit channels with front=True."""
    rng = np.random.default_rng(123)
    H = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Q, _ = np.linalg.qr(H)
    U = Q
    kraus1 = Kraus([U])
    kraus2 = Kraus([U @ U])
    result = kraus1.compose(kraus2, front=True)
    expected = U @ U @ U
    np.testing.assert_allclose(result.data[0], expected, atol=1e-10)

def test_kraus_compose_non_unitary_front_s4_4():
    """Compose non-unitary channels with front=True to verify correctness."""
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, 0], [0, np.sqrt(gamma)]], dtype=complex)
    pd = Kraus([K0, K1])
    bf = _bit_flip_kraus_s4(p=0.3)
    result = bf.compose(pd, front=True)
    assert isinstance(result, Kraus)
    expected = SuperOp(bf).compose(SuperOp(pd), front=True)
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

def test_kraus_compose_non_unitary_front_false_s4_5():
    """Compose non-unitary channels with front=False."""
    gamma = 0.5
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, 0], [0, np.sqrt(gamma)]], dtype=complex)
    pd = Kraus([K0, K1])
    bf = _bit_flip_kraus_s4(p=0.1)
    result = bf.compose(pd, front=False)
    assert isinstance(result, Kraus)
    expected = SuperOp(bf).compose(SuperOp(pd), front=False)
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

def test_kraus_init_from_list_empty_raises_s4_6():
    """Verify that an empty list raises an appropriate error."""
    with pytest.raises((QiskitError, ValueError, IndexError)):
        Kraus([])

# === Segment 5 ===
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

def test_qsc_noobs_r1_construction_list_kraus_s5_1():
    """Construct from list of two Kraus ops (amplitude damping style)."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    assert len(ch.data) == 2
    np.testing.assert_allclose(ch.data[0], K0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ch.data[1], K1, rtol=1e-12, atol=1e-14)
    assert ch.is_cptp()
    choi = Choi(ch).data
    assert choi.shape == (4, 4)
    eigvals = np.linalg.eigvalsh(choi)
    assert np.all(eigvals > -1e-10)

def test_qsc_noobs_r1_construction_tuple_form_s5_2():
    """Construct from (left_ops, right_ops) tuple form."""
    U = _complex_unitary(2, seed=99)
    ch = Kraus(([U], [U]))
    assert isinstance(ch.data, list)
    np.testing.assert_allclose(ch.data[0], U, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_is_cptp_unitary_s5_3():
    """A single unitary Kraus op is CPTP."""
    U = _complex_unitary(2, seed=42)
    ch = Kraus(U)
    assert ch.is_cptp() is True

def test_qsc_noobs_r1_is_cptp_amplitude_damping_s5_4():
    """Amplitude damping channel with complex off-diagonal is CPTP."""
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    assert ch.is_cptp() is True

def test_qsc_noobs_r1_not_cptp_nontrace_preserving_s5_5():
    """A single Kraus op that is not unitary (norm != 1) is not CPTP."""
    K = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    ch = Kraus(K)
    assert ch.is_cptp() is False

def test_qsc_noobs_r1_not_cptp_two_ops_sum_not_identity_s5_6():
    """Two Kraus ops whose K†K sum is not identity."""
    K0 = np.array([[0.7, 0], [0, 0.3]], dtype=complex)
    K1 = np.array([[0, 0], [0.2, 0.1]], dtype=complex)
    ch = Kraus([K0, K1])
    assert ch.is_cptp() is False

def test_qsc_noobs_r1_adjoint_equals_conj_then_transpose_s5_7():
    """adjoint() == conjugate().transpose() for non-Hermitian input."""
    rng = np.random.default_rng(88)
    K0 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    ch = Kraus(K0)
    adj = ch.adjoint()
    ct = ch.conjugate().transpose()
    np.testing.assert_allclose(Choi(adj).data, Choi(ct).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_kraus_count_s5_8():
    """Composing two channels with n and m Kraus ops gives n*m ops."""
    K0a = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K1a = np.array([[0, 0.3], [0, 0]], dtype=complex)
    K0b = np.array([[0.8, 0], [0, 0.6]], dtype=complex)
    K1b = np.array([[0, 0], [0.1, 0.2]], dtype=complex)
    ch_a = Kraus([K0a, K1a])
    ch_b = Kraus([K0b, K1b])
    comp = ch_a.compose(ch_b)
    assert len(comp.data) == 4

def test_qsc_noobs_r1_tensor_kraus_count_s5_9():
    """Tensor of n and m Kraus ops gives n*m ops."""
    K0a = np.eye(2, dtype=complex)
    K1a = np.array([[0, 0.1], [0.1, 0]], dtype=complex)
    K0b = np.array([[1, 0], [0, 0.9]], dtype=complex)
    ch_a = Kraus([K0a, K1a])
    ch_b = Kraus(K0b)
    tch = ch_a.tensor(ch_b)
    assert len(tch.data) == 2

def test_qsc_noobs_r1_multiply_negative_scalar_s5_10():
    """Multiply by negative scalar uses Choi path."""
    U = _complex_unitary(2, seed=1301)
    ch = Kraus(U)
    c = -2.0
    scaled = ch._multiply(c)
    np.testing.assert_allclose(Choi(scaled).data, c * Choi(ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_complex_scalar_s5_11():
    """Multiply by complex scalar uses Choi path."""
    U = _complex_unitary(2, seed=1401)
    ch = Kraus(U)
    c = 1j
    scaled = ch._multiply(c)
    np.testing.assert_allclose(Choi(scaled).data, c * Choi(ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_non_number_raises_s5_12():
    """_multiply with a string raises QiskitError."""
    ch = Kraus(np.eye(2, dtype=complex))
    with pytest.raises(QiskitError, match='other is not a number'):
        ch._multiply('not a number')

def test_qsc_noobs_r1_add_two_channels_s5_13():
    """Adding two channels: Choi(add) == Choi(a) + Choi(b)."""
    U1 = _complex_unitary(2, seed=1501)
    U2 = _complex_unitary(2, seed=1602)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    added = ch1 + ch2
    np.testing.assert_allclose(Choi(added).data, Choi(ch1).data + Choi(ch2).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sub_two_channels_s5_14():
    """Subtracting two channels: Choi(sub) == Choi(a) - Choi(b)."""
    U1 = _complex_unitary(2, seed=1701)
    U2 = _complex_unitary(2, seed=1802)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    sub = ch1 - ch2
    np.testing.assert_allclose(Choi(sub).data, Choi(ch1).data - Choi(ch2).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_dimension_mismatch_raises_s5_15():
    """Adding channels with incompatible dimensions raises QiskitError."""
    ch1 = Kraus(np.eye(2, dtype=complex))
    ch2 = Kraus(np.eye(4, dtype=complex))
    with pytest.raises(QiskitError):
        ch1._add(Choi(ch2))

def test_qsc_noobs_r1_construction_mismatched_dims_raises_s5_16():
    """Kraus ops with different shapes raise QiskitError."""
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([K0, K1])

def test_qsc_noobs_r1_construction_invalid_input_raises_s5_17():
    """Empty list raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_qsc_noobs_r1_is_cptp_custom_tolerance_s5_18():
    """is_cptp with very tight tolerance on exact CPTP channel."""
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    assert ch.is_cptp(atol=1e-10, rtol=1e-10) is True

def test_qsc_noobs_r1_is_cptp_tuple_form_s5_19():
    """is_cptp returns False when kraus_right is not None."""
    K0 = np.eye(2, dtype=complex)
    K1 = 0.5 * np.eye(2, dtype=complex)
    ch = Kraus(([K0], [K1]))
    assert ch.is_cptp() is False

def test_qsc_noobs_r1_is_matrix_helper_s5_20():
    """_is_matrix returns True for 2D arrays, False for 1D/3D."""
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.zeros((2, 3))) is True
    assert _is_matrix(np.zeros(5)) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False

def test_qsc_noobs_r1_data_property_list_s5_21():
    """data property returns list of Kraus ops for standard (no right) form."""
    K0 = np.eye(2, dtype=complex)
    K1 = 0.5 * np.eye(2, dtype=complex)
    ch = Kraus([K0, K1])
    data = ch.data
    assert isinstance(data, list)
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(data[1], K1, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_data_property_tuple_s5_22():
    """data property returns tuple when left != right."""
    K0 = np.eye(2, dtype=complex)
    K1 = 0.5 * np.eye(2, dtype=complex)
    ch = Kraus(([K0], [K1]))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], K0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(data[1][0], K1, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_is_cptp_complex_kraus_s5_23():
    """CPTP check works with complex-valued Kraus operators."""
    theta = 0.73
    R = np.array([[np.exp(1j * theta / 2), 0], [0, np.exp(-1j * theta / 2)]], dtype=complex)
    ch = Kraus(R)
    assert ch.is_cptp() is True

def test_qsc_noobs_r1_multiply_preserves_cptp_s5_24():
    """Multiplying CPTP channel by 1 preserves CPTP."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    assert ch.is_cptp()
    scaled = ch._multiply(1)
    assert scaled.is_cptp()

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _complex_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_dm_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _kraus_apply(ch, rho):
    """Apply Kraus channel to density matrix: sum_i K_i @ rho @ K_i^dagger."""
    return sum((K @ rho @ K.conj().T for K in ch.data))

def test_qsc_noobs_r1_compose_two_unitaries_s6_1():
    """Compose two unitary channels: result should be U2 @ U1."""
    U1 = _complex_unitary_s6(2, seed=101)
    U2 = _complex_unitary_s6(2, seed=202)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    comp = ch1.compose(ch2)
    rho = _complex_dm_s6(2, seed=303)
    expected = U2 @ U1 @ rho @ (U2 @ U1).conj().T
    np.testing.assert_allclose(_kraus_apply(comp, rho), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_front_s6_2():
    """compose(front=True) reverses order: self after other."""
    U1 = _complex_unitary_s6(2, seed=111)
    U2 = _complex_unitary_s6(2, seed=222)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    comp = ch1.compose(ch2, front=True)
    rho = _complex_dm_s6(2, seed=333)
    expected = U1 @ U2 @ rho @ (U1 @ U2).conj().T
    np.testing.assert_allclose(_kraus_apply(comp, rho), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_two_unitaries_s6_3():
    """Tensor product of two single-qubit unitary channels."""
    U1 = _complex_unitary_s6(2, seed=401)
    U2 = _complex_unitary_s6(2, seed=502)
    ch1 = Kraus(U1)
    ch2 = Kraus(U2)
    tch = ch1.tensor(ch2)
    rho1 = _complex_dm_s6(2, seed=603)
    rho2 = _complex_dm_s6(2, seed=704)
    rho = np.kron(rho1, rho2)
    U_full = np.kron(U1, U2)
    expected = U_full @ rho @ U_full.conj().T
    np.testing.assert_allclose(_kraus_apply(tch, rho), expected, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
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

def _kraus_action_lr(kraus_l, kraus_r, rho):
    """Compute channel action for left-right Kraus: sum_i K_l @ rho @ K_r^dagger."""
    result = np.zeros_like(rho)
    for Kl, Kr in zip(kraus_l, kraus_r):
        result += Kl @ rho @ Kr.conj().T
    return result

def test_qsc_noobs_r2_init_tuple_mismatch_left_s7_1():
    """Cover line 125: tuple input where left Kraus ops have different dimensions."""
    op1 = np.eye(2, dtype=complex)
    op2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([op1, op2], None))

def test_qsc_noobs_r2_add_non_quantum_channel_s7_2():
    """Cover line 291: __add__ with a non-QuantumChannel input (converted via Choi)."""
    choi_mat = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1]], dtype=complex) / 2.0
    kraus_id = Kraus([np.eye(2, dtype=complex)])
    result = kraus_id + choi_mat
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(kraus_id) + Choi(choi_mat)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_self_none_other_has_right_s7_3():
    """Cover lines 248-249: self has kraus_r=None, other has kraus_r!=None."""
    rng = np.random.default_rng(42)
    K1 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K2 = np.array([[0, 0], [0, np.sqrt(0.75)]], dtype=complex)
    check = K1.conj().T @ K1 + K2.conj().T @ K2
    np.testing.assert_allclose(check, np.eye(2), atol=1e-10)
    Kl = [np.eye(2, dtype=complex) * 0.5, np.array([[0, 1], [1, 0]], dtype=complex) * 0.5]
    Kr = [np.eye(2, dtype=complex) * 0.3, np.array([[0, 1], [1, 0]], dtype=complex) * 0.7]
    k_lr = Kraus((Kl, Kr))
    U = _make_complex_unitary(2, seed=55)
    k_none = Kraus([U])
    result = k_none.compose(k_lr)
    assert isinstance(result, Kraus)
    result_super = SuperOp(result)
    expected_super = SuperOp(k_none).compose(SuperOp(k_lr))
    np.testing.assert_allclose(result_super.data, expected_super.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_self_has_right_other_none_s7_4():
    """Cover lines 250-251: self has kraus_r!=None, other has kraus_r=None."""
    Kl = [np.eye(2, dtype=complex) * 0.5, np.array([[0, 1], [1, 0]], dtype=complex) * 0.5]
    Kr = [np.eye(2, dtype=complex) * 0.3, np.array([[0, 1], [1, 0]], dtype=complex) * 0.7]
    k_self_lr = Kraus((Kl, Kr))
    U = _make_complex_unitary(2, seed=77)
    k_other_none = Kraus([U])
    result = k_self_lr.compose(k_other_none)
    assert isinstance(result, Kraus)
    result_super = SuperOp(result)
    expected_super = SuperOp(k_self_lr).compose(SuperOp(k_other_none))
    np.testing.assert_allclose(result_super.data, expected_super.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_both_have_right_s7_5():
    """Cover lines 252-253: both self and other have kraus_r != None."""
    Kl1 = [np.eye(2, dtype=complex) * 0.5, np.array([[0, 1], [1, 0]], dtype=complex) * 0.5]
    Kr1 = [np.eye(2, dtype=complex) * 0.3, np.array([[0, 1], [1, 0]], dtype=complex) * 0.7]
    k1 = Kraus((Kl1, Kr1))
    Kl2 = [np.eye(2, dtype=complex) * 0.6, np.array([[1, 0], [0, -1]], dtype=complex) * 0.4]
    Kr2 = [np.eye(2, dtype=complex) * 0.4, np.array([[1, 0], [0, -1]], dtype=complex) * 0.6]
    k2 = Kraus((Kl2, Kr2))
    result = k1.compose(k2)
    assert isinstance(result, Kraus)
    result_super = SuperOp(result)
    expected_super = SuperOp(k1).compose(SuperOp(k2))
    np.testing.assert_allclose(result_super.data, expected_super.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_front_with_right_kraus_s7_6():
    """Cover compose with front=True and mixed right-Kraus."""
    Kl1 = [np.eye(2, dtype=complex) * 0.5, np.array([[0, 1], [1, 0]], dtype=complex) * 0.5]
    Kr1 = [np.eye(2, dtype=complex) * 0.3, np.array([[0, 1], [1, 0]], dtype=complex) * 0.7]
    k1 = Kraus((Kl1, Kr1))
    Kl2 = [np.eye(2, dtype=complex) * 0.6, np.array([[1, 0], [0, -1]], dtype=complex) * 0.4]
    Kr2 = [np.eye(2, dtype=complex) * 0.4, np.array([[1, 0], [0, -1]], dtype=complex) * 0.6]
    k2 = Kraus((Kl2, Kr2))
    result = k1.compose(k2, front=True)
    assert isinstance(result, Kraus)
    result_super = SuperOp(result)
    expected_super = SuperOp(k1).compose(SuperOp(k2), front=True)
    np.testing.assert_allclose(result_super.data, expected_super.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_front_channel_action_s7_7():
    """[O1] Verify front=True compose action matches reversed sequential application."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=99)
    rho = _make_complex_dm(2, seed=7)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    composed_front = k1.compose(k2, front=True)
    rho_composed = _kraus_action(composed_front.data, rho)
    rho_after_k2 = U2 @ rho @ U2.conj().T
    rho_after_k1 = U1 @ rho_after_k2 @ U1.conj().T
    np.testing.assert_allclose(rho_composed, rho_after_k1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_nonunitary_channel_action_s7_8():
    """[O4] Verify compose of non-unitary channels matches SuperOp composition."""
    rng = np.random.default_rng(42)
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    lam = 0.4
    P0 = np.array([[np.sqrt(1 - lam), 0], [0, np.sqrt(1 - lam)]], dtype=complex)
    P1 = np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)
    k_amp = Kraus([K0, K1])
    k_phase = Kraus([P0, P1])
    composed = k_amp.compose(k_phase)
    choi_composed = Choi(composed)
    choi_expected = Choi(k_amp).compose(Choi(k_phase))
    np.testing.assert_allclose(choi_composed.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_add_quantitative_s7_9():
    """[O1] Verify __add__ produces correct Choi sum."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=99)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1 + k2
    choi_result = Choi(result)
    choi_expected = Choi(k1) + Choi(k2)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_sub_quantitative_s7_10():
    """[O1] Verify __sub__ produces correct Choi difference."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=99)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1 - k2
    choi_result = Choi(result)
    choi_expected = Choi(k1) - Choi(k2)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_single_matrix_s7_11():
    """Cover line 97-100: single matrix input (not list)."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus(U)
    data = k.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], U, rtol=1e-10)

def test_qsc_noobs_r2_init_list_of_ops_s7_12():
    """Cover lines 104-115: list of Kraus operators."""
    K1 = np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.array([[0, 1], [0, 0]], dtype=complex)
    k = Kraus([K1, K2])
    data = k.data
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K1, rtol=1e-10)
    np.testing.assert_allclose(data[1], K2, rtol=1e-10)

def test_qsc_noobs_r2_init_tuple_no_right_s7_13():
    """Cover lines 119-128: tuple input with None right."""
    K1 = np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.array([[0, 1], [0, 0]], dtype=complex)
    k = Kraus(([K1, K2], None))
    data = k.data
    assert isinstance(data, list)
    assert len(data) == 2

def test_qsc_noobs_r2_is_cptp_non_cptp_s7_14():
    """Verify is_cptp returns False for non-trace-preserving channel."""
    K = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    k = Kraus([K])
    assert k.is_cptp() is False

def test_qsc_noobs_r2_is_cptp_with_right_kraus_s7_15():
    """Cover line 179-180: is_cptp returns False when kraus_r is not None."""
    Kl = [np.eye(2, dtype=complex) * 0.5]
    Kr = [np.eye(2, dtype=complex) * 0.3]
    k = Kraus((Kl, Kr))
    assert k.is_cptp() is False

def test_qsc_noobs_r2_conjugate_quantitative_s7_16():
    """[O3] Verify conjugate: Choi(conj(k)) == conj(Choi(k))."""
    rng = np.random.default_rng(42)
    K1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    K2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    k = Kraus([K1, K2])
    k_conj = k.conjugate()
    choi_conj = Choi(k_conj)
    choi_orig = Choi(k)
    np.testing.assert_allclose(choi_conj.data, choi_orig.data.conj(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_tensor_quantitative_s7_17():
    """[O1] Verify tensor product produces correct Kraus ops via Kronecker product."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=99)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1.tensor(k2)
    U_expected = np.kron(U1, U2)
    choi_result = Choi(result)
    choi_expected = Choi(Kraus([U_expected]))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_expand_quantitative_s7_18():
    """[O1] Verify expand produces correct Kraus ops."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=99)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    result = k1.expand(k2)
    U_expected = np.kron(U2, U1)
    choi_result = Choi(result)
    choi_expected = Choi(Kraus([U_expected]))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_negative_scalar_s7_19():
    """[O1] Verify _multiply with negative scalar uses Choi path."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus([U])
    result = k._multiply(-1.0)
    choi_result = Choi(result)
    choi_expected = Choi(k)._multiply(-1.0)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_complex_scalar_s7_20():
    """[O1] Verify _multiply with complex scalar uses Choi path."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus([U])
    result = k._multiply(1j)
    choi_result = Choi(result)
    choi_expected = Choi(k)._multiply(1j)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multiply_non_number_raises_s7_21():
    """Cover line 308: _multiply with non-number raises QiskitError."""
    k = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError, match='other is not a number'):
        k._multiply('not a number')

def test_qsc_noobs_r2_compose_associativity_s7_22():
    """[O3] Verify compose is associative: (A o B) o C == A o (B o C)."""
    U1 = _make_complex_unitary(2, seed=42)
    U2 = _make_complex_unitary(2, seed=99)
    U3 = _make_complex_unitary(2, seed=123)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    k3 = Kraus([U3])
    left = k1.compose(k2).compose(k3)
    right = k1.compose(k2.compose(k3))
    choi_left = Choi(left)
    choi_right = Choi(right)
    np.testing.assert_allclose(choi_left.data, choi_right.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_identity_s7_23():
    """[O3] Verify compose with identity channel."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus([U])
    k_id = Kraus([np.eye(2, dtype=complex)])
    result_left = k.compose(k_id)
    result_right = k_id.compose(k)
    choi_k = Choi(k)
    np.testing.assert_allclose(Choi(result_left).data, choi_k.data, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(result_right).data, choi_k.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_tensor_non_kraus_input_s7_24():
    """Cover line 259-260: tensor with non-Kraus input."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus([U])
    U2 = _make_complex_unitary(2, seed=99)
    result = k.tensor(U2)
    assert isinstance(result, Kraus)
    U_expected = np.kron(U, U2)
    choi_result = Choi(result)
    choi_expected = Choi(Kraus([U_expected]))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_expand_non_kraus_input_s7_25():
    """Cover line 264-265: expand with non-Kraus input."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus([U])
    U2 = _make_complex_unitary(2, seed=99)
    result = k.expand(U2)
    assert isinstance(result, Kraus)
    U_expected = np.kron(U2, U)
    choi_result = Choi(result)
    choi_expected = Choi(Kraus([U_expected]))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_data_property_with_right_s7_26():
    """Cover lines 173-175: data property when kraus_r is not None."""
    Kl = [np.eye(2, dtype=complex) * 0.5]
    Kr = [np.eye(2, dtype=complex) * 0.3]
    k = Kraus((Kl, Kr))
    data = k.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], Kl[0], rtol=1e-10)
    np.testing.assert_allclose(data[1][0], Kr[0], rtol=1e-10)

def test_qsc_noobs_r2_data_property_without_right_s7_27():
    """Cover lines 168-172: data property when kraus_r is None."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus([U])
    data = k.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], U, rtol=1e-10)

def test_qsc_noobs_r2_init_from_superop_s7_28():
    """Cover lines 143-155: init from SuperOp (QuantumChannel path)."""
    U = _make_complex_unitary(2, seed=42)
    k = Kraus([U])
    s = SuperOp(k)
    k2 = Kraus(s)
    choi_k = Choi(k)
    choi_k2 = Choi(k2)
    np.testing.assert_allclose(choi_k.data, choi_k2.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_from_choi_s7_29():
    """Cover lines 143-155: init from Choi (QuantumChannel path)."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    k = Kraus([K0, K1])
    c = Choi(k)
    k2 = Kraus(c)
    choi_k = Choi(k)
    choi_k2 = Choi(k2)
    np.testing.assert_allclose(choi_k.data, choi_k2.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_3qubit_qargs_s7_30():
    """[O1] Verify compose with qargs on 3-qubit system."""
    U = _make_complex_unitary(2, seed=42)
    k1q = Kraus([U])
    k3q = Kraus([np.eye(8, dtype=complex)])
    result = k3q.compose(k1q, qargs=[1])
    U_expected = np.kron(np.kron(np.eye(2), U), np.eye(2))
    choi_result = Choi(result)
    choi_expected = Choi(Kraus([U_expected]))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_empty_list_s7_31():
    """Cover edge case: empty list should raise."""
    with pytest.raises((QiskitError, IndexError)):
        Kraus([])

def test_qsc_noobs_r2_init_from_quantum_circuit_s7_32():
    """Cover lines 143-146: init from QuantumCircuit."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    k = Kraus(qc)
    from qiskit.quantum_info.operators.operator import Operator
    U = Operator(qc).data
    choi_k = Choi(k)
    choi_u = Choi(Kraus([U]))
    np.testing.assert_allclose(choi_k.data, choi_u.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_from_instruction_s7_33():
    """Cover lines 143-146: init from Instruction."""
    from qiskit.circuit.library import HGate
    gate = HGate()
    k = Kraus(gate)
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    choi_k = Choi(k)
    choi_h = Choi(Kraus([H]))
    np.testing.assert_allclose(choi_k.data, choi_h.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_front_self_none_other_right_s7_34():
    """Cover line 248-249 with front=True: self has None right, other has right."""
    U = _make_complex_unitary(2, seed=42)
    k_self = Kraus([U])
    Kl2 = [np.eye(2, dtype=complex) * 0.5]
    Kr2 = [np.eye(2, dtype=complex) * 0.3]
    k_other = Kraus((Kl2, Kr2))
    result = k_self.compose(k_other, front=True)
    assert isinstance(result, Kraus)
    result_super = SuperOp(result)
    expected_super = SuperOp(k_self).compose(SuperOp(k_other), front=True)
    np.testing.assert_allclose(result_super.data, expected_super.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_front_self_right_other_none_s7_35():
    """Cover lines 250-251 with front=True: self has right, other has None."""
    Kl1 = [np.eye(2, dtype=complex) * 0.5]
    Kr1 = [np.eye(2, dtype=complex) * 0.3]
    k_self = Kraus((Kl1, Kr1))
    U = _make_complex_unitary(2, seed=42)
    k_other = Kraus([U])
    result = k_self.compose(k_other, front=True)
    assert isinstance(result, Kraus)
    result_super = SuperOp(result)
    expected_super = SuperOp(k_self).compose(SuperOp(k_other), front=True)
    np.testing.assert_allclose(result_super.data, expected_super.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_front_both_right_s7_36():
    """Cover lines 252-253 with front=True: both have right."""
    Kl1 = [np.eye(2, dtype=complex) * 0.5]
    Kr1 = [np.eye(2, dtype=complex) * 0.3]
    k_self = Kraus((Kl1, Kr1))
    Kl2 = [np.eye(2, dtype=complex) * 0.6]
    Kr2 = [np.eye(2, dtype=complex) * 0.4]
    k_other = Kraus((Kl2, Kr2))
    result = k_self.compose(k_other, front=True)
    assert isinstance(result, Kraus)
    result_super = SuperOp(result)
    expected_super = SuperOp(k_self).compose(SuperOp(k_other), front=True)
    np.testing.assert_allclose(result_super.data, expected_super.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_add_dimension_mismatch_s7_37():
    """Cover error path in _add: different dimensions raise QiskitError."""
    k1 = Kraus([np.eye(2, dtype=complex)])
    k2 = Kraus([np.eye(4, dtype=complex)])
    with pytest.raises(QiskitError):
        k1._add(k2)

def test_qsc_noobs_r2_init_3d_single_matrix_s7_38():
    """Cover single matrix path with d=3."""
    U = _make_complex_unitary(3, seed=42)
    k = Kraus(U)
    data = k.data
    assert len(data) == 1
    np.testing.assert_allclose(data[0], U, rtol=1e-10)
    np.testing.assert_allclose(data[0].conj().T @ data[0], np.eye(3), atol=1e-10)

def test_qsc_noobs_r2_is_cptp_cptp_channel_s7_39():
    """Verify is_cptp returns True for a valid CPTP channel."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    k = Kraus([K0, K1])
    assert k.is_cptp() is True

def test_qsc_noobs_r2_compose_preserves_cptp_s7_40():
    """[O3] Verify composition of two CPTP channels is CPTP."""
    gamma1 = 0.2
    K0_1 = np.array([[1, 0], [0, np.sqrt(1 - gamma1)]], dtype=complex)
    K1_1 = np.array([[0, np.sqrt(gamma1)], [0, 0]], dtype=complex)
    gamma2 = 0.4
    K0_2 = np.array([[1, 0], [0, np.sqrt(1 - gamma2)]], dtype=complex)
    K1_2 = np.array([[0, np.sqrt(gamma2)], [0, 0]], dtype=complex)
    k1 = Kraus([K0_1, K1_1])
    k2 = Kraus([K0_2, K1_2])
    assert k1.is_cptp()
    assert k2.is_cptp()
    composed = k1.compose(k2)
    assert composed.is_cptp()

def test_qsc_noobs_r2_evolve_density_matrix_s7_41():
    """[O1] Verify _evolve (via SuperOp) on a complex density matrix."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    k = Kraus([K0, K1])
    rho = _make_complex_dm(2, seed=7)
    rho_out = k._evolve(rho)
    rho_expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_init_tuple_right_same_as_left_s7_42():
    """Cover line 158: when kraus_r equals kraus_l, store as None."""
    K1 = np.eye(2, dtype=complex) * 0.5
    K2 = np.array([[0, 1], [1, 0]], dtype=complex) * 0.5
    k = Kraus(([K1, K2], [K1, K2]))
    assert k._data[1] is None
    data = k.data
    assert isinstance(data, list)
    np.testing.assert_allclose(data[0], K1, rtol=1e-10)
    np.testing.assert_allclose(data[1], K2, rtol=1e-10)

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_complex_unitary_s8(d, seed=42):
    """Generic complex unitary via QR of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_complex_dm_s8(d, seed=42):
    """Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _kraus_action_s8(kraus_ops, rho):
    """Compute channel action: sum_i K_i @ rho @ K_i^dagger."""
    result = np.zeros_like(rho)
    for K in kraus_ops:
        result += K @ rho @ K.conj().T
    return result

def test_qsc_noobs_r2_init_tuple_mismatch_right_s8_1():
    """Cover line 134: tuple input where right Kraus ops have different dimensions."""
    op_l1 = np.eye(2, dtype=complex)
    op_l2 = np.eye(2, dtype=complex)
    op_r1 = np.eye(2, dtype=complex)
    op_r2 = np.eye(3, dtype=complex)
    with pytest.raises(Exception):
        Kraus(([op_l1, op_l2], [op_r1, op_r2]))
