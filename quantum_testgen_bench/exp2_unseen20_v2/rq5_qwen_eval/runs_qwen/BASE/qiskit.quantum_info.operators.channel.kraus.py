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
