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

def test_qsc_r1_is_cptp_complex_kraus_s5_1():
    """
    [AIC-COLLAPSED L187] is_cptp must exercise np.conj on genuinely complex
    Kraus operators.  Build a single complex unitary K (non-Hermitian,
    non-symmetric, non-self-inverse) so that conj(K) != K and
    K†K = I (CPTP).  Verify:
      1. is_cptp() returns True.
      2. The accumulated matrix K†K is exactly the identity (first-principles).
      3. conj(K) is NOT equal to K (the conj call is non-trivial).
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert not np.allclose(U, np.conj(U)), 'U must be genuinely complex'
    kraus = Kraus([U])
    assert kraus.is_cptp() is True
    accum = np.dot(np.conj(U).T, U)
    np.testing.assert_allclose(accum, np.eye(2), rtol=1e-12, atol=1e-14)
    assert not np.allclose(np.conj(U), U, atol=1e-08)

def test_qsc_r1_is_cptp_complex_multi_kraus_s5_2():
    """
    [AIC-COLLAPSED L187] is_cptp with multiple complex Kraus operators
    forming a CPTP channel.  Use a complex partial trace / amplitude
    damping channel with complex off-diagonal structure.
    """
    s = np.sqrt(0.5)
    phase = np.exp(1j * np.pi / 4)
    K0 = np.array([[1, 0], [0, s]], dtype=complex)
    K1 = np.array([[0, s * phase], [0, 0]], dtype=complex)
    assert not np.allclose(np.conj(K1), K1, atol=1e-08)
    accum = np.dot(np.conj(K0).T, K0) + np.dot(np.conj(K1).T, K1)
    np.testing.assert_allclose(accum, np.eye(2), rtol=1e-12, atol=1e-14)
    kraus = Kraus([K0, K1])
    assert kraus.is_cptp() is True

def test_qsc_r1_is_cptp_not_cptp_complex_s5_3():
    """
    [AIC-COLLAPSED L187] is_cptp returns False for a complex non-CPTP channel.
    Use a single complex operator K = 0.5 * U where U is complex unitary,
    so K†K = 0.25*I != I.
    """
    rng = np.random.default_rng(123)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    K = 0.5 * U
    assert not np.allclose(np.conj(K), K, atol=1e-08)
    kraus = Kraus([K])
    assert kraus.is_cptp() is False
    accum = np.dot(np.conj(K).T, K)
    np.testing.assert_allclose(accum, 0.25 * np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_tensor_complex_channels_s5_4():
    """
    tensor() of two complex unitary channels. Compare Choi representations.
    """
    rng = np.random.default_rng(42)
    Z1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q1, R1 = np.linalg.qr(Z1)
    ph1 = np.diag(R1) / np.abs(np.diag(R1))
    U1 = Q1 * ph1
    Z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q2, R2 = np.linalg.qr(Z2)
    ph2 = np.diag(R2) / np.abs(np.diag(R2))
    U2 = Q2 * ph2
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    tensored = ch1.tensor(ch2)
    choi_tensored = Choi(tensored).data
    choi_expected = Choi(Kraus([np.kron(U1, U2)])).data
    np.testing.assert_allclose(choi_tensored, choi_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_expand_complex_channels_s5_5():
    """
    expand() of two complex unitary channels. Compare Choi representations.
    """
    rng = np.random.default_rng(42)
    Z1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q1, R1 = np.linalg.qr(Z1)
    ph1 = np.diag(R1) / np.abs(np.diag(R1))
    U1 = Q1 * ph1
    Z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q2, R2 = np.linalg.qr(Z2)
    ph2 = np.diag(R2) / np.abs(np.diag(R2))
    U2 = Q2 * ph2
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    expanded = ch1.expand(ch2)
    choi_expanded = Choi(expanded).data
    choi_expected = Choi(Kraus([np.kron(U2, U1)])).data
    np.testing.assert_allclose(choi_expanded, choi_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_multiply_non_number_raises_s5_6():
    """
    _multiply with a non-number raises QiskitError.
    """
    kraus = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError, match='other is not a number'):
        kraus._multiply('not a number')

def test_qsc_r1_add_complex_channels_s5_7():
    """
    __add__ of two complex channels. Verify via Choi.
    """
    rng = np.random.default_rng(42)
    Z1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q1, R1 = np.linalg.qr(Z1)
    ph1 = np.diag(R1) / np.abs(np.diag(R1))
    U1 = Q1 * ph1
    Z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q2, R2 = np.linalg.qr(Z2)
    ph2 = np.diag(R2) / np.abs(np.diag(R2))
    U2 = Q2 * ph2
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    added = ch1 + ch2
    choi_added = Choi(added).data
    choi_sum = Choi(ch1).data + Choi(ch2).data
    np.testing.assert_allclose(choi_added, choi_sum, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_complex_unitary_matrix_s5_8():
    """
    Kraus initialized from a single complex unitary matrix (2D ndarray).
    Verify the channel acts correctly on a complex density matrix.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus(U)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    out = kraus._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-10, atol=1e-12)
    eigvals = np.linalg.eigvalsh(out)
    assert np.all(eigvals > -1e-10)

def test_qsc_r1_init_from_complex_kraus_list_s5_9():
    """
    Kraus initialized from a list of complex Kraus operators.
    Verify channel action matches explicit sum.
    """
    rng = np.random.default_rng(42)
    gamma = 0.3
    phase = np.exp(1j * np.pi / 5)
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma) * phase], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    out = kraus._evolve(rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_mismatched_dims_raises_s5_10():
    """
    Kraus operators of different dimensions should raise QiskitError.
    """
    K1 = np.eye(2, dtype=complex)
    K2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([K1, K2])

def test_qsc_r1_is_cptp_bicomposite_complex_s5_11():
    """
    is_cptp on a 2-qubit complex channel.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    assert kraus.is_cptp() is True
    assert not np.allclose(np.conj(U), U, atol=1e-08)

def test_qsc_r1_compose_front_complex_s5_12():
    """
    compose with front=True on complex channels.
    """
    rng = np.random.default_rng(42)

    def random_unitary(d, seed):
        r = np.random.default_rng(seed)
        Z = r.normal(size=(d, d)) + 1j * r.normal(size=(d, d))
        Q, R = np.linalg.qr(Z)
        ph = np.diag(R) / np.abs(np.diag(R))
        return Q * ph
    U1 = random_unitary(2, 42)
    U2 = random_unitary(2, 99)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    composed_front = ch1.compose(ch2, front=True)
    choi_front = Choi(composed_front).data
    choi_ref = Choi(Kraus([U1 @ U2])).data
    np.testing.assert_allclose(choi_front, choi_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_asymmetric_complex_s5_13():
    """
    tensor() of two different complex channels on different qubits.
    Verify the result is NOT symmetric under qubit swap.
    """
    rng = np.random.default_rng(42)
    Z1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q1, R1 = np.linalg.qr(Z1)
    ph1 = np.diag(R1) / np.abs(np.diag(R1))
    U1 = Q1 * ph1
    Z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q2, R2 = np.linalg.qr(Z2)
    ph2 = np.diag(R2) / np.abs(np.diag(R2))
    U2 = Q2 * ph2
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    tensored = ch1.tensor(ch2)
    choi_t = Choi(tensored).data
    choi_ref = Choi(Kraus([np.kron(U1, U2)])).data
    np.testing.assert_allclose(choi_t, choi_ref, rtol=1e-10, atol=1e-12)
    expanded = ch1.expand(ch2)
    choi_e = Choi(expanded).data
    assert not np.allclose(choi_t, choi_e, atol=1e-06)

def test_qsc_r1_conjugate_preserves_cptp_s5_14():
    """
    [O3] If a channel is CPTP, its conjugate should also be CPTP.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    assert kraus.is_cptp() is True
    conj_kraus = kraus.conjugate()
    assert conj_kraus.is_cptp() is True

def test_qsc_r1_compose_preserves_cptp_s5_15():
    """
    [O3] Composition of two CPTP channels is CPTP.
    """
    rng = np.random.default_rng(42)

    def random_unitary(d, seed):
        r = np.random.default_rng(seed)
        Z = r.normal(size=(d, d)) + 1j * r.normal(size=(d, d))
        Q, R = np.linalg.qr(Z)
        ph = np.diag(R) / np.abs(np.diag(R))
        return Q * ph
    U1 = random_unitary(2, 42)
    U2 = random_unitary(2, 99)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    assert ch1.is_cptp() is True
    assert ch2.is_cptp() is True
    composed = ch1.compose(ch2)
    assert composed.is_cptp() is True

def test_qsc_r1_init_from_tuple_form_s5_16():
    """
    Kraus initialized from tuple form (kraus_left, kraus_right).
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus(([U], [U]))
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    out = kraus._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_superop_s5_17():
    """
    Kraus initialized from a SuperOp object.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    superop = SuperOp(Kraus([U]))
    kraus_from_superop = Kraus(superop)
    np.testing.assert_allclose(Choi(kraus_from_superop).data, Choi(Kraus([U])).data, rtol=1e-10, atol=1e-12)

def test_qsc_r1_is_cptp_non_trivial_conj_3qubit_s5_18():
    """
    [AIC-COLLAPSED L187] is_cptp on a 3-qubit complex unitary channel.
    Ensure np.conj is exercised on 8x8 complex matrices.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert not np.allclose(np.conj(U), U, atol=1e-08)
    assert np.max(np.abs(np.imag(U))) > 1e-06
    kraus = Kraus([U])
    assert kraus.is_cptp() is True
    accum = np.dot(np.conj(U).T, U)
    np.testing.assert_allclose(accum, np.eye(8), rtol=1e-10, atol=1e-12)

def test_qsc_r1_data_property_complex_s5_19():
    """
    Verify the data property returns the correct Kraus matrices.
    """
    rng = np.random.default_rng(42)
    K0 = np.array([[1 + 0.1j, 0.2], [0.3, 0.5 - 0.1j]], dtype=complex)
    K1 = np.array([[0.1, 0.2 + 0.3j], [0.4 - 0.1j, 0.5]], dtype=complex)
    kraus = Kraus([K0, K1])
    data = kraus.data
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(data[1], K1, rtol=1e-12, atol=1e-14)

def test_qsc_r1_multiply_zero_s5_20():
    """
    _multiply with 0 should give the zero channel.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    zero_ch = kraus._multiply(0.0)
    for k in zero_ch.data:
        np.testing.assert_allclose(k, np.zeros((2, 2), dtype=complex), atol=1e-14)

def test_qsc_r1_is_cptp_with_atol_rtol_s5_21():
    """
    is_cptp with custom atol/rtol parameters.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    assert kraus.is_cptp(atol=1e-14, rtol=1e-14) is True
    assert kraus.is_cptp(atol=1.0, rtol=1.0) is True

def test_qsc_r1_is_cptp_non_cptp_tight_tolerance_s5_22():
    """
    is_cptp returns False even with loose tolerance for a clearly non-CPTP channel.
    """
    K = 2.0 * np.eye(2, dtype=complex)
    kraus = Kraus([K])
    assert kraus.is_cptp(atol=1.0, rtol=1.0) is False

def test_qsc_r1_tensor_preserves_cptp_s5_23():
    """
    [O3] Tensor product of two CPTP channels is CPTP.
    """
    rng = np.random.default_rng(42)

    def random_unitary(d, seed):
        r = np.random.default_rng(seed)
        Z = r.normal(size=(d, d)) + 1j * r.normal(size=(d, d))
        Q, R = np.linalg.qr(Z)
        ph = np.diag(R) / np.abs(np.diag(R))
        return Q * ph
    U1 = random_unitary(2, 42)
    U2 = random_unitary(2, 99)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    tensored = ch1.tensor(ch2)
    assert tensored.is_cptp() is True

def test_qsc_r1_conjugate_involution_s5_24():
    """
    [O3] conjugate(conjugate(x)) == x for complex Kraus ops.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    kraus = Kraus([U])
    conj_conj = kraus.conjugate().conjugate()
    np.testing.assert_allclose(conj_conj.data[0], U, rtol=1e-12, atol=1e-14)

def test_qsc_r1_compose_non_kraus_input_s5_25():
    """
    compose with a non-Kraus input (e.g., ndarray) should auto-convert.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = Kraus([U])
    composed = ch.compose(U)
    choi_composed = Choi(composed).data
    choi_ref = Choi(Kraus([U @ U])).data
    np.testing.assert_allclose(choi_composed, choi_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_non_kraus_input_s5_26():
    """
    tensor with a non-Kraus input (e.g., ndarray) should auto-convert.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = Kraus([U])
    tensored = ch.tensor(U)
    choi_t = Choi(tensored).data
    choi_ref = Choi(Kraus([np.kron(U, U)])).data
    np.testing.assert_allclose(choi_t, choi_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_expand_non_kraus_input_s5_27():
    """
    expand with a non-Kraus input (e.g., ndarray) should auto-convert.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = Kraus([U])
    expanded = ch.expand(U)
    choi_e = Choi(expanded).data
    choi_ref = Choi(Kraus([np.kron(U, U)])).data
    np.testing.assert_allclose(choi_e, choi_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_choi_s5_28():
    """
    Kraus initialized from a Choi object.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    choi = Choi(Kraus([U]))
    kraus_from_choi = Kraus(choi)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    out1 = kraus_from_choi._evolve(rho)
    out2 = Kraus([U])._evolve(rho)
    np.testing.assert_allclose(out1, out2, rtol=1e-10, atol=1e-12)

# === Segment 6 ===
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
    return Q * ph

def _make_complex_dm(d, seed=42):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _kraus_action(kraus_list, rho):
    """Compute channel action: sum_i K_i @ rho @ K_i^dagger."""
    result = np.zeros_like(rho)
    for K in kraus_list:
        result += K @ rho @ K.conj().T
    return result

def test_qsc_r2_init_tuple_mismatched_left_dims_s6_1():
    """Line 125: tuple input where left Kraus ops have different shapes."""
    K1 = np.eye(2, dtype=complex)
    K2 = np.ones((3, 3), dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([K1, K2], None))

def test_qsc_r2_add_non_quantum_channel_s6_2():
    """Line 291: __add__ with a non-QuantumChannel input (converted via Choi)."""
    U = _make_complex_unitary(2, seed=42)
    ch = Kraus([U])
    V = _make_complex_unitary(2, seed=99)
    ch2 = Kraus([V])
    choi2 = Choi(ch2)
    result = ch + choi2
    assert isinstance(result, Kraus)
    choi_self = Choi(ch)
    expected_choi = choi_self + choi2
    np.testing.assert_allclose(Choi(result).data, expected_choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_ka_r_none_kb_r_not_none_s6_3():
    """Lines 248-249: compose where self has no right Kraus but other does."""
    U1 = _make_complex_unitary(2, seed=10)
    ch_self = Kraus([U1])
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_other = Kraus(([K_left], [K_right]))
    result = ch_self.compose(ch_other)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_self).compose(SuperOp(ch_other)))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_compose_ka_r_not_none_kb_r_none_s6_4():
    """Lines 250-251: compose where self has right Kraus but other does not."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_self = Kraus(([K_left], [K_right]))
    U2 = _make_complex_unitary(2, seed=20)
    ch_other = Kraus([U2])
    result = ch_self.compose(ch_other)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_self).compose(SuperOp(ch_other)))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_compose_both_r_not_none_s6_5():
    """Line 253: compose where both self and other have right Kraus ops."""
    K_left_a = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right_a = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_self = Kraus(([K_left_a], [K_right_a]))
    K_left_b = np.array([[0.5 + 0.1j, 0], [0.2, 1]], dtype=complex)
    K_right_b = np.array([[1, 0.3], [0, 1 - 0.1j]], dtype=complex)
    ch_other = Kraus(([K_left_b], [K_right_b]))
    result = ch_self.compose(ch_other)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_self).compose(SuperOp(ch_other)))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_compose_front_true_with_right_ops_s6_6():
    """Compose with front=True exercises the swapped data assignment + right ops."""
    K_left_a = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right_a = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_self = Kraus(([K_left_a], [K_right_a]))
    K_left_b = np.array([[0.5 + 0.1j, 0], [0.2, 1]], dtype=complex)
    K_right_b = np.array([[1, 0.3], [0, 1 - 0.1j]], dtype=complex)
    ch_other = Kraus(([K_left_b], [K_right_b]))
    result = ch_self.compose(ch_other, front=True)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_self).compose(SuperOp(ch_other), front=True))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_sub_non_quantum_channel_s6_7():
    """__sub__ with a non-QuantumChannel input (converted via Choi)."""
    U = _make_complex_unitary(2, seed=50)
    ch = Kraus([U])
    V = _make_complex_unitary(2, seed=51)
    ch2 = Kraus([V])
    choi2 = Choi(ch2)
    result = ch - choi2
    assert isinstance(result, Kraus)
    choi_self = Choi(ch)
    expected_choi = choi_self - choi2
    np.testing.assert_allclose(Choi(result).data, expected_choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_valid_tuple_both_sides_s6_8():
    """Valid tuple input with both left and right Kraus ops of matching dims."""
    K1 = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K2 = np.array([[0.5, 0], [0.1j, 0.8]], dtype=complex)
    R1 = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    R2 = np.array([[1, 0.3], [0, 1 - 0.1j]], dtype=complex)
    ch = Kraus(([K1, K2], [R1, R2]))
    assert isinstance(ch, Kraus)
    data = ch._data
    assert data[1] is not None
    assert len(data[0]) == 2
    assert len(data[1]) == 2
    returned = ch.data
    assert isinstance(returned, tuple)
    assert len(returned) == 2

def test_qsc_r2_init_single_matrix_s6_9():
    """Init from a single 2D matrix (not a list of Kraus ops)."""
    U = _make_complex_unitary(2, seed=60)
    ch = Kraus(U)
    assert isinstance(ch, Kraus)
    kraus_list = ch.data
    assert len(kraus_list) == 1
    np.testing.assert_allclose(kraus_list[0], U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_init_list_of_ops_s6_10():
    """Init from a list of Kraus operators."""
    K1 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    K2 = np.array([[0, 0.5j], [0, 0]], dtype=complex)
    ch = Kraus([K1, K2])
    assert isinstance(ch, Kraus)
    kraus_list = ch.data
    assert len(kraus_list) == 2
    np.testing.assert_allclose(kraus_list[0], K1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus_list[1], K2, rtol=1e-10, atol=1e-12)

def test_qsc_r2_init_list_mismatched_dims_s6_11():
    """Init from list with mismatched operator dimensions raises QiskitError."""
    K1 = np.eye(2, dtype=complex)
    K2 = np.ones((3, 3), dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([K1, K2])

def test_qsc_r2_multiply_complex_scalar_s6_12():
    """_multiply with a complex scalar uses Choi path."""
    U = _make_complex_unitary(2, seed=70)
    ch = Kraus([U])
    scalar = 1j
    result = ch._multiply(scalar)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(ch)._multiply(scalar)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_negative_scalar_s6_13():
    """_multiply with a negative scalar uses Choi path."""
    U = _make_complex_unitary(2, seed=71)
    ch = Kraus([U])
    scalar = -2.0
    result = ch._multiply(scalar)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(ch)._multiply(scalar)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_non_number_s6_14():
    """_multiply with non-number raises QiskitError."""
    U = _make_complex_unitary(2, seed=72)
    ch = Kraus([U])
    with pytest.raises(QiskitError, match='other is not a number'):
        ch._multiply('not a number')

def test_qsc_r2_is_cptp_with_right_ops_s6_15():
    """is_cptp returns False when right Kraus ops are present."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch = Kraus(([K_left], [K_right]))
    assert ch.is_cptp() is False

def test_qsc_r2_is_cptp_valid_s6_16():
    """is_cptp returns True for a valid CPTP channel."""
    U = _make_complex_unitary(2, seed=80)
    ch = Kraus([U])
    assert ch.is_cptp() is True

def test_qsc_r2_is_cptp_non_cptp_s6_17():
    """is_cptp returns False for a non-CPTP channel."""
    K = np.array([[1, 0], [0, 0.5]], dtype=complex)
    ch = Kraus([K])
    assert ch.is_cptp() is False

def test_qsc_r2_tensor_with_right_ops_one_side_s6_18():
    """_tensor handles case where one channel has right Kraus ops."""
    U = _make_complex_unitary(2, seed=90)
    ch_a = Kraus([U])
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_b = Kraus(([K_left], [K_right]))
    result = ch_a.tensor(ch_b)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_a)).tensor(Choi(SuperOp(ch_b)))
    data = result._data
    assert data[1] is not None

def test_qsc_r2_add_different_dims_raises_s6_19():
    """_add with channels of different total dimensions raises QiskitError."""
    U1 = _make_complex_unitary(2, seed=100)
    ch1 = Kraus([U1])
    U2 = _make_complex_unitary(4, seed=101)
    ch2 = Kraus([U2])
    with pytest.raises(QiskitError):
        ch1._add(ch2)

def test_qsc_r2_compose_front_true_ka_r_none_kb_r_not_none_s6_20():
    """Compose front=True where self (now ka) has no right but other (now kb) does."""
    U = _make_complex_unitary(2, seed=110)
    ch_self = Kraus([U])
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_other = Kraus(([K_left], [K_right]))
    result = ch_self.compose(ch_other, front=True)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_self).compose(SuperOp(ch_other), front=True))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_compose_front_true_ka_r_not_none_kb_r_none_s6_21():
    """Compose front=True where self has right but other does not."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_self = Kraus(([K_left], [K_right]))
    U = _make_complex_unitary(2, seed=111)
    ch_other = Kraus([U])
    result = ch_self.compose(ch_other, front=True)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_self).compose(SuperOp(ch_other), front=True))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_compose_front_true_both_right_ops_s6_22():
    """Compose front=True where both have right Kraus ops."""
    K_left_a = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right_a = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch_self = Kraus(([K_left_a], [K_right_a]))
    K_left_b = np.array([[0.5 + 0.1j, 0], [0.2, 1]], dtype=complex)
    K_right_b = np.array([[1, 0.3], [0, 1 - 0.1j]], dtype=complex)
    ch_other = Kraus(([K_left_b], [K_right_b]))
    result = ch_self.compose(ch_other, front=True)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch_self).compose(SuperOp(ch_other), front=True))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_data_property_with_right_ops_s6_23():
    """data property returns tuple (left, right) when right Kraus ops exist."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch = Kraus(([K_left], [K_right]))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], K_left, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(data[1][0], K_right, rtol=1e-10, atol=1e-12)

def test_qsc_r2_data_property_no_right_ops_s6_24():
    """data property returns list when no right Kraus ops."""
    U = _make_complex_unitary(2, seed=120)
    ch = Kraus([U])
    data = ch.data
    assert not isinstance(data, tuple)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_evolve_complex_dm_s6_25():
    """_evolve correctly applies channel to complex density matrix."""
    U = _make_complex_unitary(2, seed=130)
    ch = Kraus([U])
    rho = _make_complex_dm(2, seed=131)
    result = ch._evolve(rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_multiple_kraus_s6_26():
    """_evolve correctly applies multi-op channel to density matrix."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    rho = _make_complex_dm(2, seed=132)
    result = ch._evolve(rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_tuple_right_none_s6_27():
    """Init with tuple where right side is None."""
    K1 = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K2 = np.array([[0.5, 0], [0.1j, 0.8]], dtype=complex)
    ch = Kraus(([K1, K2], None))
    assert isinstance(ch, Kraus)
    assert ch._data[1] is None
    assert len(ch._data[0]) == 2

def test_qsc_r2_init_tuple_right_equals_left_s6_28():
    """Init with tuple where right ops equal left ops (stored as None)."""
    K1 = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K2 = np.array([[0.5, 0], [0.1j, 0.8]], dtype=complex)
    ch = Kraus(([K1, K2], [K1.copy(), K2.copy()]))
    assert isinstance(ch, Kraus)
    assert ch._data[1] is None

def test_qsc_r2_init_tuple_right_differs_from_left_s6_29():
    """Init with tuple where right ops differ from left ops."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch = Kraus(([K_left], [K_right]))
    assert isinstance(ch, Kraus)
    assert ch._data[1] is not None
    np.testing.assert_allclose(ch._data[0][0], K_left, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ch._data[1][0], K_right, rtol=1e-10, atol=1e-12)

def test_qsc_r2_add_basic_s6_30():
    """Basic addition of two Kraus channels."""
    U1 = _make_complex_unitary(2, seed=170)
    ch1 = Kraus([U1])
    U2 = _make_complex_unitary(2, seed=171)
    ch2 = Kraus([U2])
    result = ch1 + ch2
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(ch1) + Choi(ch2)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_basic_s6_31():
    """Basic subtraction of two Kraus channels."""
    U1 = _make_complex_unitary(2, seed=190)
    ch1 = Kraus([U1])
    U2 = _make_complex_unitary(2, seed=191)
    ch2 = Kraus([U2])
    result = ch1 - ch2
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(ch1) - Choi(ch2)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_scalar_one_s6_32():
    """_multiply with scalar 1 should return equivalent channel."""
    U = _make_complex_unitary(2, seed=200)
    ch = Kraus([U])
    result = ch._multiply(1.0)
    choi_result = Choi(result)
    choi_original = Choi(ch)
    np.testing.assert_allclose(choi_result.data, choi_original.data, rtol=1e-10, atol=1e-12)

def test_qsc_r2_multiply_scalar_zero_s6_33():
    """_multiply with scalar 0 should give zero channel."""
    U = _make_complex_unitary(2, seed=201)
    ch = Kraus([U])
    result = ch._multiply(0.0)
    choi_result = Choi(result)
    np.testing.assert_allclose(choi_result.data, np.zeros_like(choi_result.data), atol=1e-10)

def test_qsc_r2_multiply_complex_with_right_ops_s6_34():
    """_multiply with complex scalar and right Kraus ops uses Choi path."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch = Kraus(([K_left], [K_right]))
    scalar = 2j
    result = ch._multiply(scalar)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(ch)._multiply(scalar)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_no_right_ops_s6_35():
    """_tensor where neither channel has right Kraus ops."""
    U1 = _make_complex_unitary(2, seed=220)
    ch1 = Kraus([U1])
    U2 = _make_complex_unitary(2, seed=221)
    ch2 = Kraus([U2])
    result = ch1.tensor(ch2)
    data = result._data
    assert data[1] is None

def test_qsc_r2_init_empty_list_s6_36():
    """Init with empty list raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_qsc_r2_init_tuple_empty_left_s6_37():
    """Init with tuple where left list is empty raises error."""
    with pytest.raises((QiskitError, IndexError)):
        Kraus(([], None))

def test_qsc_r2_compose_identity_s6_38():
    """Composing with identity channel returns equivalent channel."""
    U = _make_complex_unitary(2, seed=260)
    ch = Kraus([U])
    identity_ch = Kraus([np.eye(2, dtype=complex)])
    result = ch.compose(identity_ch)
    choi_result = Choi(result)
    choi_original = Choi(ch)
    np.testing.assert_allclose(choi_result.data, choi_original.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_associativity_s6_39():
    """Compose is associative: (A o B) o C = A o (B o C)."""
    U1 = _make_complex_unitary(2, seed=270)
    U2 = _make_complex_unitary(2, seed=271)
    U3 = _make_complex_unitary(2, seed=272)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    ch3 = Kraus([U3])
    left = ch1.compose(ch2).compose(ch3)
    right = ch1.compose(ch2.compose(ch3))
    np.testing.assert_allclose(Choi(left).data, Choi(right).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_add_commutativity_s6_40():
    """Addition is commutative: A + B = B + A."""
    U1 = _make_complex_unitary(2, seed=280)
    U2 = _make_complex_unitary(2, seed=281)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    result_ab = ch1 + ch2
    result_ba = ch2 + ch1
    np.testing.assert_allclose(Choi(result_ab).data, Choi(result_ba).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_antisymmetry_s6_41():
    """Subtraction anti-symmetry: A - B = -(B - A)."""
    U1 = _make_complex_unitary(2, seed=290)
    U2 = _make_complex_unitary(2, seed=291)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    result_ab = ch1 - ch2
    result_ba = ch2 - ch1
    neg_ba = result_ba._multiply(-1.0)
    np.testing.assert_allclose(Choi(result_ab).data, Choi(neg_ba).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_distributive_s6_42():
    """Scalar multiplication distributes over addition."""
    U1 = _make_complex_unitary(2, seed=300)
    U2 = _make_complex_unitary(2, seed=301)
    ch1 = Kraus([U1])
    ch2 = Kraus([U2])
    c = 3.0
    left = (ch1 + ch2)._multiply(c)
    right = ch1._multiply(c) + ch2._multiply(c)
    np.testing.assert_allclose(Choi(left).data, Choi(right).data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_init_ndarray_2d_s6_43():
    """Init with a 2D ndarray treats it as a single Kraus operator."""
    U = _make_complex_unitary(3, seed=310)
    ch = Kraus(U)
    assert isinstance(ch, Kraus)
    kraus_list = ch.data
    assert len(kraus_list) == 1
    np.testing.assert_allclose(kraus_list[0], U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_init_list_numpy_arrays_s6_44():
    """Init from list of numpy arrays."""
    K1 = np.eye(2, dtype=complex)
    K2 = np.array([[0, 1j], [1j, 0]], dtype=complex) / np.sqrt(2)
    ch = Kraus([K1, K2])
    assert isinstance(ch, Kraus)
    assert len(ch.data) == 2

def test_qsc_r2_init_tuple_multiple_ops_s6_45():
    """Init with tuple containing multiple left and right ops."""
    K1 = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K2 = np.array([[0.5, 0], [0.1j, 0.8]], dtype=complex)
    R1 = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    R2 = np.array([[1, 0.3], [0, 1 - 0.1j]], dtype=complex)
    ch = Kraus(([K1, K2], [R1, R2]))
    assert isinstance(ch, Kraus)
    assert ch._data[1] is not None
    assert len(ch._data[0]) == 2
    assert len(ch._data[1]) == 2
    np.testing.assert_allclose(ch._data[0][0], K1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ch._data[0][1], K2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ch._data[1][0], R1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ch._data[1][1], R2, rtol=1e-10, atol=1e-12)

def test_qsc_r2_add_choi_input_quantitative_s6_46():
    """__add__ with Choi input produces correct quantitative result."""
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    p = 0.1
    K0 = np.sqrt(1 - 3 * p / 4) * I
    K1 = np.sqrt(p / 4) * X
    K2 = np.sqrt(p / 4) * Y
    K3 = np.sqrt(p / 4) * Z
    ch = Kraus([K0, K1, K2, K3])
    U = _make_complex_unitary(2, seed=320)
    ch2 = Kraus([U])
    choi2 = Choi(ch2)
    result = ch + choi2
    assert isinstance(result, Kraus)
    expected_choi = Choi(ch) + choi2
    np.testing.assert_allclose(Choi(result).data, expected_choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_choi_input_quantitative_s6_47():
    """__sub__ with Choi input produces correct quantitative result."""
    I = np.eye(2, dtype=complex)
    K0 = np.sqrt(0.7) * I
    K1 = np.sqrt(0.3) * np.array([[0, 1], [1, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    U = _make_complex_unitary(2, seed=330)
    ch2 = Kraus([U])
    choi2 = Choi(ch2)
    result = ch - choi2
    assert isinstance(result, Kraus)
    expected_choi = Choi(ch) - choi2
    np.testing.assert_allclose(Choi(result).data, expected_choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_zero_with_right_ops_s6_48():
    """_multiply with 0 and right Kraus ops gives zero channel."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch = Kraus(([K_left], [K_right]))
    result = ch._multiply(0.0)
    choi_result = Choi(result)
    np.testing.assert_allclose(choi_result.data, np.zeros_like(choi_result.data), atol=1e-10)

def test_qsc_r2_multiply_negative_with_right_ops_s6_49():
    """_multiply with negative scalar and right Kraus ops uses Choi path."""
    K_left = np.array([[1, 0.5j], [0.3, 1 - 0.2j]], dtype=complex)
    K_right = np.array([[1, 0], [0.1j, 1]], dtype=complex)
    ch = Kraus(([K_left], [K_right]))
    result = ch._multiply(-3.0)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(ch)._multiply(-3.0)
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_preserves_trace_s6_50():
    """_evolve preserves trace for a CPTP channel."""
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    rho = _make_complex_dm(2, seed=350)
    result = ch._evolve(rho)
    np.testing.assert_allclose(np.trace(result.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_preserves_hermiticity_s6_51():
    """_evolve preserves hermiticity of the input state."""
    U = _make_complex_unitary(2, seed=360)
    ch = Kraus([U])
    rho = _make_complex_dm(2, seed=361)
    result = ch._evolve(rho)
    np.testing.assert_allclose(result.data, result.data.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_preserves_positivity_s6_52():
    """_evolve preserves positivity for CPTP channel."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ch = Kraus([K0, K1])
    rho = _make_complex_dm

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_complex_unitary_s7(d, seed=42):
    """Generic complex unitary via QR of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _make_complex_dm_s7(d, seed=42):
    """Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _kraus_action_s7(kraus_list, rho):
    """Compute channel action: sum_i K_i @ rho @ K_i^dagger."""
    result = np.zeros_like(rho)
    for K in kraus_list:
        result += K @ rho @ K.conj().T
    return result

def test_qsc_r2_init_tuple_mismatched_right_dims_s7_1():
    """Tuple input where right Kraus ops have different shapes raises ValueError."""
    K1 = np.eye(2, dtype=complex)
    K2 = np.zeros((2, 2), dtype=complex)
    R1 = np.eye(2, dtype=complex)
    R2 = np.ones((3, 3), dtype=complex)
    with pytest.raises(ValueError):
        Kraus(([K1, K2], [R1, R2]))

def test_qsc_r2_compose_with_qargs_s7_2():
    """Compose with explicit qargs exercises the SuperOp path."""
    U1 = _make_complex_unitary_s7(2, seed=30)
    ch1 = Kraus([U1])
    U2 = _make_complex_unitary_s7(2, seed=31)
    ch2 = Kraus([U2])
    result = ch1.compose(ch2, qargs=[0])
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(ch1).compose(SuperOp(ch2), qargs=[0]))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-05, atol=1e-06)

def test_qsc_r2_init_invalid_input_s7_3():
    """Init with invalid input raises QiskitError."""
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus('not a valid input')
