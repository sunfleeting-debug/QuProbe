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

def _complex_cptp_kraus():
    """Single-qubit CPTP channel with complex Kraus ops (non-Hermitian, non-symmetric)."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    K1 = K1 * np.exp(1j * np.pi / 5)
    return [K0, K1]

def _complex_nonhermitian_kraus():
    """Complex non-Hermitian Kraus ops that are NOT self-inverse, NOT symmetric."""
    S = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    return [S]

def _complex_2qubit_kraus():
    """Two-qubit complex Kraus ops for testing tensor/compose."""
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma) * np.exp(1j * 0.7)], [0, 0]], dtype=complex)
    return [K0, K1]

def test_qsc_r1_is_cptp_complex_ops_not_cptp_s5_1():
    """
    [AIC-COLLAPSED] L187: is_cptp returns False for complex ops that violate
    trace-preservation (sum K†K ≠ I).
    """
    S = np.array([[1, 0], [0, np.exp(1j * np.pi / 3)]], dtype=complex)
    ch = Kraus([S, S])
    assert ch.is_cptp() is False
    accum = np.dot(np.transpose(np.conj(S)), S) + np.dot(np.transpose(np.conj(S)), S)
    np.testing.assert_allclose(accum, 2 * np.eye(2), rtol=1e-10)

def test_qsc_r1_is_cptp_complex_ops_non_tp_s5_2():
    """
    [AIC-COLLAPSED] L187: is_cptp returns False when sum K†K has off-diagonal
    complex entries (non-identity accumulation).
    """
    K = np.array([[0.5 + 0.3j, 0.1], [0.2, 0.6 - 0.1j]], dtype=complex)
    ch = Kraus([K])
    KdK = np.dot(np.transpose(np.conj(K)), K)
    assert not np.allclose(KdK, np.eye(2))
    assert ch.is_cptp() is False

def test_qsc_r1_is_cptp_bicomplex_returns_false_s5_3():
    """
    is_cptp returns False when the Kraus representation has separate left/right ops.
    """
    K = np.array([[1, 0], [0, 1]], dtype=complex)
    ch = Kraus(([K], [K * 2]))
    assert ch.is_cptp() is False

def test_qsc_r1_conjugate_double_returns_original_s5_4():
    """
    conjugate(conjugate(ch)) == ch (involution property).
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    ch_conj2 = ch.conjugate().conjugate()
    for orig, result in zip(ch.data, ch_conj2.data):
        np.testing.assert_allclose(result, orig, rtol=1e-12, atol=1e-14)

def test_qsc_r1_transpose_complex_ops_s5_5():
    """
    transpose() on complex Kraus ops: verify exact transposition.
    """
    K = np.array([[1 + 0.5j, 2 - 0.3j], [0.7 + 0.1j, 3 - 1.2j]], dtype=complex)
    ch = Kraus([K])
    ch_T = ch.transpose()
    np.testing.assert_allclose(ch_T.data[0], K.T, rtol=1e-12, atol=1e-14)
    assert not np.allclose(ch_T.data[0], K)

def test_qsc_r1_transpose_double_returns_original_s5_6():
    """
    transpose(transpose(ch)) == ch (involution).
    """
    K = np.array([[1 + 0.5j, 2 - 0.3j], [0.7 + 0.1j, 3 - 1.2j]], dtype=complex)
    ch = Kraus([K])
    ch_TT = ch.transpose().transpose()
    np.testing.assert_allclose(ch_TT.data[0], K, rtol=1e-12, atol=1e-14)

def test_qsc_r1_adjoint_complex_ops_s5_7():
    """
    adjoint() on complex Kraus ops: verify exact K† = conj(transpose(K)).
    """
    K = np.array([[1 + 0.5j, 2 - 0.3j], [0.7 + 0.1j, 3 - 1.2j]], dtype=complex)
    ch = Kraus([K])
    ch_adj = ch.adjoint()
    expected = np.conj(np.transpose(K))
    np.testing.assert_allclose(ch_adj.data[0], expected, rtol=1e-12, atol=1e-14)
    assert not np.allclose(ch_adj.data[0], K)

def test_qsc_r1_adjoint_involution_s5_8():
    """
    adjoint(adjoint(ch)) == ch (double adjoint returns original).
    """
    K = np.array([[1 + 0.5j, 2 - 0.3j], [0.7 + 0.1j, 3 - 1.2j]], dtype=complex)
    ch = Kraus([K])
    ch_adj2 = ch.adjoint().adjoint()
    np.testing.assert_allclose(ch_adj2.data[0], K, rtol=1e-12, atol=1e-14)

def test_qsc_r1_adjoint_equals_conjugate_transpose_s5_9():
    """
    adjoint == conjugate ∘ transpose (or transpose ∘ conjugate).
    """
    K = np.array([[1 + 0.5j, 2 - 0.3j], [0.7 + 0.1j, 3 - 1.2j]], dtype=complex)
    ch = Kraus([K])
    ch_adj = ch.adjoint()
    ch_ct = ch.conjugate().transpose()
    np.testing.assert_allclose(ch_adj.data[0], ch_ct.data[0], rtol=1e-12, atol=1e-14)

def test_qsc_r1_compose_complex_channels_s5_10():
    """
    compose two complex CPTP channels and verify Choi representation matches
    the sequential application.
    """
    ops1 = _complex_cptp_kraus()
    ops2 = _complex_2qubit_kraus()
    ch1 = Kraus(ops1)
    ch2 = Kraus(ops2)
    composed = ch1.compose(ch2)
    choi = Choi(composed)
    eigvals = np.linalg.eigvalsh(choi.data)
    assert np.all(eigvals > -1e-10), 'Composed channel Choi should be PSD'
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_after = composed._evolve(rho)
    rho_step1 = ch2._evolve(rho)
    rho_step2 = ch1._evolve(rho_step1)
    np.testing.assert_allclose(rho_after, rho_step2, rtol=1e-08, atol=1e-10)

def test_qsc_r1_compose_front_order_s5_11():
    """
    compose with front=True reverses the order.
    """
    ops1 = _complex_cptp_kraus()
    ops2 = _complex_2qubit_kraus()
    ch1 = Kraus(ops1)
    ch2 = Kraus(ops2)
    composed_front = ch1.compose(ch2, front=True)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_after = composed_front._evolve(rho)
    rho_step1 = ch2._evolve(rho)
    rho_step2 = ch1._evolve(rho_step1)
    np.testing.assert_allclose(rho_after, rho_step2, rtol=1e-08, atol=1e-10)

def test_qsc_r1_tensor_complex_channels_s5_12():
    """
    tensor product of two complex channels: verify Choi representation.
    """
    ops1 = _complex_cptp_kraus()
    ops2 = _complex_2qubit_kraus()
    ch1 = Kraus(ops1)
    ch2 = Kraus(ops2)
    tensored = ch1.tensor(ch2)
    assert tensored.data[0].shape == (4, 4)
    choi = Choi(tensored)
    eigvals = np.linalg.eigvalsh(choi.data)
    assert np.all(eigvals > -1e-10)
    rng = np.random.default_rng(42)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A1 @ A1.conj().T
    rho1 = rho1 / np.trace(rho1)
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = A2 @ A2.conj().T
    rho2 = rho2 / np.trace(rho2)
    rho_prod = np.kron(rho1, rho2)
    rho_after = tensored._evolve(rho_prod)
    rho_step1 = ch1._evolve(rho1)
    rho_step2 = ch2._evolve(rho2)
    rho_expected = np.kron(rho_step1, rho_step2)
    np.testing.assert_allclose(rho_after, rho_expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_expand_complex_channels_s5_13():
    """
    expand swaps the qubit ordering relative to tensor.
    """
    ops1 = _complex_cptp_kraus()
    ops2 = _complex_2qubit_kraus()
    ch1 = Kraus(ops1)
    ch2 = Kraus(ops2)
    expanded = ch1.expand(ch2)
    tensored = ch2.tensor(ch1)
    rng = np.random.default_rng(42)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A1 @ A1.conj().T
    rho1 = rho1 / np.trace(rho1)
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = A2 @ A2.conj().T
    rho2 = rho2 / np.trace(rho2)
    rho_prod = np.kron(rho1, rho2)
    rho_expanded = expanded._evolve(rho_prod)
    rho_tensored = tensored._evolve(rho_prod)
    np.testing.assert_allclose(rho_expanded, rho_tensored, rtol=1e-08, atol=1e-10)

def test_qsc_r1_multiply_complex_scalar_s5_14():
    """
    _multiply with a complex scalar uses Choi path.
    Verify the result matches Choi multiplication.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    scalar = 0.5 + 0.3j
    result = ch._multiply(scalar)
    expected = Choi(ch)._multiply(scalar)
    np.testing.assert_allclose(Choi(result).data, expected.data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_multiply_negative_scalar_s5_15():
    """
    _multiply with a negative scalar uses Choi path.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    scalar = -2.0
    result = ch._multiply(scalar)
    expected = Choi(ch)._multiply(scalar)
    np.testing.assert_allclose(Choi(result).data, expected.data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_multiply_positive_real_scalar_s5_16():
    """
    _multiply with a positive real scalar: Kraus ops are scaled by sqrt(scalar).
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    scalar = 4.0
    result = ch._multiply(scalar)
    val = np.sqrt(scalar)
    for orig, res in zip(ch.data, result.data):
        np.testing.assert_allclose(res, val * orig, rtol=1e-12, atol=1e-14)

def test_qsc_r1_multiply_non_number_raises_s5_17():
    """
    _multiply with a non-number raises QiskitError.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    with pytest.raises(QiskitError, match='other is not a number'):
        ch._multiply('not a number')

def test_qsc_r1_add_complex_channels_s5_18():
    """
    __add__ of two complex channels: verify via Choi addition.
    """
    ops1 = _complex_cptp_kraus()
    ops2 = _complex_2qubit_kraus()
    ch1 = Kraus(ops1)
    ch2 = Kraus(ops2)
    result = ch1 + ch2
    expected = Choi(ch1) + Choi(ch2)
    np.testing.assert_allclose(Choi(result).data, expected.data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_construct_from_list_complex_s5_19():
    """
    Construct Kraus from a list of complex matrices.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    for orig, stored in zip(ops, ch.data):
        np.testing.assert_allclose(stored, orig, rtol=1e-12, atol=1e-14)

def test_qsc_r1_construct_from_single_matrix_s5_20():
    """
    Construct Kraus from a single 2D ndarray (unitary channel).
    """
    S = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    ch = Kraus(S)
    assert len(ch.data) == 1
    np.testing.assert_allclose(ch.data[0], S, rtol=1e-12, atol=1e-14)
    assert ch.is_cptp() is True

def test_qsc_r1_construct_from_tuple_left_right_s5_21():
    """
    Construct Kraus from a tuple (left_ops, right_ops).
    """
    K = np.array([[1, 0], [0, np.exp(1j * 0.3)]], dtype=complex)
    ch = Kraus(([K], [K]))
    np.testing.assert_allclose(ch.data[0], K, rtol=1e-12, atol=1e-14)

def test_qsc_r1_construct_different_dims_raises_s5_22():
    """
    Constructing Kraus from ops with different shapes raises QiskitError.
    """
    K1 = np.eye(2, dtype=complex)
    K2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([K1, K2])

def test_qsc_r1_construct_invalid_input_raises_s5_23():
    """
    Constructing Kraus from invalid input raises QiskitError.
    """
    with pytest.raises(QiskitError):
        Kraus([np.eye(2), np.eye(3)])

def test_qsc_r1_evolve_complex_density_matrix_s5_24():
    """
    Evolve a complex non-diagonal density matrix through a complex channel.
    Verify against first-principles Kraus sum.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    result = ch._evolve(rho)
    expected = np.zeros_like(rho)
    for K in ops:
        expected += K @ rho @ K.conj().T
    np.testing.assert_allclose(result, expected, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(np.trace(result), 1.0, rtol=1e-08, atol=1e-10)
    eigvals = np.linalg.eigvalsh(result)
    assert np.all(eigvals > -1e-10)

def test_qsc_r1_choi_consistency_s5_25():
    """
    Verify Choi representation of a complex Kraus channel is consistent
    with the Kraus operators.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    choi = Choi(ch)
    eigvals = np.linalg.eigvalsh(choi.data)
    assert np.all(eigvals > -1e-10)
    np.testing.assert_allclose(np.trace(choi.data), 2.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_is_cptp_custom_tolerance_s5_26():
    """
    is_cptp with custom atol/rtol parameters.
    """
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma) * np.exp(1j * 0.5)], [0, 0]], dtype=complex)
    K0_scaled = K0 * 1.001
    ch = Kraus([K0_scaled, K1])
    assert ch.is_cptp(atol=0.1, rtol=0.1) is True
    assert ch.is_cptp(atol=1e-10, rtol=1e-10) is False

def test_qsc_r1_data_property_left_right_s5_27():
    """
    When left != right Kraus ops, data property returns the tuple.
    """
    K_left = np.array([[1, 0], [0, 1]], dtype=complex)
    K_right = np.array([[1, 0], [0, -1]], dtype=complex)
    ch = Kraus(([K_left], [K_right]))
    data = ch.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], K_left, rtol=1e-12)
    np.testing.assert_allclose(data[1][0], K_right, rtol=1e-12)

def test_qsc_r1_add_mismatched_dims_raises_s5_28():
    """
    Adding channels with incompatible dimensions raises an error.
    """
    ch1 = Kraus(_complex_cptp_kraus())
    K0 = np.eye(4, dtype=complex)
    ch2 = Kraus([K0])
    with pytest.raises(Exception):
        ch1 + ch2

def test_qsc_r1_compose_with_qargs_s5_29():
    """
    compose with qargs parameter uses SuperOp path.
    """
    ops1 = _complex_cptp_kraus()
    ops2 = _complex_2qubit_kraus()
    ch1 = Kraus(ops1)
    ch2 = Kraus(ops2)
    composed = ch1.compose(ch2, qargs=[0])
    composed_no_qargs = ch1.compose(ch2)
    np.testing.assert_allclose(Choi(composed).data, Choi(composed_no_qargs).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_adjoint_from_conjugate_transpose_chain_s5_30():
    """
    Verify adjoint(K) == conj(transpose(K)) == transpose(conj(K)) for complex ops.
    """
    rng = np.random.default_rng(42)
    K = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ch = Kraus([K])
    adj = ch.adjoint()
    ct = ch.conjugate().transpose()
    tc = ch.transpose().conjugate()
    np.testing.assert_allclose(adj.data[0], ct.data[0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(adj.data[0], tc.data[0], rtol=1e-12, atol=1e-14)

def test_qsc_r1_is_cptp_multi_op_accumulation_s5_31():
    """
    Verify is_cptp accumulation with multiple complex Kraus ops where
    np.conj produces genuinely different results from the input.
    """
    gamma = 0.6
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma) * np.exp(1j * np.pi / 3)], [0, 0]], dtype=complex)
    assert not np.allclose(K1, np.conj(K1))
    ch = Kraus([K0, K1])
    assert ch.is_cptp() is True
    accum = np.zeros((2, 2), dtype=complex)
    for op in [K0, K1]:
        accum += np.dot(np.transpose(np.conj(op)), op)
    np.testing.assert_allclose(accum, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_multiply_zero_s5_32():
    """
    _multiply with scalar 0 gives zero channel.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    result = ch._multiply(0)
    for op in result.data:
        np.testing.assert_allclose(op, np.zeros_like(op), atol=1e-14)

def test_qsc_r1_multiply_one_s5_33():
    """
    _multiply with scalar 1 returns the same channel.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    result = ch._multiply(1.0)
    for orig, res in zip(ch.data, result.data):
        np.testing.assert_allclose(res, orig, rtol=1e-12, atol=1e-14)

def test_qsc_r1_complex_unitary_channel_s5_34():
    """
    A single complex unitary Kraus op forms a valid CPTP channel.
    Verify is_cptp and channel action.
    """
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    ch = Kraus([T])
    assert ch.is_cptp() is True
    np.testing.assert_allclose(T.conj().T @ T, np.eye(2), rtol=1e-12, atol=1e-14)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    result = ch._evolve(rho)
    expected = T @ rho @ T.conj().T
    np.testing.assert_allclose(result, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_compose_identity_s5_35():
    """
    Composing with identity channel returns the original channel.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    identity = Kraus([np.eye(2, dtype=complex)])
    composed = ch.compose(identity)
    np.testing.assert_allclose(Choi(composed).data, Choi(ch).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_tensor_identity_s5_36():
    """
    Tensoring with identity channel preserves the original channel action.
    """
    ops = _complex_cptp_kraus()
    ch = Kraus(ops)
    identity = Kraus([np.eye(2, dtype=complex)])
    tensored = ch.tensor(identity)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_prod = np.kron(rho, np.eye(2))
    result = tensored._evolve(rho_prod)
    expected = np.kron(ch._evolve(rho), np.eye(2))
    np.testing.assert_allclose(result, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_2qubit_complex_channel_s5_37():
    """
    Construct a 2-qubit complex channel and verify CPTP property.
    """
    rng = np.random.default_rng(42)
    from scipy.stats import unitary_group
    U = unitary_group.rvs(8, random_state=42)
    U = U * np.exp(1j * 0.3 * rng.random((8, 8)) * 0 + 1j * 0.5)
    ch = Kraus([U])
    assert ch.is_cptp() is True
    choi = Choi(ch)
    eigvals = np.linalg.eigvalsh(choi.data)
    assert np.all(eigvals > -1e-10)

def test_qsc_r1_is_matrix_helper_s5_38():
    """
    Verify that _is_matrix correctly identifies 2D arrays.
    """
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.eye(3)) is True
    assert _is_matrix(np.eye(2, 3)) is True
    assert _is_matrix(np.array([1, 2, 3])) is False
    assert _is_matrix(np.array([[[1]]])) is False
    assert _is_matrix([[1, 0], [0, 1]]) is True
    assert _is_matrix([1, 2, 3]) is False

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _complex_cptp_kraus_s6():
    """Single-qubit CPTP channel with genuinely complex Kraus ops (non-Hermitian, non-symmetric)."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [np.sqrt(gamma), 0]], dtype=complex)
    K1 = K1 * np.exp(1j * np.pi / 5)
    return [K0, K1]

def _complex_nonhermitian_kraus_s6():
    """Complex non-Hermitian Kraus ops that are NOT self-inverse, NOT symmetric."""
    S = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    return [S]

def _complex_2qubit_kraus_s6():
    """Two-qubit complex Kraus ops for testing tensor/compose."""
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma) * np.exp(1j * 0.7)], [0, 0]], dtype=complex)
    return [K0, K1]

def test_qsc_r1_sub_complex_channels_s6_1():
    """
    __sub__ of two complex channels: verify via Choi subtraction.
    """
    ops1 = _complex_cptp_kraus_s6()
    ops2 = _complex_2qubit_kraus_s6()
    ch1 = Kraus(ops1)
    ch2 = Kraus(ops2)
    result = ch1 - ch2
    expected = Choi(ch1) - Choi(ch2)
    np.testing.assert_allclose(Choi(result).data, expected.data, rtol=1e-06, atol=1e-08)

def test_qsc_r1_evolve_preserves_hermiticity_s6_2():
    """
    Evolving a Hermitian input through a channel preserves Hermiticity.
    """
    ops = _complex_cptp_kraus_s6()
    ch = Kraus(ops)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    result = ch._evolve(rho)
    result_data = result.data if hasattr(result, 'data') else result
    np.testing.assert_allclose(result_data, result_data.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensor_auto_convert_s6_3():
    """
    tensor with a SuperOp input auto-converts to Kraus.
    """
    ops = _complex_cptp_kraus_s6()
    ch = Kraus(ops)
    S = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    sop = SuperOp(Kraus([S]))
    tensored = ch.tensor(sop)
    assert tensored.data[0].shape == (4, 4)
    choi = Choi(tensored)
    eigvals = np.linalg.eigvalsh(choi.data)
    assert np.all(eigvals > -1e-10)

# === Segment 7 ===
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

def _make_complex_density(d, seed=42):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _make_complex_kraus_ops(n_ops, d, seed=42):
    """[I4] Generate n_ops complex Kraus operators of dimension d x d forming a valid channel."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        op = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ops.append(op)
    accum = sum((k.conj().T @ k for k in ops))
    eigvals, eigvecs = np.linalg.eigh(accum)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.conj().T
    ops = [k @ inv_sqrt for k in ops]
    return ops

def test_qsc_r2_init_tuple_left_mismatched_dims_s7_1():
    """Cover line 125: tuple input with left-side Kraus ops of different dimensions."""
    op1 = np.eye(2, dtype=complex)
    op2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([op1, op2], None))

def test_qsc_r2_init_tuple_valid_left_only_s7_2():
    """Verify valid tuple input with left-side ops only (kraus_r=None path, line 128)."""
    ops = _make_complex_kraus_ops(2, 2, seed=42)
    kraus = Kraus((ops, None))
    assert kraus.is_cptp()
    assert kraus._data[1] is None
    assert len(kraus._data[0]) == 2

def test_qsc_r2_init_tuple_valid_both_sides_s7_3():
    """Verify valid tuple input with both left and right Kraus ops (lines 130-136)."""
    d = 2
    ops_l = _make_complex_kraus_ops(2, d, seed=42)
    ops_r = _make_complex_kraus_ops(2, d, seed=99)
    kraus = Kraus((ops_l, ops_r))
    assert not kraus.is_cptp()
    assert kraus._data[1] is not None
    assert len(kraus._data[0]) == 2
    assert len(kraus._data[1]) == 2

def test_qsc_r2_compose_ka_r_none_kb_r_not_none_s7_4():
    """Cover lines 248-249: compose where self has no right ops but other does."""
    d = 2
    ops_self = _make_complex_kraus_ops(2, d, seed=42)
    kraus_self = Kraus(ops_self)
    ops_other_l = _make_complex_kraus_ops(2, d, seed=55)
    ops_other_r = _make_complex_kraus_ops(2, d, seed=66)
    kraus_other = Kraus((ops_other_l, ops_other_r))
    result = kraus_self.compose(kraus_other)
    assert result._data[1] is not None
    assert result._data[0][0].shape == (d, d)
    assert result._data[1][0].shape == (d, d)
    assert len(result._data[0]) == 4
    assert len(result._data[1]) == 4

def test_qsc_r2_compose_ka_r_not_none_kb_r_none_s7_5():
    """Cover lines 250-251: compose where self has right ops but other does not."""
    d = 2
    ops_self_l = _make_complex_kraus_ops(2, d, seed=42)
    ops_self_r = _make_complex_kraus_ops(2, d, seed=55)
    kraus_self = Kraus((ops_self_l, ops_self_r))
    ops_other = _make_complex_kraus_ops(2, d, seed=66)
    kraus_other = Kraus(ops_other)
    result = kraus_self.compose(kraus_other)
    assert result._data[1] is not None
    assert result._data[0][0].shape == (d, d)
    assert result._data[1][0].shape == (d, d)
    assert len(result._data[0]) == 4
    assert len(result._data[1]) == 4

def test_qsc_r2_compose_both_have_right_ops_s7_6():
    """Cover line 253: compose where both self and other have right ops."""
    d = 2
    ops_self_l = _make_complex_kraus_ops(2, d, seed=42)
    ops_self_r = _make_complex_kraus_ops(2, d, seed=55)
    kraus_self = Kraus((ops_self_l, ops_self_r))
    ops_other_l = _make_complex_kraus_ops(2, d, seed=66)
    ops_other_r = _make_complex_kraus_ops(2, d, seed=77)
    kraus_other = Kraus((ops_other_l, ops_other_r))
    result = kraus_self.compose(kraus_other)
    assert result._data[1] is not None
    assert result._data[0][0].shape == (d, d)
    assert result._data[1][0].shape == (d, d)
    assert len(result._data[0]) == 4
    assert len(result._data[1]) == 4

def test_qsc_r2_compose_right_ops_mathematical_correctness_s7_7():
    """[O1] Verify compose with right ops produces mathematically correct results."""
    d = 2
    rng = np.random.default_rng(42)
    A1 = np.array([[1, 0], [0, 1]], dtype=complex)
    A2 = np.array([[0.5, 0.1j], [0.1j, 0.5]], dtype=complex)
    B1 = np.array([[1, 0], [0, 1]], dtype=complex)
    B2 = np.array([[0.3, 0], [0, 0.7]], dtype=complex)
    kraus_self = Kraus(([A1, A2], [B1, B2]))
    C1 = np.array([[0, 1], [1, 0]], dtype=complex)
    C2 = np.array([[1, 0], [0, 0]], dtype=complex)
    kraus_other = Kraus([C1, C2])
    result = kraus_self.compose(kraus_other)
    expected_l = [C1 @ A1, C1 @ A2, C2 @ A1, C2 @ A2]
    expected_r = [C1 @ B1, C1 @ B2, C2 @ B1, C2 @ B2]
    np.testing.assert_allclose(result._data[0], expected_l, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result._data[1], expected_r, rtol=1e-10, atol=1e-12)

def test_qsc_r2_compose_front_with_right_ops_s7_8():
    """Cover compose with front=True and right ops present."""
    d = 2
    ops_self_l = _make_complex_kraus_ops(2, d, seed=42)
    ops_self_r = _make_complex_kraus_ops(2, d, seed=55)
    kraus_self = Kraus((ops_self_l, ops_self_r))
    ops_other_l = _make_complex_kraus_ops(2, d, seed=66)
    ops_other_r = _make_complex_kraus_ops(2, d, seed=77)
    kraus_other = Kraus((ops_other_l, ops_other_r))
    result = kraus_self.compose(kraus_other, front=True)
    assert result._data[1] is not None
    ka_l, ka_r = kraus_self._data
    kb_l, kb_r = kraus_other._data
    expected_l = [np.dot(a, b) for a in ka_l for b in kb_l]
    expected_r = [np.dot(a, b) for a in ka_r for b in kb_r]
    np.testing.assert_allclose(result._data[0], expected_l, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result._data[1], expected_r, rtol=1e-10, atol=1e-12)

def test_qsc_r2_add_non_quantum_channel_s7_9():
    """Cover line 291: __add__ with a non-QuantumChannel input (converted via Choi)."""
    d = 2
    ops = _make_complex_kraus_ops(2, d, seed=42)
    kraus = Kraus(ops)
    ops2 = _make_complex_kraus_ops(2, d, seed=99)
    kraus2 = Kraus(ops2)
    choi2 = Choi(kraus2)
    choi_data = choi2.data
    result = kraus + choi_data
    assert isinstance(result, Kraus)
    assert result._data[0][0].shape == (d, d)

def test_qsc_r2_add_non_quantum_channel_mathematical_s7_10():
    """[O1] Verify __add__ with non-QuantumChannel gives correct channel sum."""
    d = 2
    I_op = np.eye(d, dtype=complex)
    kraus1 = Kraus([I_op])
    X_op = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus2 = Kraus([X_op])
    choi2 = Choi(kraus2)
    result = kraus1 + choi2.data
    rho = _make_complex_density(d, seed=42)
    expected = rho + X_op @ rho @ X_op.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_non_quantum_channel_s7_11():
    """Cover __sub__ line 297 with non-QuantumChannel input."""
    d = 2
    I_op = np.eye(d, dtype=complex)
    kraus1 = Kraus([I_op])
    X_op = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus2 = Kraus([X_op])
    choi2 = Choi(kraus2)
    result = kraus1 - choi2.data
    assert isinstance(result, Kraus)
    rho = _make_complex_density(d, seed=42)
    expected = rho - X_op @ rho @ X_op.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_with_qargs_s7_12():
    """Test compose with explicit qargs parameter (line 230 path)."""
    d2 = 4
    ops = _make_complex_kraus_ops(2, d2, seed=42)
    kraus_full = Kraus(ops)
    d1 = 2
    ops1 = _make_complex_kraus_ops(2, d1, seed=99)
    kraus_1q = Kraus(ops1)
    result = kraus_full.compose(kraus_1q, qargs=[0])
    assert isinstance(result, Kraus)
    assert result._data[0][0].shape == (d2, d2)

def test_qsc_r2_compose_with_qargs_front_s7_13():
    """Test compose with qargs and front=True."""
    d2 = 4
    ops = _make_complex_kraus_ops(2, d2, seed=42)
    kraus_full = Kraus(ops)
    d1 = 2
    ops1 = _make_complex_kraus_ops(2, d1, seed=99)
    kraus_1q = Kraus(ops1)
    result = kraus_full.compose(kraus_1q, qargs=[1], front=True)
    assert isinstance(result, Kraus)
    assert result._data[0][0].shape == (d2, d2)

def test_qsc_r2_init_empty_tuple_s7_14():
    """Test that empty tuple raises QiskitError."""
    with pytest.raises(QiskitError):
        Kraus(([], None))

def test_qsc_r2_compose_non_kraus_input_s7_15():
    """Test compose with non-Kraus input (line 233 conversion)."""
    d = 2
    ops = _make_complex_kraus_ops(2, d, seed=42)
    kraus = Kraus(ops)
    superop = SuperOp(kraus)
    result = kraus.compose(superop)
    assert isinstance(result, Kraus)
    choi_result = Choi(result)
    choi_expected = Choi(SuperOp(kraus).compose(SuperOp(kraus)))
    np.testing.assert_allclose(choi_result.data, choi_expected.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_identity_preserves_channel_s7_16():
    """[O3] Composing with identity channel should preserve the original channel."""
    d = 2
    ops = _make_complex_kraus_ops(2, d, seed=42)
    kraus = Kraus(ops)
    identity_kraus = Kraus([np.eye(d, dtype=complex)])
    result = kraus.compose(identity_kraus)
    np.testing.assert_allclose(Choi(result).data, Choi(kraus).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_associativity_s7_17():
    """[O1] Verify compose is associative: (A @ B) @ C = A @ (B @ C)."""
    d = 2
    ops_a = _make_complex_kraus_ops(2, d, seed=42)
    ops_b = _make_complex_kraus_ops(2, d, seed=55)
    ops_c = _make_complex_kraus_ops(2, d, seed=66)
    kraus_a = Kraus(ops_a)
    kraus_b = Kraus(ops_b)
    kraus_c = Kraus(ops_c)
    ab = kraus_a.compose(kraus_b)
    abc_left = ab.compose(kraus_c)
    bc = kraus_b.compose(kraus_c)
    abc_right = kraus_a.compose(bc)
    np.testing.assert_allclose(Choi(abc_left).data, Choi(abc_right).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_add_channels_action_on_complex_state_s7_18():
    """[O1] Verify __add__ of two channels acts as sum of channel actions."""
    d = 2
    rng = np.random.default_rng(42)
    U1 = _make_complex_unitary(d, seed=42)
    U2 = _make_complex_unitary(d, seed=99)
    kraus1 = Kraus([U1])
    kraus2 = Kraus([U2])
    result = kraus1 + kraus2
    rho = _make_complex_density(d, seed=77)
    expected = U1 @ rho @ U1.conj().T + U2 @ rho @ U2.conj().T
    actual = result._evolve(rho)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_single_matrix_s7_19():
    """Test __init__ with a single matrix (line 97-100 path)."""
    d = 2
    U = _make_complex_unitary(d, seed=42)
    kraus = Kraus(U)
    assert len(kraus._data[0]) == 1
    np.testing.assert_allclose(kraus._data[0][0], U, rtol=1e-10, atol=1e-12)
    assert kraus._data[1] is None

def test_qsc_r2_init_list_of_ops_s7_20():
    """Test __init__ with a list of Kraus operators (lines 104-115 path)."""
    d = 2
    ops = _make_complex_kraus_ops(3, d, seed=42)
    kraus = Kraus(ops)
    assert len(kraus._data[0]) == 3
    for i, op in enumerate(ops):
        np.testing.assert_allclose(kraus._data[0][i], op, rtol=1e-10, atol=1e-12)

def test_qsc_r2_compose_right_ops_consistency_with_superop_s7_21():
    """[O4] Cross-verify compose with right ops against SuperOp composition."""
    d = 2
    ops_l = _make_complex_kraus_ops(2, d, seed=42)
    ops_r = _make_complex_kraus_ops(2, d, seed=55)
    kraus_self = Kraus((ops_l, ops_r))
    ops_other = _make_complex_kraus_ops(2, d, seed=66)
    kraus_other = Kraus(ops_other)
    result = kraus_self.compose(kraus_other)
    assert result._data[1] is not None
    ka_l = kraus_other._data[0]
    kb_l = kraus_self._data[0]
    kb_r = kraus_self._data[1]
    expected_l = [np.dot(a, b) for a in ka_l for b in kb_l]
    expected_r = [np.dot(a, b) for a in ka_l for b in kb_r]
    np.testing.assert_allclose(result._data[0], expected_l, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result._data[1], expected_r, rtol=1e-10, atol=1e-12)

def test_qsc_r2_compose_self_right_only_s7_22():
    """Cover line 250-251 specifically: self has right ops, other does not, front=False."""
    d = 2
    ops_self_l = _make_complex_kraus_ops(2, d, seed=42)
    ops_self_r = _make_complex_kraus_ops(2, d, seed=55)
    kraus_self = Kraus((ops_self_l, ops_self_r))
    ops_other = _make_complex_kraus_ops(2, d, seed=66)
    kraus_other = Kraus(ops_other)
    result = kraus_self.compose(kraus_other)
    ka_l = kraus_other._data[0]
    kb_l = kraus_self._data[0]
    kb_r = kraus_self._data[1]
    expected_l = [np.dot(a, b) for a in ka_l for b in kb_l]
    expected_r = [np.dot(a, b) for a in ka_l for b in kb_r]
    np.testing.assert_allclose(result._data[0], expected_l, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result._data[1], expected_r, rtol=1e-10, atol=1e-12)
    assert result._data[1] is not None

def test_qsc_r2_compose_other_right_only_front_false_s7_23():
    """Cover line 250-251: other has right ops, self does not, front=False.
    front=False: ka_l, ka_r = other._data (ka_r=[...]); kb_l, kb_r = self._data (kb_r=None)
    This hits line 250-251: ka_r is not None, kb_r is None
    kab_r = [dot(a, b) for a in ka_r for b in kb_l]
    """
    d = 2
    ops_self = _make_complex_kraus_ops(2, d, seed=42)
    kraus_self = Kraus(ops_self)
    ops_other_l = _make_complex_kraus_ops(2, d, seed=55)
    ops_other_r = _make_complex_kraus_ops(2, d, seed=66)
    kraus_other = Kraus((ops_other_l, ops_other_r))
    result = kraus_self.compose(kraus_other)
    ka_l = kraus_other._data[0]
    ka_r = kraus_other._data[1]
    kb_l = kraus_self._data[0]
    expected_l = [np.dot(a, b) for a in ka_l for b in kb_l]
    expected_r = [np.dot(a, b) for a in ka_r for b in kb_l]
    np.testing.assert_allclose(result._data[0], expected_l, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result._data[1], expected_r, rtol=1e-10, atol=1e-12)
    assert result._data[1] is not None

def test_qsc_r2_compose_both_right_front_false_s7_24():
    """Cover line 253: both have right ops, front=False.
    front=False: ka_l, ka_r = other._data; kb_l, kb_r = self._data
    Both ka_r and kb_r are not None -> line 253
    kab_r = [dot(a, b) for a in ka_r for b in kb_r]
    """
    d = 2
    ops_self_l = _make_complex_kraus_ops(2, d, seed=42)
    ops_self_r = _make_complex_kraus_ops(2, d, seed=55)
    kraus_self = Kraus((ops_self_l, ops_self_r))
    ops_other_l = _make_complex_kraus_ops(2, d, seed=66)
    ops_other_r = _make_complex_kraus_ops(2, d, seed=77)
    kraus_other = Kraus((ops_other_l, ops_other_r))
    result = kraus_self.compose(kraus_other)
    ka_l = kraus_other._data[0]
    ka_r = kraus_other._data[1]
    kb_l = kraus_self._data[0]
    kb_r = kraus_self._data[1]
    expected_l = [np.dot(a, b) for a in ka_l for b in kb_l]
    expected_r = [np.dot(a, b) for a in ka_r for b in kb_r]
    np.testing.assert_allclose(result._data[0], expected_l, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result._data[1], expected_r, rtol=1e-10, atol=1e-12)
    assert result._data[1] is not None

def test_qsc_r2_add_with_choi_ndarray_s7_25():
    """Cover line 291 explicitly: pass a raw ndarray (Choi matrix) to __add__."""
    d = 2
    ops1 = _make_complex_kraus_ops(2, d, seed=42)
    kraus1 = Kraus(ops1)
    choi_matrix = Choi(kraus1).data
    ops2 = _make_complex_kraus_ops(2, d, seed=99)
    kraus2 = Kraus(ops2)
    result = kraus2 + choi_matrix
    assert isinstance(result, Kraus)
    result2 = kraus2 + Choi(kraus1)
    np.testing.assert_allclose(Choi(result).data, Choi(result2).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_with_choi_ndarray_s7_26():
    """Cover line 297: pass a raw ndarray to __sub__."""
    d = 2
    ops1 = _make_complex_kraus_ops(2, d, seed=42)
    kraus1 = Kraus(ops1)
    choi_matrix = Choi(kraus1).data
    ops2 = _make_complex_kraus_ops(2, d, seed=99)
    kraus2 = Kraus(ops2)
    result = kraus2 - choi_matrix
    assert isinstance(result, Kraus)
    result2 = kraus2 - Choi(kraus1)
    np.testing.assert_allclose(Choi(result).data, Choi(result2).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_tuple_with_numpy_array_s7_27():
    """Test __init__ with tuple containing numpy arrays."""
    d = 2
    op1 = np.eye(d, dtype=complex)
    op2 = np.zeros((d, d), dtype=complex)
    op2[0, 0] = 1.0
    kraus = Kraus(([op1, op2], None))
    assert len(kraus._data[0]) == 2
    np.testing.assert_allclose(kraus._data[0][0], op1, rtol=1e-10)
    np.testing.assert_allclose(kraus._data[0][1], op2, rtol=1e-10)

def test_qsc_r2_compose_result_op_shape_s7_28():
    """Verify compose produces correct op_shape."""
    d = 2
    ops = _make_complex_kraus_ops(2, d, seed=42)
    kraus = Kraus(ops)
    result = kraus.compose(kraus)
    assert result._op_shape.dims_l() == kraus._op_shape.dims_l()
    assert result._op_shape.dims_r() == kraus._op_shape.dims_r()

def test_qsc_r2_add_result_is_kraus_s7_29():
    """Verify __add__ returns a Kraus instance with correct properties."""
    d = 2
    ops1 = _make_complex_kraus_ops(2, d, seed=42)
    ops2 = _make_complex_kraus_ops(2, d, seed=99)
    kraus1 = Kraus(ops1)
    kraus2 = Kraus(ops2)
    result = kraus1 + kraus2
    assert isinstance(result, Kraus)
    assert result._data[0][0].shape == (d, d)
    assert len(result._data[0]) == len(ops1) + len(ops2)

def test_qsc_r2_compose_non_kraus_conversion_s7_30():
    """Test line 233: compose converts non-Kraus input to Kraus."""
    d = 2
    ops = _make_complex_kraus_ops(2, d, seed=42)
    kraus = Kraus(ops)
    result = kraus.compose(ops)
    assert isinstance(result, Kraus)
    expected = kraus.compose(Kraus(ops))
    np.testing.assert_allclose(Choi(result).data, Choi(expected).data, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi

def _make_complex_unitary_s8(d, seed=42):
    """Generic complex unitary via QR decomposition of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_complex_density_s8(d, seed=42):
    """Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _make_complex_kraus_ops_s8(n_ops, d, seed=42):
    """Generate n_ops complex Kraus operators of dimension d x d forming a valid channel."""
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n_ops):
        op = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ops.append(op)
    accum = sum((k.conj().T @ k for k in ops))
    eigvals, eigvecs = np.linalg.eigh(accum)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.conj().T
    ops = [k @ inv_sqrt for k in ops]
    return ops

def test_qsc_r2_init_tuple_right_mismatched_dims_s8_1():
    """Cover line 134: tuple input with right-side Kraus ops of different dimensions."""
    op1 = np.eye(2, dtype=complex)
    op2 = np.eye(2, dtype=complex)
    rop1 = np.eye(2, dtype=complex)
    rop2 = np.eye(3, dtype=complex)
    with pytest.raises((QiskitError, ValueError)):
        Kraus(([op1, op2], [rop1, rop2]))

def test_qsc_r2_init_invalid_input_s8_2():
    """Test that invalid input to Kraus.__init__ raises an error."""
    with pytest.raises((QiskitError, ValueError)):
        Kraus([np.eye(2), 'not a matrix'])
